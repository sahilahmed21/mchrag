"""The question sets of the MCHRAG paper, as published by DIGIMON (arXiv 2503.04338), cut into chunks and embedded.

python -m bench.data hotpotqa popqa ...   A stopped run continues where it was."""
import hashlib
import json
import multiprocessing
import os
import re
import sys
import tarfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radar.embed import Embedder, model_dir
from radar.search import PREFIX

OUT = Path(__file__).resolve().parent.parent / "research" / "data" / "qa"
ARCHIVE = OUT / "digimon" / "datasets.tar.gz"
URL = "https://drive.usercontent.google.com/download?id=14nYYw-3FutumQnSRwKavIbG3LRSmIzDX&export=download&confirm=t"
SHA256 = "1f49235d5a34022de292abc437c43280d557573c77ef244d859fd536a059b4a6"
FOLDERS = {"hotpotqa": "hotpotqa", "popqa": "Popqa", "musique": "musique", "quality": "quality"}
CHUNK = 400          # tokens of context in one chunk; the title comes on top
MAX_TOKENS = 512     # what the embedder reads: title, piece and special tokens
QUESTIONS = 1000
WORKERS = 6
BLOCK = 64


def download():
    if ARCHIVE.exists():
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    part = ARCHIVE.with_name(ARCHIVE.name + ".part")
    urllib.request.urlretrieve(URL, part)
    with open(part, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            part.unlink()
            raise ValueError(f"checksum mismatch for {ARCHIVE.name}")
    part.rename(ARCHIVE)


def counter():
    """count(text): its length in the embedder's tokens, without the special ones."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model_dir() / "tokenizer.json"))
    tokenizer.truncation = None
    tokenizer = tokenizer.compile()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def split(context, count, limit=CHUNK):
    """The stripped context in pieces of at most `limit` tokens, cut between whitespace-separated words."""
    context = context.strip()
    if count(context) <= limit:
        return [context]
    pieces, piece, used, seen = [], "", 0, {}
    for word in re.findall(r"\s*\S+", context):
        bare = word.lstrip()
        n = seen.get(bare)
        if n is None:
            n = seen[bare] = count(bare)
        # shortcut: a single word longer than the limit stays whole, cut inside words if a corpus ever has one
        if piece and used + n > limit:
            pieces.append(piece.lstrip())
            piece, used = "", 0
        piece += word
        used += n
    return pieces + [piece.lstrip()]


def read(name):
    """The chunks, their document titles, the drawn questions, and a digest of every text to be embedded."""
    download()
    with tarfile.open(ARCHIVE) as tar:
        def rows(file):
            with tar.extractfile(f"./datasets/{FOLDERS[name]}/{file}.json") as f:
                return [json.loads(line) for line in f if line.strip()]
        corpus, asked = rows("Corpus"), rows("Question")

    count = counter()
    chunks, titles = [], []
    for row in corpus:
        for piece in split(row["context"], count):
            chunks.append(row["title"] + "\n" + piece)
            titles.append(row["title"])

    first = {}
    for row in asked:
        first.setdefault(row["question"], row)
    distinct = list(first.values())
    drawn = np.random.default_rng(0).choice(len(distinct), min(QUESTIONS, len(distinct)), replace=False)
    questions = []
    for row in (distinct[i] for i in drawn):
        if name == "popqa":
            answers = row["answers"]
        else:
            answers = [row["answer_idx" if name == "quality" else "answer"]]
        evidence = list(dict.fromkeys(t for t, _ in row["supporting_facts"])) if name == "hotpotqa" else None
        questions.append({"question": row["question"], "answers": answers, "evidence": evidence})

    digest = hashlib.sha256()
    for text in chunks + [q["question"] for q in questions]:
        digest.update(text.encode() + b"\0")
    return chunks, titles, questions, digest.hexdigest()


def _start():
    global _embedder
    os.nice(10)
    _embedder = Embedder(max_tokens=MAX_TOKENS, threads=1)


def _work(texts):
    return _embedder(texts)


@contextmanager
def workers():
    """imap(function, blocks), in order, over processes that each hold a one-thread embedder."""
    with multiprocessing.get_context("spawn").Pool(WORKERS, _start) as pool:
        yield pool.imap


def embed(path, texts, imap):
    """Write the vector of each text to `path`, by way of a part file in which a row still all zero is not done."""
    if path.exists():
        return
    part = path.with_suffix(".part.npy")
    X = np.lib.format.open_memmap(part, "r+") if part.exists() else None
    todo = np.arange(len(texts)) if X is None else np.flatnonzero(~X.any(axis=1))
    blocks = [todo[i:i + BLOCK] for i in range(0, len(todo), BLOCK)]
    start = last = time.monotonic()
    done = 0
    for rows, vectors in zip(blocks, imap(_work, ([texts[i] for i in rows] for rows in blocks))):
        if X is None:
            X = np.lib.format.open_memmap(part, "w+", np.float32, (len(texts), vectors.shape[1]))
        X[rows] = vectors
        done += len(rows)
        now = time.monotonic()
        if done == len(rows) or done == len(todo) or now - last >= 30:
            left = (now - start) / done * (len(todo) - done)
            print(f"{path.stem}: {len(texts) - len(todo) + done}/{len(texts)}, about {left / 60:.1f} min left",
                  flush=True)
            last = now
    X.flush()
    part.rename(path)


def _meta(digest):
    return {"embedder": Embedder(max_tokens=MAX_TOKENS, threads=1).id, "texts": digest}


def _files(name):
    return OUT / f"{name}.json", OUT / f"{name}_chunks.npy", OUT / f"{name}_questions.npy"


def _matches(sidecar, meta):
    return sidecar.exists() and json.loads(sidecar.read_text()) == meta


def prepare(name):
    chunks, _, questions, digest = read(name)
    print(f"{name}: {len(chunks)} chunks, {len(questions)} questions", flush=True)
    meta = _meta(digest)
    sidecar, *arrays = _files(name)
    if not _matches(sidecar, meta):  # other texts or another embedder: nothing on disk can be continued
        for path in arrays:
            path.unlink(missing_ok=True)
            path.with_suffix(".part.npy").unlink(missing_ok=True)
        OUT.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps(meta))
    with workers() as imap:
        embed(arrays[0], chunks, imap)
        embed(arrays[1], [PREFIX + q["question"] for q in questions], imap)


def load(name):
    """.chunks, .titles, .X (one vector a chunk), .questions, .Q (one vector a question)."""
    chunks, titles, questions, digest = read(name)
    sidecar, X, Q = _files(name)
    if not (_matches(sidecar, _meta(digest)) and X.exists() and Q.exists()):
        raise ValueError(f"no current vectors for {name} in {OUT}; run: python -m bench.data {name}")
    return SimpleNamespace(chunks=chunks, titles=titles, X=np.load(X), questions=questions, Q=np.load(Q))


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names or set(names) - set(FOLDERS):
        sys.exit(f"usage: python -m bench.data {' '.join(FOLDERS)}")
    for name in names:
        prepare(name)
