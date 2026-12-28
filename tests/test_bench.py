import io
import json
import re
import tarfile
from contextlib import contextmanager

import numpy as np
import pytest

from bench import data
from bench.score import choice, score
from radar.embed import FILES, Embedder
from radar.search import PREFIX

POLITICIAN = ["politician", "political leader", "political figure", "polit.", "pol"]
DIGIMON = [  # prediction, answers, accuracy, recall: from running DIGIMON's own functions
    ("Chief of Protocol", ["Chief of Protocol"], 1, 1.0),
    ("She was the Chief of Protocol of the United States.", ["Chief of Protocol"], 1, 1.0),
    ("Yes.", ["yes"], 1, 1.0),
    ("Yes, both were American.", ["yes"], 1, 0),
    ("no", ["yes"], 0, 0),
    ("United States ambassador", ["Chief of Protocol"], 0, 0),
    ("politician", POLITICIAN, 0, 0.1429),
    ("He was a politician and political leader.", POLITICIAN, 0, 0.4286),
    ("The Beatles", ["Beatles"], 1, 1.0),
    ("1,200 people", ["1200"], 1, 1.0),
    ("New York City", ["New York"], 1, 1.0),
    ("Paris\nFrance", ["Paris France"], 1, 1.0),
    ("", ["Paris"], 0, 0),
    ("a|b", ["b"], 1, 1.0),
    ("The answer is 4.", ["No. 4"], 0, 0.5),
    ("Greenwich Village, New York City", ["Greenwich Village, New York City"], 1, 1.0),
]


@pytest.mark.parametrize("prediction,answers,accuracy,recall", DIGIMON)
def test_score_matches_digimon(prediction, answers, accuracy, recall):
    got = score(prediction, answers)
    assert got["recall"] == pytest.approx(recall, abs=1e-4)
    if len(answers) == 1:
        assert got["accuracy"] == accuracy


def test_aliases_count_one_at_a_time():
    got = score("politician", POLITICIAN)
    assert got["accuracy"] == 1 and got["recall_best"] == 1.0
    assert score("anything", ["A"]) == {"accuracy": 0, "recall": 0, "recall_best": 0}    # "A" normalises to nothing


def test_choice():
    assert choice("The answer is (B), not C.") == "B"
    assert choice("D: 1 hour") == "D"
    assert choice("Bad CAB, none") is None


def words(text):
    return len(text.split())


def test_split_loses_nothing_and_stays_within_limit():
    def count(text):
        return len(re.findall(r"\w+|[^\w\s]", text))

    text = "  " + "one, two.\n\nthree (four) five " * 40
    pieces = data.split(text, count, 30)
    assert len(pieces) > 1 and all(count(p) <= 30 for p in pieces)
    assert " ".join(pieces).split() == text.split()
    assert "one, two.\n\nthree" in pieces[0]                              # spacing kept
    assert data.split(" short one\n", count, 30) == ["short one"]


class Fake:
    id = "fake"

    def __init__(self, *a, **k):
        pass

    def __call__(self, texts):
        return np.array([[len(t), sum(map(ord, t)), 1] for t in texts], np.float32)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A tiny archive of two documents and three questions, one repeated."""
    corpus = [{"title": "Long", "context": " ".join(f"w{i}" for i in range(900))},
              {"title": "Short", "context": " only this "}]
    questions = [{"question": q, "answer": "yes", "supporting_facts": [["Long", 0], ["Long", 1], ["Short", 0]]}
                 for q in ("q one", "q two", "q one")]
    with tarfile.open(tmp_path / "datasets.tar.gz", "w:gz") as tar:
        for name, rows in (("Corpus", corpus), ("Question", questions)):
            raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
            info = tarfile.TarInfo(f"./datasets/hotpotqa/{name}.json")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))

    state = {"blocks": 0, "stop_after": None}

    def imap(fn, blocks):
        for block in blocks:
            if state["blocks"] == state["stop_after"]:
                raise KeyboardInterrupt
            state["blocks"] += 1
            yield Fake()(block)

    @contextmanager
    def workers():
        yield imap

    monkeypatch.setattr(data, "ARCHIVE", tmp_path / "datasets.tar.gz")
    monkeypatch.setattr(data, "OUT", tmp_path)
    monkeypatch.setattr(data, "BLOCK", 1)
    monkeypatch.setattr(data, "Embedder", Fake)
    monkeypatch.setattr(data, "counter", lambda: words)
    monkeypatch.setattr(data, "workers", workers)
    return state


def test_prepare_and_load(bench):
    data.prepare("hotpotqa")
    d = data.load("hotpotqa")
    assert d.titles == ["Long", "Long", "Long", "Short"]
    assert d.chunks[0].startswith("Long\nw0 w1 ") and d.chunks[-1] == "Short\nonly this"
    assert words(d.chunks[0]) == 401                                        # title + 400
    order = np.random.default_rng(0).choice(2, 2, replace=False)
    assert [q["question"] for q in d.questions] == [["q one", "q two"][i] for i in order]
    assert d.questions[0]["answers"] == ["yes"] and d.questions[0]["evidence"] == ["Long", "Short"]
    assert np.array_equal(d.X, Fake()(d.chunks))
    assert np.array_equal(d.Q, Fake()([PREFIX + q["question"] for q in d.questions]))


def test_interrupted_embedding_resumes(bench, tmp_path):
    bench["stop_after"] = 2
    with pytest.raises(KeyboardInterrupt):
        data.prepare("hotpotqa")
    assert (tmp_path / "hotpotqa_chunks.part.npy").exists() and not (tmp_path / "hotpotqa_chunks.npy").exists()
    with pytest.raises(ValueError, match="python -m bench.data hotpotqa"):
        data.load("hotpotqa")
    bench.update(blocks=0, stop_after=None)
    data.prepare("hotpotqa")
    assert bench["blocks"] == 4                                             # 2 chunks and 2 questions were left
    d = data.load("hotpotqa")
    assert np.array_equal(d.X, Fake()(d.chunks))


def test_load_refuses_stale_vectors(bench, monkeypatch):
    data.prepare("hotpotqa")
    monkeypatch.setattr(Fake, "id", "other model")
    with pytest.raises(ValueError, match="python -m bench.data hotpotqa"):
        data.load("hotpotqa")
    bench["blocks"] = 0
    data.prepare("hotpotqa")                                                # starts over, not a resume
    assert bench["blocks"] == 6 and data.load("hotpotqa").X.shape == (4, 3)


def test_default_embedder_id_is_unchanged(tmp_path):
    for name in FILES:
        (tmp_path / name).write_bytes(b"x")
    head = r"bge-small-en-v1\.5:[0-9a-f]{16}:[0-9a-f]{16}:cls:"
    assert re.fullmatch(head + "256", Embedder(tmp_path).id)
    assert re.fullmatch(head + "512", Embedder(tmp_path, max_tokens=512, threads=1).id)
