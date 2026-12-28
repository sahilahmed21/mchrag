"""Tree gate: the MCHRAG routing tree over every paper of a database, built in one go and grown by insertion.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python gates/tree.py [radar.db]     (needs the embedding model)

Exit 1 if check() or the full-beam comparison with exact search fails. The other numbers are reported, not judged.
"""
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar.embed import Embedder                # noqa: E402
from radar.search import PREFIX                 # noqa: E402
from radar.tree import Tree                     # noqa: E402

BEAMS, K, QUERIES, FULL = (4, 8, 16, 32, 64, 128), 8, 300, 20


def load(path):
    """Papers with a vector, oldest first: ids, vectors, titles."""
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    rows = db.execute("select id, embedding, title from paper where embedding is not null"
                      " order by created, arxiv_id").fetchall()
    db.close()
    ids, blobs, titles = zip(*rows)
    return np.array(ids, np.int64), np.frombuffer(b"".join(blobs), np.float32).reshape(len(ids), -1), titles


def report(tree, ids, vectors, asked, papers):
    """Prints shape, checks and the beam table; False when a check fails. asked[i] is the title of paper papers[i]."""
    leaves = tree.leaves()
    depth = 0
    node = leaves[0]
    while node:
        node, depth = node.parent, depth + 1
    single = sum(len(n.members) == 1 for n in leaves) / len(leaves)
    print(f"leaves {len(leaves):,}, {single:.1%} with one paper, depth {depth}")

    started = time.perf_counter()
    try:
        tree.check()
        ok = True
        print(f"check(): passed ({time.perf_counter() - started:.1f} s)")
    except ValueError as error:
        ok = False
        print(f"check(): FAILED, {error}")

    wrong = 0
    for q in asked[:FULL]:
        found, scored = tree.search(q, K, beam=len(tree))
        best = ids[np.argsort(-(vectors @ q), kind="stable")[:K]]
        wrong += scored != len(ids) or [i for i, _ in found] != best.tolist()
    print(f"full beam equals exact on {FULL - wrong} of {FULL} queries")

    exact = []
    for q, paper in zip(asked, papers):
        best = ids[np.argsort(-(vectors @ q), kind="stable")[:K + 1]]
        exact.append(set([i for i in best.tolist() if i != paper][:K]))
    print(f"{'beam':>6} {'exact top 8 found':>18} {'papers scored':>14} {'ms per query':>13}")
    for beam in BEAMS:
        hits = scored = 0
        started = time.perf_counter()
        results = [tree.search(q, K + 1, beam=beam) for q in asked]
        spent = time.perf_counter() - started
        for (found, n), want, paper in zip(results, exact, papers):
            hits += len(want & set([i for i, _ in found if i != paper][:K]))
            scored += n
        print(f"{beam:>6} {hits / (K * len(asked)):>18.3f} {scored / (len(asked) * len(ids)):>14.3f}"
              f" {1000 * spent / len(asked):>13.2f}", flush=True)
    return ok and not wrong


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "radar.db"
    ids, vectors, titles = load(path)
    papers = ids[-QUERIES:].tolist()
    asked = Embedder()([PREFIX + t for t in titles[-QUERIES:]])
    load_now = lambda: f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs"
    print(f"{len(ids):,} papers from {path}, {len(asked)} title queries; {load_now()}\n", flush=True)

    print("== built in one go ==")
    started = time.perf_counter()
    tree = Tree.build(ids.tolist(), vectors)
    print(f"build {time.perf_counter() - started:.1f} s; {load_now()}", flush=True)
    ok = report(tree, ids, vectors, asked, papers)

    half = len(ids) // 2
    print(f"\n== built on the first {half:,}, grown by insertion to {len(ids):,} ==")
    started = time.perf_counter()
    tree = Tree.build(ids[:half].tolist(), vectors[:half])
    print(f"build of the first half {time.perf_counter() - started:.1f} s")
    started = time.perf_counter()
    for i in range(half, len(ids)):
        tree.insert(int(ids[i]), vectors[i])
    spent = time.perf_counter() - started
    print(f"{len(ids) - half:,} inserts in {spent:.1f} s, {1000 * spent / (len(ids) - half):.2f} ms per insert;"
          f" {load_now()}", flush=True)
    ok = report(tree, ids, vectors, asked, papers) and ok

    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
