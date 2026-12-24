"""Stage 5 gate (ARCHITECTURE section 11): at most 1 flag per check on shuffled dates.
Run from the repo root: .venv/bin/python gates/stage5.py [copy-of-a-radar.db]

The gate runs on research/data/arxiv/six (two years, a thin sample). A database given as argument is reported
too; give a copy, never the live file. Whether the phrases are useful is for the user to judge."""
import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar.brief import ENOUGH, brief, emerging, growing, index  # noqa: E402
from radar.describe import describe  # noqa: E402
from radar.store import Store  # noqa: E402


def six(path):
    data = ROOT / "research/data/arxiv"
    papers = json.load(open(data / "six.json"))["papers"]
    ids = json.load(open(data / "six_ids.json"))
    vectors = np.load(data / "six_bge.npy").astype(np.float32)
    store = Store(path)
    store.db.execute("pragma synchronous=off")
    for i, v in zip(ids, vectors):
        p = papers[i]
        store.add_paper(i, p["title"], p["abs"], p["date"], [p["cat"]], embedding=v)
    store.place(store.load_map(), store.unplaced())
    describe(store)
    return store


def run(store, name, shuffles):
    """Both detectors at a check every 4 weeks, on the real dates and on shuffled ones."""
    topic_of, created, titles, abstracts, vectors = zip(*store.dated_papers())
    topic_of, vectors = np.array(topic_of), np.stack(vectors)
    day = np.array([date.fromisoformat(c[:10]).toordinal() for c in created])
    ends = range(int(day.max()), int(day.min()) + ENOUGH - 2, -28)
    indexed = index(titles, abstracts)
    rng = np.random.default_rng(0)
    print(f"{name}: {len(day)} papers, {(day.max() - day.min() + 1) // 7} weeks, {len(set(topic_of))} topics,"
          f" {len(ends)} checks")
    flags = {}
    for kind, days in [("real", [day])] + [("shuffled", [rng.permutation(day) for _ in range(shuffles)])]:
        g = [len(growing(topic_of, d, e)) for d in days for e in ends]
        p = [len(emerging(indexed, vectors, d, e)) for d in days for e in ends]
        flags[kind] = (np.mean(g), np.mean(p))
        print(f"  {kind:8s} flags per check: growing topics {np.mean(g):.2f} (max {max(g)}),"
              f" emerging phrases {np.mean(p):.2f} (max {max(p)})")
    return flags, indexed


def show(store, indexed):
    topic_of, created, titles, abstracts, vectors = zip(*store.dated_papers())
    day = np.array([date.fromisoformat(c[:10]).toordinal() for c in created])
    found = emerging(indexed, np.stack(vectors), day, int(day.max()))
    print(f"  emerging phrases, 4 weeks to {date.fromordinal(int(day.max()))} (for the user to judge):")
    for f in found:
        growth = f"{f['growth']:.1f}x" if f["growth"] else "new"
        print(f"    {f['phrase']}: {f['recent']} recent, {f['before']} earlier, {growth}; e.g. {titles[f['rows'][0]]}")
    if not found:
        print("    none")
    print("  growing topics at the same date:")
    labels = store.topics()
    for g in growing(np.array(topic_of), day, int(day.max())):
        label = (labels[g["topic"]][1] or "").partition("\n")[0]
        print(f"    {label}: {g['recent']} recent, {g['before']} in the 8 weeks before")


def main():
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        store = six(Path(tmp) / "six.db")
        flags, indexed = run(store, "six", 3)
        show(store, indexed)
        store.db.close()
    ok = max(flags["shuffled"]) <= 1
    if len(sys.argv) > 1:
        store = Store(sys.argv[1])
        extra, indexed = run(store, sys.argv[1], 5)
        show(store, indexed)
        t = time.time()
        reason = brief(store)["reason"]
        print(f"  brief() {time.time() - t:.1f} s, reason: {reason}")
        ok &= max(extra["shuffled"]) <= 1
    print(f"time {time.time() - start:.0f} s")
    print("GATE stage5:", "PASS (shuffled dates only; phrase usefulness is OPEN, the user judges)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
