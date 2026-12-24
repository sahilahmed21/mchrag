"""The topic map under 10,000 random operations, and its quality against batch k-means.
Run from the repo root: python acceptance/topic_map.py (the second part needs research/data)."""
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar.store import Store  # noqa: E402
from radar.topics import LO, kmeans  # noqa: E402

CATS = ["a", "b", "c", "d"]


def _state(tm):
    return (tm.of, tm.ids, None if tm.C is None else tm.C.tobytes(), tm.next_id,
            {t: v.tobytes() for t, v in tm.start.items()})


def random_ops(path, ops, seed=0, budget=12, d=12):
    """Random place/remove/weekly/rename/unfollow/reload; every rule is checked after every operation."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(30, d))
    db = Store(path, budget=budget)
    db.db.execute("pragma synchronous=off")
    db.db.execute("create index test_placement_revision on placement(revision)")
    replayed, seen = {}, 0  # the log replayed one operation at a time
    for c in CATS:
        db.follow(c, "2025-01-01")
    tm, serial, done, names = db.load_map(), 0, Counter(), {}

    def add(n):
        nonlocal serial
        centre = rng.integers(len(centres), size=3)
        out = []
        for _ in range(n):
            serial += 1
            v = centres[rng.choice(centre)] + 0.4 * rng.normal(size=d)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            cats = rng.choice(CATS, size=rng.integers(1, 3), replace=False)
            day = str(np.datetime64("2025-01-06") + np.timedelta64(serial // 40, "D"))
            p = db.add_paper(f"r{serial}", "t", "a", day, [str(c) for c in cats], embedding=v)
            tm.vec[p] = v
            out.append(p)
        return out

    for step in range(ops):
        op = rng.choice(["place", "remove", "weekly", "rename", "unfollow", "reload"],
                        p=[0.45, 0.28, 0.1, 0.09, 0.02, 0.06])
        if not tm.of:
            op = "place"  # nothing to act on: keeps the operation count exact
        if op == "place":
            if len(tm.of) > 900:
                op = "remove"
            else:
                db.place(tm, add(int(rng.integers(1, 30))))
        if op == "remove":
            have = sorted(tm.of)
            n = int(rng.integers(1, min(len(have), 40 if len(have) < 900 else 300) + 1))
            pick = [int(p) for p in rng.choice(have, size=n, replace=False)]
            db.commit(tm.remove(pick))
            for p in pick:  # a removed paper loses its vector, as a revised one does in sync
                db.set_embedding(p, None)
                del tm.vec[p]
        elif op == "weekly":
            db.commit(tm.weekly())
        elif op == "rename":
            t = int(rng.choice(tm.ids))
            names[t] = f"name {rng.integers(10 ** 6)}"
            db.rename(t, names[t])
        elif op == "unfollow":
            c = str(rng.choice(CATS))
            db.unfollow(tm, c)
            db.follow(c, "2025-01-01")
        elif op == "reload":
            fresh = db.load_map()
            assert _state(fresh) == _state(tm), "reloaded map differs"
            tm = fresh
        done[str(op)] += 1

        db.check(complete=True)
        current = db.current()
        assert current == tm.of
        for p, t, rev in db.db.execute(
                "select paper_id, topic_id, revision from placement where revision > ? order by revision", (seen,)):
            replayed[p], seen = t, rev
        if op == "unfollow":  # its papers and their placements are gone by design
            kept = {r[0] for r in db.db.execute("select id from paper")}
            replayed = {p: t for p, t in replayed.items() if p in kept}
        assert {p: t for p, t in replayed.items() if t is not None} == current, "replay differs"
        if step % 100 == 0 or step == ops - 1:
            assert db.replay() == current, "full replay differs"
        live = {r[0] for r in db.db.execute("select id from topic where gone_rev is null")}
        assert live == set(tm.ids) and set(tm.of.values()) == live and len(live) <= budget
        if op in ("remove", "weekly", "unfollow") and len(live) > 1:
            assert min(map(len, tm.members.values())) >= LO, "small topic left"
        stored = dict(db.db.execute("select id, name from topic"))
        assert all(stored[t] == n for t, n in names.items()), "name lost"
    assert _state(db.load_map()) == _state(tm)
    events = Counter(r[0] for r in db.db.execute("select kind from topic_event"))
    assert all(events[k] for k in ("born", "split", "merge", "dissolve")), events
    return done


def neighbour_share(nn, labels):
    return float((labels[nn] == labels[:, None]).mean())


def quality(path):
    data = ROOT / "research/data/arxiv"
    papers = json.load(open(data / "six.json"))["papers"]
    ids = json.load(open(data / "six_ids.json"))
    X = np.load(data / "six_bge.npy")
    order = sorted(range(len(ids)), key=lambda i: (papers[ids[i]]["date"], ids[i]))
    X, ids = X[order], [ids[i] for i in order]

    db = Store(path, budget=150)
    db.db.execute("pragma synchronous=off")
    rows = [db.add_paper(a, papers[a]["title"], papers[a]["abs"], papers[a]["date"], ["x"], embedding=X[i])
            for i, a in enumerate(ids)]
    tm = db.load_map()
    db.place(tm, rows)
    db.check(complete=True)
    assert db.replay() == db.current() == tm.of and len(tm.of) == len(ids)

    Xd = X.astype(np.float32)
    nn = []
    for a in range(0, len(ids), 2048):
        sim = Xd[a:a + 2048] @ Xd.T
        sim[np.arange(len(sim)), np.arange(a, a + len(sim))] = -np.inf
        nn.append(np.argpartition(-sim, 10, axis=1)[:, :10])
    nn = np.concatenate(nn)

    topics = len(tm.ids)
    ours = neighbour_share(nn, np.array([tm.of[p] for p in rows]))
    # the best of three seeds, so the baseline is not a weak one
    batch = max(neighbour_share(nn, kmeans(Xd, topics, iters=50, seed=s)) for s in range(3))
    events = Counter(r[0] for r in db.db.execute("select kind from topic_event"))
    print(f"quality: {len(ids)} papers, {topics} topics, events {dict(sorted(events.items()))}")
    print(f"quality: neighbours in same topic: map {ours:.4f}, batch k-means {batch:.4f}, ratio {ours / batch:.1%}")
    return ours / batch


def main():
    with tempfile.TemporaryDirectory() as tmp:
        t = time.time()
        done = random_ops(Path(tmp) / "ops.db", 10_000)
        print(f"random: {sum(done.values())} operations {dict(sorted(done.items()))}")
        print(f"random: every rule kept, replay equals current map, reload identical ({time.time() - t:.0f} s)")
        t = time.time()
        ratio = quality(Path(tmp) / "six.db")
        print(f"quality: {time.time() - t:.0f} s")
    ok = ratio >= 0.95
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
