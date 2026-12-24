"""Stage 6 gate (ARCHITECTURE section 11): beats newest-first on papers you actually save.
Run from the repo root: .venv/bin/python gates/stage6.py [copy-of-a-radar.db]

Without a database: an OFFLINE PROXY on research/data, authors as readers (ARCHITECTURE 3.7). It cannot close
the gate, which needs a person's saved papers. With a database: a replay of its saves, opened read-only."""
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar.brief import RECENT, feed  # noqa: E402


def places(scores, targets):
    """Share of candidates ranked above each target (0 = first); a tie counts half."""
    return [float((scores > scores[t]).mean() + ((scores == scores[t]).sum() - 1) / 2 / len(scores))
            for t in targets]


def readers(authors, before, after):
    """[(saved, targets)] as in research/iteration-3/feed.py."""
    mine = {}
    for i, names in enumerate(authors):
        for name in names:
            mine.setdefault(name, []).append(i)
    found = [([i for i in v if i in before], [i for i in v if i in after])
             for name, v in mine.items() if len(name) > 9]        # very short names are many people
    found = [(s, t) for s, t in found if 3 <= len(s) <= 12 and 1 <= len(t) <= 12]
    order = np.random.default_rng(0).permutation(len(found))[:1500]
    return [found[i] for i in order]


def compare(name, matrix, days, authors, first):
    """Candidates are papers[first:]; the saved ones are the reader's papers before them."""
    n = len(days)
    candidates = list(range(first, n))
    users = readers(authors, range(first), range(first, n))
    rng = np.random.default_rng(0)
    out = {"feed": [], "newest-first": []}
    ids = np.arange(n)
    for saved, targets in users:
        score = np.empty(n - first)
        for p, s, _ in feed(ids, matrix, candidates, saved):
            score[p - first] = s
        target = [t - first for t in targets]
        newest = days[first:] + rng.random(n - first) * .5          # same day: random order
        for kind, values in (("feed", score), ("newest-first", newest)):
            r = np.array(places(values, target))
            out[kind].append((1 - r.mean(), (r < .01).mean()))
    print(f"{name}: {len(users)} readers, {n - first} candidates")
    result = {}
    for kind, v in out.items():
        auc, top = np.array(v).mean(0)
        result[kind] = auc, top
        print(f"  {kind:13s} AUC {auc:.3f}  targets in top 1% {top:.1%}")
    return result


def proxy():
    data = ROOT / "research/data/arxiv"
    papers = json.load(open(data / "six.json"))["papers"]
    ids = json.load(open(data / "six_ids.json"))
    days = np.array([date.fromisoformat(papers[i]["date"][:10]).toordinal() for i in ids])
    order = np.argsort(days, kind="stable")
    days = days[order]
    matrix = np.load(data / "six_bge.npy").astype(np.float32)[order]
    authors = [papers[ids[i]]["authors"] for i in order]
    print("OFFLINE PROXY (authors as readers, not real saves)")
    results = [compare("spec split, last 40% as candidates", matrix, days, authors, int(len(days) * .6)),
               compare(f"product window, last {RECENT} days", matrix, days, authors,
                       int(np.searchsorted(days, days[-1] - RECENT, side="right")))]
    ok = all(r["feed"][k] > r["newest-first"][k] for r in results for k in (0, 1))
    print("proxy:", "PASS" if ok else "FAIL")
    print("real gate (beats newest-first on papers you actually save): OPEN")
    return ok


def replay(path):
    """For every save made after another one: where the feed and newest-first would have put that paper at the
    moment of the save, among the unsaved papers then on the map and dated within the feed's window.
    Returns [(feed place, newest-first place)] and the number of saves that could not be replayed.

    Limits: an unsaved paper leaves no trace; where a save was made from is not recorded, so saves made from the
    feed favour the feed and saves made from a topic page favour newest-first; a revised paper has its new vector."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    rows = db.execute("select id, created, saved_at, embedding from paper where embedding is not null").fetchall()
    there = dict(db.execute("select paper_id, min(at) from placement join revision r on r.id=revision"
                            " group by paper_id"))
    db.close()
    ids = [r[0] for r in rows]
    matrix = np.stack([np.frombuffer(r[3], np.float32) for r in rows]) if rows else None
    day = {r[0]: date.fromisoformat(r[1][:10]).toordinal() for r in rows}
    saves = sorted((r[2], r[0]) for r in rows if r[2] is not None)
    done, skipped = [], 0
    for at, paper in saves:
        before = [p for when, p in saves if when < at]
        if not before:
            continue
        saved_by_then = set(before)
        present = [p for p in ids if p in there and there[p] <= at]
        end = max((day[p] for p in present), default=0)
        candidates = [p for p in present if day[p] > end - RECENT and p not in saved_by_then]
        if paper not in candidates:
            skipped += 1
            continue
        score = {p: s for p, s, _ in feed(ids, matrix, candidates, before)}
        k = [candidates.index(paper)]
        done.append((places(np.array([score[p] for p in candidates]), k)[0],
                     places(np.array([day[p] for p in candidates]), k)[0]))
    return done, skipped


def main():
    if len(sys.argv) < 2:
        sys.exit(0 if proxy() else 1)
    done, skipped = replay(sys.argv[1])
    print(f"replay of real saves: {len(done)} replayed, {skipped} not replayable (too old for the window, or not"
          " on the map yet when saved)")
    if done:
        for name, r in zip(("feed", "newest-first"), np.array(done).T):
            print(f"  {name:13s} AUC {1 - r.mean():.3f}  saves in top 1% {(r < .01).mean():.1%}"
                  f"  median place {np.median(r):.1%}")
    print("Saves made from the feed or a topic page are not marked, so this favours whichever you used. You judge.")


if __name__ == "__main__":
    main()
