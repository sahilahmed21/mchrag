"""Does a flag keep meaning something later? At each checkpoint the product code sees only the past; flagged
topics and phrases are then followed for 4 more weeks and compared with what was not flagged.
Needs dense_bge.npy (embed_dense.py). Run from the repo root."""
import json, sys, tempfile
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from radar import brief
from radar.store import Store

D = ROOT / "research/data/arxiv"
papers, ids = json.load(open(D / "dense.json")), json.load(open(D / "dense_ids.json"))
X = np.load(D / "dense_bge.npy")
X = X / np.linalg.norm(X, axis=1, keepdims=True)
day = np.array([date.fromisoformat(papers[k]["date"][:10]).toordinal() for k in ids])
order = np.lexsort((ids, day)); ids = [ids[i] for i in order]; X, day = X[order], day[order]
start = int(day.min())
week = (day - start) // 7
weeks = int(week.max()) + 1
store = Store(Path(tempfile.mkdtemp()) / "t.db")
added = 0
def upto(last_week):
    global added
    for i in range(added, int((week <= last_week).sum())):
        p = papers[ids[i]]
        store.add_paper(ids[i], p["title"], p["abs"], p["date"][:10], [p["cat"]], embedding=X[i])
    added = int((week <= last_week).sum())
    store.place(store.load_map(), store.unplaced())

H = 28
topic_rows, phrase_rows = {}, {"flagged": [], "control": []}
rng = np.random.default_rng(0)
print(f"{len(ids)} papers, {weeks} weeks")
for t in range(11, weeks - 4):
    upto(t)
    rows = store.dated_papers()
    topic = np.array([r[0] for r in rows]); seen = np.array([date.fromisoformat(r[1]).toordinal() for r in rows])
    end = start + 7 * (t + 1) - 1
    known = np.unique(topic)
    vec = np.stack([r[4] for r in rows])
    C = np.stack([vec[topic == k].mean(0) for k in known]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    later = (day > end) & (day <= end + H)
    future = known[(X[later] @ C.T).argmax(1)]                      # frozen map: later papers join the nearest topic
    base_w = (seen > end - 84) & (seen <= end - 28)                 # the 8 weeks before the flag window
    now_w = (seen > end - 28)
    share = lambda labels, k: (labels == k).sum() / len(labels)
    flags = {"binomial + FDR (shipped)": {g["topic"] for g in brief.growing(topic, seen, end)}}
    g = {k: share(topic[now_w], k) / max(share(topic[base_w], k), 1e-9) for k in known}
    flags["growth > 25% rule"] = {k for k in known if g[k] > 1.25}
    flags["not flagged"] = set(known) - flags["binomial + FDR (shipped)"]
    for name, chosen in flags.items():
        for k in chosen:
            r = share(future, k) / max(share(topic[base_w], k), 1e-9)
            topic_rows.setdefault(name, []).append((t, r))
    # phrases
    indexed = brief.index([r[2] for r in rows], [r[3] for r in rows])
    vocab, paper, word, _ = indexed
    found = brief.emerging(indexed, vec, seen, end)
    def future_share(phrase):
        return sum(bool(phrase in s) for s in later_sets) / len(later_sets)
    later_sets = [brief._in_paper(papers[ids[i]]["title"], papers[ids[i]]["abs"])[1] for i in np.nonzero(later)[0]]
    recent_count = np.bincount(word[now_w[paper]], minlength=len(vocab))
    before_count = np.bincount(word[base_w[paper]], minlength=len(vocab))
    flagged = {f["phrase"] for f in found}
    for f in found:
        w = vocab.index(f["phrase"])
        base = max(before_count[w], .5) / base_w.sum()
        phrase_rows["flagged"].append((t, future_share(f["phrase"]) / base))
        near = np.nonzero((np.abs(recent_count - recent_count[w]) <= max(1, recent_count[w] // 10)))[0]
        near = [c for c in near if vocab[c] not in flagged]
        for c in rng.choice(near, min(5, len(near)), replace=False):    # control: as frequent now, not flagged
            phrase_rows["control"].append((t, future_share(vocab[c]) / (max(before_count[c], .5) / base_w.sum())))
    print(f"week {t}: {len(flags['binomial + FDR (shipped)'])} topics, {len(found)} phrases flagged", flush=True)

def report(title, table):
    print(title)
    for name, v in table.items():
        r = np.array([x for _, x in v])
        if len(r):
            print(f"  {name:26s} n={len(r):5d}  still >=1.25x baseline {np.mean(r >= 1.25):4.0%}  fell below 0.7x {np.mean(r < .7):4.0%}  median {np.median(r):.2f}x")
report("topics, share in weeks +1..+4 against the 8 weeks before the flag window", topic_rows)
report("phrases, same measure", phrase_rows)
