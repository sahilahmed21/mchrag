"""Does a better ranker than 'mean similarity to saved' exist? Same author proxy as acceptance/feed.py.
Settings are picked on half of the readers and reported on the other half. Run from the repo root."""
import json, sys
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from acceptance.feed import places, readers

data = ROOT / "research/data/arxiv"
papers = json.load(open(data / "six.json"))["papers"]
ids = json.load(open(data / "six_ids.json"))
days = np.array([date.fromisoformat(papers[i]["date"][:10]).toordinal() for i in ids])
order = np.argsort(days, kind="stable"); days = days[order]
X = np.load(data / "six_bge.npy").astype(np.float64)[order]
authors = [papers[ids[i]]["authors"] for i in order]
n, first = len(days), int(len(days) * .6)
users = readers(authors, range(first), range(first, n))
past, C = X[:first], X[first:]
mean_past = past.mean(0)
G = (past - mean_past).T @ (past - mean_past) / first          # background scatter, shared by all readers

def mean_sim(S): return C @ X[S].mean(0)
def max_sim(S): return (C @ X[S].T).max(1)
def top3(S):
    s = np.sort(C @ X[S].T, axis=1); return s[:, -3:].mean(1)
def ridge(lam):                                                # linear classifier: saved against all past papers
    inv = np.linalg.inv(G + lam * np.eye(X.shape[1]))
    return lambda S: C @ (inv @ (X[S].mean(0) - mean_past))
def blend(lam, w):
    r = ridge(lam)
    def f(S):
        a, b = mean_sim(S), r(S)
        return w * (a - a.mean()) / a.std() + (1 - w) * (b - b.mean()) / b.std()
    return f

methods = {"mean similarity (shipped)": mean_sim, "max similarity": max_sim, "mean of 3 nearest": top3}
methods |= {f"classifier lam={l}": ridge(l) for l in (.001, .003, .01, .03, .1)}
methods |= {f"blend lam=.01 w={w}": blend(.01, w) for w in (.25, .5, .75)}
res = {}
for name, f in methods.items():
    rows = []
    for S, T in users:
        r = np.array(places(f(S), [t - first for t in T]))
        rows.append((1 - r.mean(), (r < .01).mean()))
    res[name] = np.array(rows)
half = len(users) // 2
print(f"{len(users)} readers; tune on {half}, test on {len(users) - half}")
for name, v in res.items():
    print(f"  {name:28s} tune AUC {v[:half,0].mean():.3f} top1% {v[:half,1].mean():.1%} | test AUC {v[half:,0].mean():.3f} top1% {v[half:,1].mean():.1%}")
best = max((k for k in res if k != "mean similarity (shipped)"), key=lambda k: res[k][:half, 1].mean())
rng = np.random.default_rng(0)
for j, what in ((0, "AUC"), (1, "top 1%")):
    d = res[best][half:, j] - res["mean similarity (shipped)"][half:, j]
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"picked on tune half: {best}. test {what} difference {d.mean():+.4f}, 95% CI [{np.percentile(boot,2.5):+.4f}, {np.percentile(boot,97.5):+.4f}]")
