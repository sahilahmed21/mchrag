"""Second data sets for the ranking chosen on `six` (feed_methods.py). Fixed beforehand: blend w=0.5, lam=0.01,
and the classifier at lam=0.003, each against mean similarity. Run from the repo root: ... feed_confirm.py other|dense"""
import json, sys
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from acceptance.feed import places, readers

name = sys.argv[1]
D = ROOT / "research/data/arxiv"
papers, ids = json.load(open(D / f"{name}.json")), json.load(open(D / f"{name}_ids.json"))
if "papers" in papers: papers = papers["papers"]
days = np.array([date.fromisoformat(papers[i]["date"][:10]).toordinal() for i in ids])
order = np.argsort(days, kind="stable"); days = days[order]
X = np.load(D / f"{name}_bge.npy").astype(np.float64)[order]
X /= np.linalg.norm(X, axis=1, keepdims=True)
n, first = len(days), int(len(days) * .6)
users = readers([papers[ids[i]]["authors"] for i in order], range(first), range(first, n))
past, C = X[:first], X[first:]
mu = past.mean(0); G = (past - mu).T @ (past - mu) / first
z = lambda s: (s - s.mean()) / s.std()
inv = {l: np.linalg.inv(G + l * np.eye(X.shape[1])) for l in (.003, .01)}
methods = {"mean similarity (shipped)": lambda S: C @ X[S].mean(0),
           "classifier lam=0.003": lambda S: C @ (inv[.003] @ (X[S].mean(0) - mu)),
           "blend w=0.5 lam=0.01": lambda S: z(C @ X[S].mean(0)) + z(C @ (inv[.01] @ (X[S].mean(0) - mu)))}
res = {}
for m, f in methods.items():
    rows = []
    for S, T in users:
        r = np.array(places(f(S), [t - first for t in T])); rows.append((1 - r.mean(), (r < .01).mean()))
    res[m] = np.array(rows)
print(f"{name}: {len(users)} readers, {n - first} candidates")
rng = np.random.default_rng(0)
base = res["mean similarity (shipped)"]
for m, v in res.items():
    line = f"  {m:28s} AUC {v[:,0].mean():.3f}  top1% {v[:,1].mean():.1%}"
    if m != "mean similarity (shipped)":
        for j, what in ((0, "AUC"), (1, "top1%")):
            d = v[:, j] - base[:, j]
            b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            line += f"  | {what} {d.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}]"
    print(line)
