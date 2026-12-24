"""The topic map against EraRAG's grouping step (arXiv 2506.20963, Algorithm 1: random hyperplanes, buckets held
within size bounds), layer 0 only, no LLM summaries. Same stream, same vectors, about the same number of groups.
DEV: 'adjacent' is Gray-code order; an oversize bucket is split by 2-means (generous: the paper leaves it open).
Run from the repo root."""
import json, sys, tempfile
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/experiments")]
from mch import split2
from radar.store import Store

D = ROOT / "research/data/arxiv"
papers, ids = json.load(open(D / "six.json"))["papers"], json.load(open(D / "six_ids.json"))
X = np.load(D / "six_bge.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
order = np.lexsort((ids, [papers[i]["date"] for i in ids])); ids = [ids[i] for i in order]; X = X[order]
N, half = len(ids), len(ids) // 2

def gray_rank(bits):                       # position of each code in Gray-code order: neighbours differ by one bit
    b = bits.copy()
    for j in range(1, b.shape[1]): b[:, j] ^= b[:, j - 1]
    return b.dot(1 << np.arange(b.shape[1] - 1, -1, -1, dtype=np.int64))

def lsh(planes, smin, smax, seed):
    rank = gray_rank((X @ np.random.default_rng(seed).normal(size=(X.shape[1], planes)).astype(np.float32) >= 0).astype(np.int64))
    groups, start, nxt = {}, {}, 0         # id -> members; id -> lowest code rank it owns
    def new(members, at):
        nonlocal nxt
        groups[nxt] = members; start[nxt] = at; nxt += 1
    def split(g):
        M = groups[g]; side = split2(X[M])
        a = [m for m, s in zip(M, side) if not s]; b = [m for m, s in zip(M, side) if s]
        big, small = (a, b) if len(a) >= len(b) else (b, a)
        groups[g] = big; new(small, max(start[g], int(min(rank[small]))))
    order_ = np.argsort(rank[:half], kind="stable")                    # initial build on the first half
    buckets = np.split(order_, np.nonzero(np.diff(rank[order_]))[0] + 1)
    def parts(M):                                                      # oversize bucket: split until within Smax
        if len(M) <= smax: return [M]
        side = split2(X[M]); return parts([m for m, t in zip(M, side) if not t]) + parts([m for m, t in zip(M, side) if t])
    cur = []
    for bucket in buckets:
        for piece in parts(bucket.tolist()):
            if len(piece) >= smin:                                     # big enough to stand alone
                if cur and len(cur) + len(piece) <= smax: cur, piece = [], cur + piece
                elif cur: new(cur, int(rank[cur[0]])); cur = []
                new(piece, int(rank[piece[0]]))
            else:                                                      # undersize: merge with adjacent codes
                cur = cur + piece
                if len(cur) >= smin: new(cur, int(rank[cur[0]])); cur = []
    if cur: new(cur, int(rank[cur[0]]))
    at_half = {m: g for g, M in groups.items() for m in M}
    keys = sorted(groups, key=start.get)
    for i in range(half, N):                                           # incremental: into the bucket owning the code
        k = np.searchsorted([start[g] for g in keys], rank[i], side="right") - 1
        g = keys[max(k, 0)]; groups[g].append(i)
        if len(groups[g]) > smax: split(g); keys = sorted(groups, key=start.get)
    lab = np.empty(N, int)
    for g, M in groups.items(): lab[M] = g
    return lab, at_half

def radar():
    store = Store(Path(tempfile.mkdtemp()) / "t.db")
    def add(a, b):
        for i in range(a, b):
            p = papers[ids[i]]
            store.add_paper(f"{i:06d}", p["title"], p["abs"], p["date"][:10], [p["cat"]], embedding=X[i])
        store.place(store.load_map(), store.unplaced())
        return [r[0] for r in store.dated_papers()]
    first = add(0, half); end = add(half, N)
    return np.array(end), dict(enumerate(first))

def kmeans(k, seed=0, it=30):
    rng = np.random.default_rng(seed); C = X[rng.choice(N, k, replace=False)].copy()
    for _ in range(it):
        a = (X @ C.T).argmax(1)
        for j in range(k):
            if (a == j).any(): C[j] = X[a == j].sum(0)
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return (X @ C.T).argmax(1)

sample = np.random.default_rng(0).choice(N, 2000, replace=False)
S = X[sample] @ X.T; S[np.arange(len(sample)), sample] = -2
near = np.argpartition(-S, 10, axis=1)[:, :10]
share = lambda lab: float((lab[near] == lab[sample][:, None]).mean())
def report(name, lab, at_half=None):
    k = len(np.unique(lab))
    kept = f"{np.mean([lab[m] == g for m, g in at_half.items()]):4.0%}" if at_half else "  -"
    print(f"  {name:32s} groups {k:4d}  neighbours {share(lab):.3f} ({share(lab) / share(kmeans(k)):4.0%} of k-means)  kept from halfway {kept}")
print(f"six: {N} papers, second half arrives incrementally")
report("topic map (shipped)", *radar())
for planes in (6, 8, 16, 24):
    runs = [lsh(planes, 65, 195, s) for s in range(3)]
    report(f"EraRAG grouping, {planes} hyperplanes", *runs[0])
    print(f"      other seeds: neighbours {', '.join(f'{share(r[0]):.3f}' for r in runs[1:])}")
