"""Can routing through the MCH tree find more labelled evidence than exact search on the same vectors?
The paper reports higher recall than flat retrieval. Uses cached BGE-small vectors, not BGE-m3 and no LLM, so it
tests the retrieval mechanism only. Run: uv run --python .venv/bin/python --with pyarrow research/iteration-4/recall_vs_flat.py"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/experiments")]
from acceptance.search import load
from mch import Tree, nrm

V = ROOT / "research/data/retrieval"
for name in ("scifact", "nfcorpus", "scidocs"):
    docs, queries, gold = load(name)
    X = nrm(np.load(V / f"r_{name}_bge_c.npy").astype(np.float32))
    Q = nrm(np.load(V / f"r_{name}_bge_q.npy").astype(np.float32))
    assert len(X) == len(docs) and len(Q) == len(queries)
    ids = [d[0] for d in docs]
    S = Q @ X.T
    for q, (qid, _) in enumerate(queries):              # a query that is itself a document may not return itself
        for j, d in enumerate(ids):
            if d == qid: S[q, j] = -2
    present = set(ids)
    def recall(top, qid):
        g = gold[qid] & present
        return len({ids[j] for j in top} & g) / len(g) if g else np.nan
    flat = np.nanmean([recall(np.argsort(-S[q])[:10], qid) for q, (qid, _) in enumerate(queries)])
    print(f"{name}: {len(X)} docs, {len(queries)} queries. exact search: gold recall@10 {flat:.4f}")
    for label, kw, W in (("paper settings, beam 4", {}, 4), ("adaptive beam 4", {"adaptive": True, "delta": .02}, 4),
                         ("beam 16", {}, 16), ("beam 64", {}, 64)):
        t = Tree(X, **kw); t.build(range(len(X)))
        found, share, wins, losses = [], [], 0, 0
        for q, (qid, _) in enumerate(queries):
            F, _ = t.route(Q[q], W)
            c = np.array(sorted({i for u in F for i in u.ids}))
            r = recall(c[np.argsort(-S[q, c])[:10]], qid); e = recall(np.argsort(-S[q])[:10], qid)
            found.append(r); share.append(len(c) / len(X)); wins += r > e; losses += r < e
        print(f"  {label:24s} gold recall@10 {np.nanmean(found):.4f}  corpus scored {np.mean(share):5.1%}  better than exact on {wins}, worse on {losses} queries")
