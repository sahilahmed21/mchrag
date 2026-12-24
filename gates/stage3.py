"""Stage 3 gate: the product's search on BEIR (ARCHITECTURE table 3.6) and its latency at 100,000 papers.

uv run --python .venv/bin/python --with pyarrow gates/stage3.py        (pyarrow reads the BEIR parquet files)
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar.embed import Embedder                # noqa: E402
from radar.search import PREFIX, Search         # noqa: E402
from radar.store import Store                   # noqa: E402

DATA = ROOT / "research" / "data"
TOLERANCE = 0.01
TARGET = {"scifact": ("hybrid", 0.722), "nfcorpus": ("hybrid", 0.364), "scidocs": ("related", 0.342)}
TABLE = {"scifact": {"keywords": 0.684, "bge alone": 0.698, "hybrid": 0.722},
         "nfcorpus": {"keywords": 0.323, "bge alone": 0.349, "hybrid": 0.364},
         "scidocs": {"keywords": 0.257, "bge alone": 0.342, "hybrid": 0.329}}
SAMPLE, MIN_COSINE, MEAN_COSINE = 64, 0.98, 0.99      # cached against product vectors


def load(name):
    """The subset and row order of research/iteration-3/ret.py, which the cached vectors follow."""
    read = lambda k: pq.read_table(sorted((DATA / "beir" / name / k).glob("*.parquet"))[0])
    corpus, queries = read("corpus"), pq.read_table(DATA / "beir" / name / "queries" / "test.parquet")
    qrels = pq.read_table(sorted((DATA / "beir" / name / "qrels").glob("test.parquet"))[0]).to_pydict()
    gold = {}
    for q, d, s in zip(qrels["query_id"], qrels["corpus_id"], qrels["score"]):
        if s > 0:
            gold.setdefault(q, set()).add(d)
    ids, qids = corpus["_id"].to_pylist(), queries["_id"].to_pylist()
    rng = np.random.default_rng(0)
    qs = [i for i, x in enumerate(qids) if x in gold]
    qs = sorted(rng.choice(qs, min(300, len(qs)), False))
    keep = np.arange(len(ids))
    if len(ids) > 6000:
        wanted = set().union(*[gold[qids[i]] for i in qs])
        inside = [i for i, x in enumerate(ids) if x in wanted]
        rest = np.setdiff1d(keep, inside)
        keep = np.sort(np.concatenate([inside, rng.choice(rest, 6000 - len(inside), False)]))
    titles, texts, qtext = corpus["title"].to_pylist(), corpus["text"].to_pylist(), queries["text"].to_pylist()
    docs = [(ids[i], titles[i] or "", texts[i]) for i in keep]
    return docs, [(qids[i], qtext[i]) for i in qs], gold


def ndcg(ranked, query_id, relevant):
    hits = [d != query_id and d in relevant for d in ranked[:10]]
    ideal = sum(1 / np.log2(j + 2) for j in range(min(10, len(relevant))))
    return sum(h / np.log2(j + 2) for j, h in enumerate(hits)) / ideal


def quality(name, embedder, tmp):
    docs, queries, gold = load(name)
    cached = np.load(DATA / "retrieval" / f"r_{name}_bge_c.npy")
    assert len(cached) == len(docs), f"{name}: {len(cached)} cached vectors, {len(docs)} documents"

    sample = np.random.default_rng(0).choice(len(docs), SAMPLE, False)
    mine = embedder([f"{docs[i][1]}\n{docs[i][2]}" for i in sample])
    cached = cached / np.linalg.norm(cached, axis=1, keepdims=True)
    cos = (mine * cached[sample]).sum(1)
    same_row = int(((mine @ cached.T).argmax(1) == sample).sum())
    print(f"{name}: {len(docs)} docs, {len(queries)} queries; cached against product vectors on {SAMPLE}: "
          f"cosine mean {cos.mean():.4f} min {cos.min():.4f}, nearest cached row is its own {same_row}/{SAMPLE}")
    assert cos.mean() >= MEAN_COSINE and cos.min() >= MIN_COSINE, f"{name}: cached vectors do not match"

    store = Store(tmp / f"{name}.db")
    store.db.execute("begin")
    of = {}                                     # paper id -> corpus id
    for (cid, title, text), v in zip(docs, cached):
        pid = store.db.execute("insert into paper(arxiv_id, title, abstract, created, embedding) values (?,?,?,?,?)",
                               (cid, title, text, "2026-01-05", v.astype(np.float32).tobytes())).lastrowid
        of[pid] = cid
    store.db.execute("commit")
    search = Search(store, embedder)

    scores = {"keywords": [], "bge alone": [], "hybrid": []}
    plain = []
    for qid, text in queries:
        vector = embedder([PREFIX + text])[0]
        for key, ids in (("keywords", search.keywords(text)),
                         ("bge alone", [p for p, _ in search.nearest(vector)]),
                         ("hybrid", [p for p, _ in search.search(text)])):
            scores[key].append(ndcg([of[p] for p in ids], qid, gold[qid]))
        if name == "scidocs":
            plain.append(ndcg([of[p] for p, _ in search.nearest(embedder([text])[0])], qid, gold[qid]))
    means = {k: float(np.mean(v)) for k, v in scores.items()}

    if name == "scidocs":       # through related() itself: the query as a paper, present only while asked about
        values = []
        for qid, text in queries:
            vector = embedder([PREFIX + text])[0]
            pid = store.add_paper("query:" + qid, "", "", "2026-01-05", [], embedding=vector)
            values.append(ndcg([of[p] for p, _ in search.related(pid)], qid, gold[qid]))
            store.db.execute("delete from paper where id=?", (pid,))
        means["related"] = float(np.mean(values))

    for key, value in means.items():
        ref = TABLE[name]["bge alone" if key == "related" else key]
        print(f"  {key:10s} nDCG@10 {value:.3f}  table {ref:.3f}  {value - ref:+.3f}")
    if plain:
        print(f"  (info) title embedded without the question prefix, vectors only: {np.mean(plain):.3f}")
    store.db.close()
    metric, target = TARGET[name]
    ok = abs(means[metric] - target) <= TOLERANCE
    print(f"  {'ok' if ok else 'MISS'}: {metric} {means[metric]:.4f}, target {target} +-{TOLERANCE}")
    return ok


def latency(embedder, tmp, n=100_000, rounds=30):
    """Real arXiv titles and abstracts, repeated, so word frequencies are realistic; random unit vectors."""
    papers = list(json.loads((DATA / "arxiv" / "six.json").read_text())["papers"].values())
    vectors = np.random.default_rng(0).standard_normal((n, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    store = Store(tmp / "big.db")
    store.db.execute("begin")
    store.db.executemany(
        "insert into paper(arxiv_id, title, abstract, created, embedding) values (?,?,?,?,?)",
        ((f"s{i}", papers[i % len(papers)]["title"], papers[i % len(papers)]["abs"], "2026-01-05",
          vectors[i].tobytes()) for i in range(n)))
    store.db.execute("commit")
    search = Search(store, embedder)
    queries = [papers[i]["title"][:500] for i in range(0, rounds * 100, 100)]
    embedder(["warm up"])

    def timed(call, items):
        out = []
        for x in items:
            start = time.perf_counter()
            call(x)
            out.append((time.perf_counter() - start) * 1000)
        return f"median {np.median(out):.0f} ms, max {max(out):.0f} ms"

    start = time.perf_counter()
    search._vectors()
    print(f"latency at {n:,} papers, {rounds} title queries")
    print(f"  load vectors (first query, and after any database change): {(time.perf_counter() - start) * 1000:.0f} ms")
    print(f"  embed query:   {timed(lambda q: embedder([PREFIX + q]), queries)}")
    print(f"  vector scan:   {timed(lambda i: search.nearest(vectors[i], 50), range(rounds))}")
    print(f"  keyword:       {timed(search.keywords, queries)}")
    print(f"  search total:  {timed(search.search, queries)}")
    print(f"  related total: {timed(search.related, range(1, rounds + 1))}")


def main():
    started = time.time()
    embedder = Embedder()
    with tempfile.TemporaryDirectory() as tmp:
        ok = [quality(name, embedder, Path(tmp)) for name in TARGET]
        latency(embedder, Path(tmp))
    print(f"time {time.time() - started:.0f} s")
    print(f"GATE stage3: {'PASS' if all(ok) else 'FAIL'}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
