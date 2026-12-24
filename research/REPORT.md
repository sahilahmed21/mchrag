# MCHRAG: is it worth building on, and as what?

Research date: 2026-12-24. Paper: [arXiv 2612.25238](https://arxiv.org/abs/2612.25238).

> **Superseded in part.** This is the first research iteration. The current design is in [ARCHITECTURE.md](ARCHITECTURE.md).
> Two conclusions here did not hold up later:
> - Section 4.4 suggests that few topics change per update. At real weekly volume with weekly tidying, about 44% of topics in the size-limited map changed by more than 20% each week.
> - Sections 6 to 8 recommend a size-limited tree, HNSW and LLM summaries. Later tests removed all three.

Evidence labels: **[Tested]** run here, **[Source]** read in code, **[Documented]** stated in a paper, **[Inference]** reasoning, **[Proposal]** design not yet built.

## 1. Executive summary

**Decision:** should MCHRAG's index be the core of a learning/research product, and in what form?

**Answer:** do not build it as a faster search engine. Use a simplified version of its tree as a **living topic map**: a structure that stays current as documents arrive and shows which topics changed. Use exact or HNSW search for retrieval.

Why:

1. HNSW reached the same accuracy with 2.5 to 6 times fewer vector comparisons than our best tree, and it also accepts inserts without a rebuild. [Tested]
2. Two of the paper's main ideas did not pay off. Using 3 centroids cost more than it gained, and the radius gate filled the index with one-document buckets. [Tested]
3. The incremental part does work. Growing the tree cost little or no accuracy compared with rebuilding it, while a fixed-centroid index (IVF) degraded. [Tested]
4. The tree is stable. Adding 1% more documents materially changed only 2 to 4% of buckets. Re-clustering from scratch preserved almost none. [Tested]

**Main risk:** we have not shown that the buckets make sense to a person as topics. Test that before building the product around it (stage 1 of the roadmap).

## 2. Problem and current state

- The repository holds only a README and an icon, so there is no existing design to preserve.
- Constraints: one developer, a 14-thread laptop, no NVIDIA GPU. An LLM would be a hosted API.
- Assumed scale: up to about 100,000 chunks for one user or small team. This is an assumption, not a stated requirement.
- Goal: learn the internals, produce honest research, and end with something usable.

## 3. How the mechanism works

The paper builds a tree from embeddings alone, without LLM calls. Each node keeps up to 3 centroids and a radius. A query walks down the tree keeping the best few branches, then scores every chunk in the buckets it reaches. An insert takes the same walk, joins a bucket if it falls within the radius, and otherwise starts a new bucket. Full buckets split.

This is a vector index. Its real peers are IVF, SPFresh and HNSW, not GraphRAG. EraRAG shows the difference: its code uses a tree to decide which summaries to rewrite (`Core/Graph/TreeGraphDynamic.py:318`, `:359`, `:422`), then retrieves tree nodes by ordinary vector search (`Core/Query/BasicQuery.py:14`). [Source, [EraRAG](https://github.com/EverM0re/EraRAG-Official) commit `6e53667`]

## 4. Experiments

### Setup

| Name | Chunks | Questions | Embedding |
|---|---|---|---|
| SciFact | 5,183 | 300 | Cohere v3, 1024 dimensions |
| MuSiQue subset | 5,120 | 418 | BGE-small, 384 dimensions |
| FiQA subset | 12,000 | 648 | Cohere v3 |
| FiQA full | 57,638 | 648 | Cohere v3 |

The cost metric is the **share of the corpus compared per query**, counting routing. It does not depend on CPU speed. "Agreement" is the overlap with the exact top 10.

### 4.1 Share of corpus compared to reach 95% agreement (lower is better)

| Index | SciFact | MuSiQue | FiQA 12k | FiQA 57k |
|---|---|---|---|---|
| HNSW | 6.5% | 9.8% | 3.5% | about 1.1% |
| IVF, rebuilt | 21.5% | 22.8% | 10.9% | 5.8% |
| Tree, 1 centroid, no gate | 24.5% | 25.6% | 13.0% | 6.2% |
| Tree, 3 centroids, no gate | 28.9% | 30.7% | 16.2% | not run |
| Tree, 3 centroids, gate (paper) | 33.2% | 34.2% | 21.1% | not run |

[Tested] Three insertion orders on FiQA 12k gave 13.0 to 13.4% for the tree and 10.9 to 11.3% for IVF, so that ordering holds. The 57k tree figure comes from an index that was half built and half inserted. The 57k HNSW figure is read between two measured points: 92.5% agreement at 0.8% and 96.4% at 1.2%.

### 4.2 Each idea on its own

- **3 centroids.** At equal beam width they do raise agreement (91.3% against 88.1%, FiQA 12k, beam 16), but the extra comparisons cost more than that is worth. A wider beam with 1 centroid is cheaper.
- **Radius gate.** On FiQA 12k, 3,902 of 5,811 buckets held one document. The paper gives no value for its tolerance, so four more were tried on SciFact. None beat the ungated 3-centroid tree by more than 1 point. The best one (tolerance 1.0) effectively switches the gate off.
- **Algorithm 1 exactly as written** (no minimum size) produced 5,183 buckets for 5,183 documents on SciFact.
- **LSH coarse split.** One random hyperplane puts about 30% of a query's true top 10 on the other side; four put away 72 to 78%. This matters if the groups are hard boundaries. The prototype leaves this step out, so the tree results above do not include that loss.
- **Hierarchy.** Scoring every bucket centroid directly matched walking the tree at 5k and 12k. The tree helped only at 57k (6.2% against 7.5%).

### 4.3 Growing from 50% to 100% of the corpus

Share compared for 95% agreement. "By topic" means whole topics arrive that the first half never saw.

| Case | Tree grown | Tree rebuilt | IVF grown | IVF rebuilt |
|---|---|---|---|---|
| SciFact, random | 24.1% | 24.5% | 26.1% | 21.3% |
| SciFact, by topic | 25.4% | 25.3% | 28.7% | 22.0% |
| FiQA 12k, by topic | 14.4% | 13.2% | 17.7% | 11.8% |

[Tested] The tree splits full buckets and IVF does not; that is the likely reason for the gap [Inference]. SPFresh-style reassignment after a split made no measurable difference at 5k. HNSW was nearly unaffected by arrival order at 12k and 57k.

### 4.4 Topic stability: the useful result

Start with 90% of the corpus, then add documents. "Changed" means a bucket's membership differs by more than 20%.

| Documents added | Buckets touched | Buckets changed |
|---|---|---|
| +1% | 9 to 34% | 2 to 4% |
| +5% | 25 to 84% | 6 to 13% |
| +11% | 44 to 95% | 17 to 25% |

[Tested on all four corpora, both arrival orders] Re-clustering from scratch, with a shuffled order or k-means, preserved 0 to 1% of old buckets at the same threshold (not run on FiQA 57k). Rebuilding the tree in the original arrival order preserves them as well as inserting does, because the method is deterministic.

Two consequences:

- If each bucket has an LLM summary, refreshing only changed buckets avoids most of the work. Refreshing every *touched* bucket often does not.
- The buckets depend on arrival order. They are *a* grouping, not *the* true topics. The interface must not claim otherwise.

## 5. Claims ledger

| Claim | Confidence | What is still missing |
|---|---|---|
| The tree is not competitive with HNSW for search | High up to 57k | Millions of vectors, or disk storage |
| 3 centroids and the gate do not pay off | Medium-high | The authors' settings; they are unpublished |
| Growth by splitting holds accuracy | High for doubling | Longer growth, deletes, true time order |
| Few buckets change per small update | High | Upper tree levels were not measured |
| Buckets are meaningful topics | **Unknown** | Human check, stage 1 |
| Topic summaries improve answers | **Unknown** | Question-answering test, stage 5 |
| The paper's results table is reliable | Low | Baselines outside PopQA match [EraRAG's](https://arxiv.org/abs/2506.20963), which used a different LLM |

Prior work already covers incremental vector indexes well. [SPFresh](https://arxiv.org/abs/2410.14452) reassigns neighbours after splits: about 79 moved of 5,094 checked. [Ada-IVF](https://arxiv.org/abs/2411.00970) reports that SPFresh's method spends 4 times longer on updates in one workload. [DeDrift](https://arxiv.org/abs/2308.02752) handles changing content. A new claim of "a faster incremental index" would have to beat these. [Documented]

## 6. Options

| Option | For | Against | Verdict |
|---|---|---|---|
| A. MCHRAG as published, as a RAG engine | Closest to the paper | Loses to HNSW; settings unpublished | Reject |
| B. Plain RAG with exact or HNSW search | Simplest; best retrieval | Uses nothing from the paper; crowded field | Keep as the baseline |
| C. **Living topic map on top of B** | Uses what the paper does well; clear user value | Topic quality unproven | **Recommend** |
| D. SPFresh-like index for huge corpora | Deep systems learning | Needs scale this machine cannot test | Not now |

If stage 1 fails, fall back to B and publish the reproduction as the research result.

## 7. Recommended architecture [Proposal]

**Product:** point it at a changing set of documents. It answers questions with sources, shows a topic tree, and reports what changed since you last looked.

```
 documents -> Ingest -> Store (SQLite, source of truth)
                          |            |
                          v            v
                    Search index    Topic tree ---> Change report
                  (exact -> HNSW)      |
                          |            +--> Summaries (LLM, changed topics only)
                          v
                       Answers with sources

 Lab: runs any index through the same interface and compares it with exact search
```

### Components

| Component | Responsibility | Owns |
|---|---|---|
| Ingest | Split, hash and embed; skip unchanged chunks | Nothing |
| Store | All durable data, one writer | The SQLite file |
| Search index | Top-k chunks | Nothing durable; can be rebuilt |
| Topic tree | Assign, split and remove; report changes | Tree tables in the store |
| Summaries | Name and summarise changed topics | Summary rows with the version they describe |
| Lab | Recall audit, growth tests, ablations | Result files |

Search starts as an exact scan: 6.6 ms per query at 12k chunks and 48 ms at 57k (one thread, busy laptop). Switch to HNSW when the measured latency matters. Because the index is rebuildable, this is easy to reverse.

### Data model

```sql
document(id, uri UNIQUE, content_hash, added_at, deleted_at)
chunk(id, document_id, ordinal, text, text_hash, embedding BLOB, model_id)
node(id, parent_id, level, centroid BLOB, size, version)
member(chunk_id PRIMARY KEY, node_id)
summary(node_id, node_version, title, body, member_ids, created_at)
change_event(id, at, node_id, kind, detail)   -- added, removed, split
```

### Interfaces

```python
class Index(Protocol):              # exact, HNSW, IVF and the tree all implement this
    def add(self, ids, vectors): ...
    def remove(self, ids): ...
    def search(self, query, k) -> list[tuple[int, float]]: ...

class TopicTree:
    def assign(self, chunk_id, vector) -> list[Change]: ...
    def remove(self, chunk_id) -> list[Change]: ...
    def stale(self, threshold=0.2) -> list[NodeId]: ...
```

### Tree rules

One centroid per node, no radius gate, no LSH. Split a bucket above 64 members and a parent above 16 children. Compare a topic's current members with the members its summary was written from, so slow drift still triggers a refresh.

### Invariants

1. Every live chunk is in exactly one bucket, and all buckets are at the same depth.
2. No bucket is over its limit after a commit.
3. All vectors in one store come from one embedding model.
4. Searching every bucket gives exactly the exact-search result.
5. A summary always records the node version it describes.

The prototype already checks 1, 2 and 4.

### Main flow: one new document

1. Hash it. If unchanged, stop. This makes retries safe.
2. Embed the chunks, outside any transaction.
3. In one transaction: write chunks, update the tree, append change events.
4. Update the in-memory search index after the commit.
5. Later, refresh summaries for stale topics only.

### Failures that matter

| Failure | Effect | Handling |
|---|---|---|
| Crash during an insert | Partial tree | One transaction; it rolls back |
| Crash after commit, before the index update | Document is missing from search | Rebuild or catch up from the store at startup |
| Embedding model changes | Scores become meaningless | Refuse mixed models; require a re-embed |
| LLM call fails or times out | Old summary remains | Mark it stale in the interface; retry later |
| Document text contains instructions to the LLM | Misleading summary | Treat text as data; give the summariser no tools; show sources |
| Slow drift lowers quality | Unnoticed worse results | Lab audit against exact search on a schedule |
| Many deletes | Tiny buckets | Merge small buckets. **Not prototyped** |

### Left out on purpose

Knowledge graphs, agents, multi-user access, distributed storage, a separate vector database, 3 centroids, the radius gate and LSH. No measurement or requirement here supports them.

## 8. Roadmap

Highest risk first. Each stage has a pass condition.

| Stage | Build | Pass when |
|---|---|---|
| 1. Are buckets topics? | Show a person 30 random buckets, each with one planted outsider, next to 30 from k-means | The outsider is found in at least 70% of buckets, and no more than 10 points below k-means |
| 2. Core | Store, ingest, exact search, tree with insert, split and **remove** | Invariants hold through 10,000 random adds and removes; killing the process mid-write loses nothing committed |
| 3. Lab | Shared index interface, recall audit, growth charts | Tables 4.1, 4.3 and 4.4 are reproduced by one command |
| 4. Topic view and change report | Small local web page | You use it on your own documents for a week and still want it |
| 5. Summaries and answers | LLM titles and summaries, answers with sources | Refresh uses under 20% of full-rebuild tokens at +5% documents, and summaries help on broad questions compared with option B |

The thresholds are proposals. Stage 1 needs no product code. A first release needs stages 1, 2 and 4; HNSW, summaries and more file formats can follow.

**Research output:** "What survives in MCHRAG?", an independent reproduction with ablations, growth tests and the stability result.

## 9. Limitations

- We found no published code or settings. The prototype fills gaps with our own choices, marked `DEV` in `mch.py`. It is an interpretation of the paper, not the authors' system.
- The paper's embedding model (BGE-m3) and LLM (Qwen3-32B) were not used. No answer quality was measured.
- MuSiQue covers the first 5,120 of 11,656 passages and only questions whose evidence is inside them.
- "By topic" arrival is simulated with k-means groups, not real dates.
- Timings came from a busy laptop in a power-saving profile. Rely on comparison counts instead.
- Deletes, merges and concurrent use were not tested.

## 10. Reproduce

Python with `faiss-cpu` 1.16.1, `numpy` 2.5.5, `sentence-transformers` 6.3.0, `pyarrow` and `huggingface_hub`. Raw outputs are in `research/results/`.

```sh
cd research/experiments && mkdir -p ../data
python download_beir.py ../data/beir scifact && python download_beir.py ../data/beir fiqa
for f in musique musique_corpus; do curl -L -o ../data/$f.json https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/main/$f.json; done
python embed_musique.py ../data musique      # slow on CPU
python prep.py                               # builds fiqa12 and musique5
python mch.py                                # self-check
python e1.py scifact '' nogate_K1            # 4.1 and 4.2
python e3.py scifact '' topic nogate_K1      # 4.3
python stab.py scifact random                # 4.4
python flatroute.py fiqa random; python hn.py fiqa; python lsh.py '' scifact
```
