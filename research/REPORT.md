# The paper's tree as a vector index

The first experiments, run on 24 December 2026: is the tree of [MCHRAG](https://arxiv.org/abs/2612.25238) a good index to
build on? They use a prototype, `experiments/mch.py`. The full implementation and the comparison on the paper's own question sets
came later and are in [docs/EVALUATION.md](../docs/EVALUATION.md), section 1.

## 1. Summary

As a search index I would not use it. HNSW reached the same accuracy with 2.5 to 6 times fewer vector comparisons than the best
tree here, and it accepts inserts without a rebuild too. The paper itself does not claim to beat HNSW.

- Two of the paper's main ideas did not pay off. Three centroids cost more than they gained, and the radius gate filled the
  index with one-document buckets.
- Growing works. A grown tree lost little or no accuracy against a rebuilt one, while a fixed-centroid index (IVF) got worse.
- Adding 1% more documents materially changed 2 to 4% of the buckets.

> **Correction.** The last point does not carry over to real use. At real weekly volume with weekly tidying, about 44% of the
> topics in a size-limited map changed by more than 20% each week. The app uses a fixed number of topics instead
> ([ARCHITECTURE.md](ARCHITECTURE.md), 3.1).

## 2. How the tree works

The tree is built from embeddings alone, without LLM calls. Each node keeps up to 3 centroids and a radius. A query walks down
the tree, keeps the best few branches and scores every chunk in the buckets it reaches. An insert takes the same walk, joins a
bucket if it falls within the radius, and otherwise starts a new one. Full buckets split.

That makes it a vector index, so it is compared here with HNSW and IVF.

## 3. Setup

| Name | Chunks | Questions | Embedding |
|---|---|---|---|
| SciFact | 5,183 | 300 | Cohere v3, 1024 dimensions |
| MuSiQue subset | 5,120 | 418 | BGE-small, 384 dimensions |
| FiQA subset | 12,000 | 648 | Cohere v3 |
| FiQA full | 57,638 | 648 | Cohere v3 |

The cost is the share of the corpus compared per query, counting routing. It does not depend on CPU speed. "Agreement" is the overlap with the exact top 10.

## 4. Results

### 4.1 Share of corpus compared to reach 95% agreement (lower is better)

| Index | SciFact | MuSiQue | FiQA 12k | FiQA 57k |
|---|---|---|---|---|
| HNSW | 6.5% | 9.8% | 3.5% | about 1.1% |
| IVF, rebuilt | 21.5% | 22.8% | 10.9% | 5.8% |
| Tree, 1 centroid, no gate | 24.5% | 25.6% | 13.0% | 6.2% |
| Tree, 3 centroids, no gate | 28.9% | 30.7% | 16.2% | not run |
| Tree, 3 centroids, gate (paper) | 33.2% | 34.2% | 21.1% | not run |

Three insertion orders on FiQA 12k gave 13.0 to 13.4% for the tree and 10.9 to 11.3% for IVF, so that ordering holds. The 57k tree figure comes from an index that was half built and half inserted. The 57k HNSW figure is read between two measured points: 92.5% agreement at 0.8% and 96.4% at 1.2%.

### 4.2 Each idea on its own

- 3 centroids. At equal beam width they do raise agreement (91.3% against 88.1%, FiQA 12k, beam 16), but the extra comparisons cost more than that is worth. A wider beam with 1 centroid is cheaper.
- Radius gate. On FiQA 12k, 3,902 of 5,811 buckets held one document. The paper gives no value for its tolerance, so four more were tried on SciFact. None beat the ungated 3-centroid tree by more than 1 point. The best one (tolerance 1.0) effectively switches the gate off.
- Algorithm 1 exactly as written, with no minimum size, produced 5,183 buckets for 5,183 documents on SciFact.
- LSH coarse split. One random hyperplane puts about 30% of a query's true top 10 on the other side; four put away 72 to 78%. This matters if the groups are hard boundaries. The prototype leaves this step out, so the tree results above do not include that loss.
- Hierarchy. Scoring every bucket centroid directly matched walking the tree at 5k and 12k. The tree helped only at 57k (6.2% against 7.5%).

### 4.3 Growing from 50% to 100% of the corpus

Share compared for 95% agreement. "By topic" means whole topics arrive that the first half never saw.

| Case | Tree grown | Tree rebuilt | IVF grown | IVF rebuilt |
|---|---|---|---|---|
| SciFact, random | 24.1% | 24.5% | 26.1% | 21.3% |
| SciFact, by topic | 25.4% | 25.3% | 28.7% | 22.0% |
| FiQA 12k, by topic | 14.4% | 13.2% | 17.7% | 11.8% |

The tree splits full buckets and IVF does not, which is the likely reason for the gap. SPFresh-style reassignment after a split made no measurable difference at 5k. HNSW was nearly unaffected by arrival order at 12k and 57k.

### 4.4 How many buckets an update changes

Start with 90% of the corpus, then add documents. "Changed" means a bucket's membership differs by more than 20%.

| Documents added | Buckets touched | Buckets changed |
|---|---|---|
| +1% | 9 to 34% | 2 to 4% |
| +5% | 25 to 84% | 6 to 13% |
| +11% | 44 to 95% | 17 to 25% |

Measured on all four corpora and in both arrival orders. Clustering again from scratch, with a shuffled order or with k-means,
preserved 0 to 1% of the old buckets at the same threshold (not run on FiQA 57k). Rebuilding the tree in the original arrival
order preserves them as well as inserting does, because the method is deterministic.

The buckets depend on arrival order, so they are one possible grouping and not the true topics.

## 5. Related indexes

Incremental vector indexes are well covered by earlier work. [SPFresh](https://arxiv.org/abs/2410.14452) reassigns neighbours
after a split: about 79 moved of 5,094 checked. [Ada-IVF](https://arxiv.org/abs/2411.00970) reports that SPFresh's method spends 4
times longer on updates in one workload. [DeDrift](https://arxiv.org/abs/2308.02752) handles changing content. A claim of a
faster incremental index would have to beat these.

[EraRAG](https://github.com/EverM0re/EraRAG-Official) (commit `6e53667`) uses a tree for something else: to decide which
summaries to rewrite (`Core/Graph/TreeGraphDynamic.py:318`, `:359`, `:422`). It then finds tree nodes by ordinary vector search
(`Core/Query/BasicQuery.py:14`).

## 6. Limits

- I found no published code or settings. The prototype fills the gaps with its own choices, marked `DEV` in `mch.py`, so this
  tests an interpretation of the paper and not the authors' system.
- The paper's embedding model (BGE-m3) and LLM (Qwen3-32B) were not used, and answer quality was not measured here.
- MuSiQue covers the first 5,120 of 11,656 passages and only questions whose evidence is inside them.
- "By topic" arrival is simulated with k-means groups, not real dates.
- Timings came from a busy laptop in a power-saving profile. Rely on comparison counts instead.
- Deletes, merges and concurrent use were not tested.

## 7. Reproduce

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
