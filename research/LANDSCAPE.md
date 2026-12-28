# The paper, its roots and the rivals

Research date: 2026-12-25. Labels: **[Read]** read in the full text or repository, **[Tested]** run here,
**[Inference]** my reasoning, **[Not checked]** seen only in a search result or not at all.

## 1. The paper, read again in full

MCHRAG: Ren, Liao, Zhou, Peng, Lv. ICMR 2026, [doi](https://doi.org/10.1145/3805622.3810580),
[arXiv 2612.25238](https://arxiv.org/abs/2612.25238). **[Read]**

- **Claim:** a tree built from embeddings alone, with no LLM, matches or beats LLM-built RAG indexes at zero
  indexing tokens and lower time, and stays close to a full rebuild as the corpus doubles.
- **Baselines:** no retrieval, flat "Vanilla RAG", LightRAG, GraphRAG, HippoRAG, RAPTOR.
- **It excludes HNSW, IVF and ScaNN on purpose**, calling them complementary accelerators, not RAG frameworks.

### What that means for our earlier result

Our "lost to HNSW" result measures the tree as a vector index. **The paper does not claim to beat HNSW.** The
result still answers our question (should the tree be our index?), but it does not refute the paper. Any summary
of this project should say so.

### What holds up

- Skipping LLM calls saves the indexing tokens: true by construction.
- A tree grown by insertion is as good as a rebuilt one: true on four of the paper's five question sets
  ([docs/EVALUATION.md](../docs/EVALUATION.md), section 1). **[Tested]**
- Local updates are cheaper than rebuilding: only when insertion uses a narrow beam (same section). **[Tested]**

### What we could not reconcile

| Observation | Why it matters |
|---|---|
| **Table 1's baselines are another paper's numbers.** For Vanilla RAG, GraphRAG, HippoRAG and RAPTOR, all 28 values outside PopQA equal [EraRAG's Table 2](https://arxiv.org/abs/2506.20963) to two decimals. EraRAG used Llama-3.1-8B as the reader; MCHRAG's caption says Qwen3-32B | If so, the table compares a 32B reader with an 8B one, and the gain cannot be credited to the index |
| EraRAG's last column is MultihopQA. The same baseline numbers appear in MCHRAG under 2WikiMultiHopQA | The column may mix two datasets |
| On PopQA, MCHRAG's recall is 91% of its accuracy (50.50 of 55.42). For every other method in the table it is 43 to 57% | The method may have been scored in another way than its baselines |
| Figure 6's full model reads 61.5, the QuALITY accuracy. There every one-centroid variant scores about 31 to 37, below the 40.24 the paper reports with no retrieval at all | Retrieval with one centroid should not be worse than none **[Inference: that the figure shows QuALITY]** |
| Figure 2 shows duplicate rejection, replacement of stale chunks and an entropy monitor. The text and both algorithms never define them | They cannot be implemented from the paper |
| No value for Top-K, beam width, tolerance or bucket size, and no code link. Figure 5a does show the share of the corpus scored, and Table 2 the tokens per question | Exact reproduction is not possible, but beam and Top-K can be matched to the published costs |
| Figure 5b is titled "Incremental vs Rebuild Cost" and its caption says updates stay cheaper than a full rebuild, but only the incremental lines are drawn. On HotpotQA every 10% round takes 14 to 21 minutes, about as long as building the first half (18) | The claim cannot be checked from the figure |
| The candidate ratio is the "fraction of the corpus visited". The text does not say whether the centroids compared on the way are counted | In our tests they are 67 to 84% of all comparisons |
| EraRAG, an incremental LSH-based index with public code, is cited once and is not a baseline | It is the closest competitor |
| Some in-text citations point to unrelated works: MEMWALKER [21] resolves to a paper on galaxy clusters, LightRAG [20] to a code retrieval benchmark, Clusters-of-Interest [4] to a 3D mesh paper | Check the reference list before relying on it |

### Test: does routing find more evidence than exact search? **[Tested]**

`iteration-4/recall_vs_flat.py`, gold recall@10, BGE-small vectors, an early prototype of the tree.

> **Correction.** This measures how much labelled evidence is *retrieved*. The paper's "Recall" is almost certainly
> something else: the share of the correct answer's words that appear in the *generated answer*. Its own row without any
> retrieval has a recall of 20.20 on PopQA, and [DIGIMON](https://github.com/JayLZhou/GraphRAG), whose setup it follows, computes
> recall that way (`Core/Utils/Evaluation.py`). So this table says nothing about Table 1. The like-for-like test is in
> [docs/EVALUATION.md](../docs/EVALUATION.md), section 1.

| Data | Exact | Tree, beam 4 | Tree, beam 16 | Tree, beam 64 |
|---|---|---|---|---|
| SciFact | 0.823 | 0.577 | 0.760 | 0.820 |
| NFCorpus | 0.167 | 0.107 | 0.152 | 0.167 |
| SciDocs | 0.343 | 0.290 | 0.339 | 0.342 |

On average the tree approaches exact search from below. It beats exact on some single queries and loses on more
(at beam 4). **Limits:** different datasets, encoder and code from the paper, and no answer generation. This does
not show their numbers are wrong. It shows the gain does not follow from routing alone, and the paper does not
say what else differs.

## 2. Where the ideas come from

| Root idea | Source | What MCHRAG and this project take |
|---|---|---|
| Hyperplane hashing | Indyk and Motwani 1998; Charikar 2002 | MCHRAG's first split. We measured that it separates true neighbours, and dropped it |
| Tree of cluster summaries with a radius | BIRCH, 1996 | The radius gate and node splits. **[Inference]** Our two tests failed the same way: the radius gate left 3,902 of 5,811 buckets with one document, and BIRCH left half its topics with one paper |
| Partition and probe | k-means, IVF | Both the tree and the topic map |
| Split, merge and reassign in place | [SPFresh / LIRE](https://arxiv.org/abs/2410.14452), SOSP 2023 **[Not checked beyond a summary]** | The closest relative of our weekly tidy. It triggers on size; we trigger on gain against loss |
| Tree retrieval with summaries | RAPTOR, ICLR 2024 **[Not checked]** | What MCHRAG removes the LLM from |
| Incremental RAG with hashing | [EraRAG](https://arxiv.org/abs/2506.20963), [code](https://github.com/EverM0re/EraRAG-Official) **[Read: abstract]** | Not used; the obvious next comparison |
| Burst detection | Kleinberg 2002 **[Not checked]** | Our phrase test is a simpler window version of the same idea |

**[Inference] The root of this line of work** is one trade: group vectors so that you look at fewer of them, then
keep the groups good while data arrives. For search, a graph index wins that trade at our sizes. For a person
browsing, the groups themselves are the product. That is why this project kept the groups.

## 3. Rivals

| Tool | How it ranks or groups | State | Against this project |
|---|---|---|---|
| [Scholar Inbox](https://arxiv.org/abs/2504.08385) **[Read: paper, parts]** | Hosted. Trained on user ratings; scholar maps, search, conference planner, several sources | Free platform per its paper | Stronger recommender and far more features. Needs an account and their server |
| [zotero-arxiv-daily](https://github.com/TideDra/zotero-arxiv-daily) **[Read]** | Similarity to your Zotero library, email, LLM summaries, runs on GitHub Actions | 6,216 stars, pushed 2026-12-01, AGPL-3.0 | Much easier to adopt. No map, no trends |
| [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite) **[Read]** | SVM on TF-IDF per tag | 1,739 stars, last push 2023-06 | The classifier idea beats our ranking at the top of the list. See below |
| [trending-tracker](https://github.com/ronpay/trending-tracker) **[Read]** | A paid LLM sorts papers into 155 fixed topics; 7 and 30 day momentum | 1 star, active | Readable topic names. It cannot find a topic that is not on its list |
| Litmaps, ResearchRabbit, Connected Papers **[Not checked]** | Citation graphs from seed papers | Hosted | Different job: exploring outward from known papers |
| alphaXiv, Emergent Mind, Semantic Scholar feeds **[Not checked]** | | Hosted | Pages could not be read |

**[Inference] What is distinct here:** topics discovered from the data with a recorded history, trend flags with a
false-alarm rate measured on shuffled dates, and everything local with no account. **What is not distinct:** the
feed, the search and the clustering method.

## 4. A better feed, found by looking at rivals **[Tested]**

`iteration-4/feed_methods.py`, 1,117 authors as readers. Settings chosen on 558, reported on the other 559.

| Method | Test AUC | Targets in top 1% |
|---|---|---|
| Mean similarity (shipped) | 0.758 | 15.7% |
| Mean of the 3 nearest saved | 0.760 | 16.7% |
| Linear classifier, saved against past papers (lambda 0.003) | 0.742 | 20.5% |
| Blend of similarity and classifier (w=0.5) | 0.769 | 19.7% |

The classifier picked on the tuning half raises top-1% hits by 4.9 points (95% interval 2.4 to 7.4) and lowers AUC
by 0.016 (interval 0.3 to 3.1 points). The top of the list is what a reader sees. The blend looks better on both,
but it was not the one the tuning rule picked, so it needed confirming.

**Confirmation** (`feed_confirm.py`). The first choice of second set, other fields, has only 15 readers: the blend
moved top-1% hits by -4.4 points (interval -20 to +7), which decides nothing. On the denser set (1,500 readers,
same categories, partly the same authors and period) the blend raised top-1% hits by 6.0 points (4.8 to 7.2) and
AUC by 0.021 (0.016 to 0.026). **The blend is now shipped.** It is not an independent test from another field.

## 5. Trends: a warning from outside

A 2026 [protocol for judging early detection](https://arxiv.org/abs/2610.34245) **[Read: parts]** reports, on
PubMed, that the naive growth ratio commits more than four times as many failures as chance, and that burst
detection does no better than chance at avoiding them. The design study here had one forward figure ("90% still
elevated 4 weeks later"). **[Tested]** again with the product code, seeing only the past at each checkpoint
(`iteration-4/trend_forward.py`):

| Flagged by | n | Still >= 1.25x, weeks +1 to +4 | Fell below 0.7x |
|---|---|---|---|
| Topic test (shipped) | 25 | 76% | 0% |
| "Grew 25%" rule | 108 | 43% | 1% |
| Topics not flagged | 725 | 15% | 10% |
| Phrase test (shipped) | 20 | 90% | 0% |
| Unflagged phrases, equally frequent | 100 | 16% | 14% |

Five overlapping checkpoints in one 20-week period: encouraging, not conclusive, and only one month ahead.

## 6. The closest rival method: EraRAG's grouping **[Tested]**

`iteration-4/erarag_partition.py`: hyperplane buckets held within size bounds (its Algorithm 1, lowest layer only,
no summaries), against the topic map on the same 19,561 papers, about 150 groups each, second half arriving
incrementally.

| Method | Neighbours, relative to k-means | Papers keeping their group |
|---|---|---|
| Topic map | 101% | 81% |
| Hyperplane buckets, 6 to 24 planes | 9 to 13% | 84 to 100% |

Very stable and barely semantic, as expected: two near neighbours share an 8-plane code about 22% of the time.
EraRAG retrieves over all nodes at once, so this does **not** measure its answer quality.

## 7. Status of the follow-ups

Done: HNSW wording corrected, forward test, feed confirmed and shipped, EraRAG grouping compared, and the paper itself
implemented and compared with exact search on its own question sets ([docs/EVALUATION.md](../docs/EVALUATION.md), section 1).
Not done: [questions for the authors](AUTHOR_QUESTIONS.md) are drafted and unsent; no real reader has used the
feed or judged the phrases.
