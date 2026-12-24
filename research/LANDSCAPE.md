# Related work

The paper behind this project, where its ideas come from, and tools that do a similar job, as of 25 December 2026. Entries
marked * were not read in full, only an abstract, a summary or some sections.

## 1. The paper

MCHRAG: Ren, Liao, Zhou, Peng, Lv. ICMR 2026, [doi](https://doi.org/10.1145/3805622.3810580),
[arXiv 2612.25238](https://arxiv.org/abs/2612.25238).

- Claim: a tree built from embeddings alone, with no LLM, matches or beats LLM-built RAG indexes at zero
  indexing tokens and lower time, and stays close to a full rebuild as the corpus doubles.
- Baselines: no retrieval, flat "Vanilla RAG", LightRAG, GraphRAG, HippoRAG, RAPTOR.
- It leaves out HNSW, IVF and ScaNN on purpose, calling them complementary accelerators, not RAG frameworks.

So the comparison with HNSW in [REPORT.md](REPORT.md) answers my own question, whether the tree should be the index of this
app. It does not refute the paper, which never claims to beat HNSW.

### What holds up

- Skipping LLM calls saves the indexing tokens: true by construction.
- Local updates are cheaper than rebuilding: consistent with my tests.

### What I could not reconcile

| Observation | Why it matters |
|---|---|
| Table 1 reports recall on PopQA of 50.50 against 25.85 for flat retrieval with the same embedding model | Routing only narrows the set that is then scored exactly. See the test below |
| The extracted text of the PDF gives no value for Top-K, beam width, tolerance or bucket size, and no code link | The results cannot be reproduced from the paper |
| EraRAG, an incremental LSH-based index with public code, is cited once and is not a baseline | It is the closest competitor |
| Some in-text citations point to unrelated works: MEMWALKER [21] resolves to a paper on galaxy clusters, LightRAG [20] to a code retrieval benchmark, Clusters-of-Interest [4] to a 3D mesh paper | Check the reference list before relying on it |

### Does routing find more evidence than exact search?

`iteration-4/recall_vs_flat.py`, gold recall@10, BGE-small vectors, my prototype of the tree.

| Data | Exact | Tree, beam 4 | Tree, beam 16 | Tree, beam 64 |
|---|---|---|---|---|
| SciFact | 0.823 | 0.577 | 0.760 | 0.820 |
| NFCorpus | 0.167 | 0.107 | 0.152 | 0.167 |
| SciDocs | 0.343 | 0.290 | 0.339 | 0.342 |

On average the tree approaches exact search from below. It beats exact on some single queries and loses on more
(at beam 4). The datasets, the encoder and the code differ from the paper's, and no answers were generated. So this does
not show that their numbers are wrong. It shows that the gain does not follow from routing alone, and the paper does not say
what else differs.

## 2. Where the ideas come from

| Root idea | Source | What MCHRAG and this project take |
|---|---|---|
| Hyperplane hashing | Indyk and Motwani 1998; Charikar 2002 | MCHRAG's first split. In my tests it separated true neighbours, so the app leaves it out |
| Tree of cluster summaries with a radius | BIRCH, 1996 | The radius gate and node splits. Both failed the same way in my tests: the radius gate left 3,902 of 5,811 buckets with one document, and BIRCH left half its topics with one paper |
| Partition and probe | k-means, IVF | Both the tree and the topic map |
| Split, merge and reassign in place | [SPFresh / LIRE](https://arxiv.org/abs/2410.14452), SOSP 2023 * | The closest relative of the weekly tidy. It triggers on size; the app triggers on gain against loss |
| Tree retrieval with summaries | RAPTOR, ICLR 2024 * | What MCHRAG removes the LLM from |
| Incremental RAG with hashing | [EraRAG](https://arxiv.org/abs/2506.20963), [code](https://github.com/EverM0re/EraRAG-Official) * | Its grouping is compared in section 6 |
| Burst detection | Kleinberg 2002 * | The phrase test is a simpler window version of the same idea |

All of these make the same trade: group vectors so that a search looks at fewer of them, then keep the groups good while data
arrives. For search, a graph index wins that trade at these sizes. For someone browsing, the groups are what they came for,
which is why this project kept them.

## 3. Similar tools

| Tool | How it ranks or groups | State | Against this project |
|---|---|---|---|
| [Scholar Inbox](https://arxiv.org/abs/2504.08385) * | Hosted. Trained on user ratings; scholar maps, search, conference planner, several sources | Free platform per its paper | Stronger recommender and far more features. Needs an account and their server |
| [zotero-arxiv-daily](https://github.com/TideDra/zotero-arxiv-daily) | Similarity to your Zotero library, email, LLM summaries, runs on GitHub Actions | 6,216 stars, pushed 2026-12-01, AGPL-3.0 | Much easier to adopt. No map, no trends |
| [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite) | SVM on TF-IDF per tag | 1,739 stars, last push 2023-06 | Its classifier beat my first ranking at the top of the list. See below |
| [trending-tracker](https://github.com/ronpay/trending-tracker) | A paid LLM sorts papers into 155 fixed topics; 7 and 30 day momentum | 1 star, active | Readable topic names. It cannot find a topic that is not on its list |
| Litmaps, ResearchRabbit, Connected Papers * | Citation graphs from seed papers | Hosted | Different job: exploring outward from known papers |

I have not looked at alphaXiv, Emergent Mind or the Semantic Scholar feeds.

What this project adds is topics found in the data with a recorded history, trend flags with a false-alarm rate measured on
shuffled dates, and everything running locally without an account. The feed, the search and the clustering method are not new.

## 4. A better feed

The classifier in arxiv-sanity-lite was worth a test. `iteration-4/feed_methods.py`, 1,117 authors as readers. Settings chosen on 558, reported on the other 559.

| Method | Test AUC | Targets in top 1% |
|---|---|---|
| Mean similarity (the app at that time) | 0.758 | 15.7% |
| Mean of the 3 nearest saved | 0.760 | 16.7% |
| Linear classifier, saved against past papers (lambda 0.003) | 0.742 | 20.5% |
| Blend of similarity and classifier (w=0.5) | 0.769 | 19.7% |

The classifier picked on the tuning half raises top-1% hits by 4.9 points (95% interval 2.4 to 7.4) and lowers AUC
by 0.016 (interval 0.3 to 3.1 points). The top of the list is what a reader sees. The blend looks better on both,
but it was not the one the tuning rule picked, so it needed confirming.

To confirm it (`feed_confirm.py`), the first choice of a second set, other fields, has only 15 readers: the blend
moved top-1% hits by -4.4 points (interval -20 to +7), which decides nothing. On the denser set (1,500 readers,
same categories, partly the same authors and period) the blend raised top-1% hits by 6.0 points (4.8 to 7.2) and
AUC by 0.021 (0.016 to 0.026). The app now uses the blend. This is not an independent test from another field.

## 5. Do trend flags last?

A 2026 [protocol for judging early detection](https://arxiv.org/abs/2610.34245) * reports, on
PubMed, that the naive growth ratio commits more than four times as many failures as chance, and that burst
detection does no better than chance at avoiding them. The design study here had one forward figure, "90% still elevated 4
weeks later". So I tested again with the app's code, which saw only the past at each checkpoint
(`iteration-4/trend_forward.py`):

| Flagged by | n | Still >= 1.25x, weeks +1 to +4 | Fell below 0.7x |
|---|---|---|---|
| Topic test (shipped) | 25 | 76% | 0% |
| "Grew 25%" rule | 108 | 43% | 1% |
| Topics not flagged | 725 | 15% | 10% |
| Phrase test (shipped) | 20 | 90% | 0% |
| Unflagged phrases, equally frequent | 100 | 16% | 14% |

Five overlapping checkpoints in one 20-week period: encouraging, not conclusive, and only one month ahead.

## 6. EraRAG's grouping

`iteration-4/erarag_partition.py`: hyperplane buckets held within size bounds (its Algorithm 1, lowest layer only,
no summaries), against the topic map on the same 19,561 papers, about 150 groups each, second half arriving
incrementally.

| Method | Neighbours, relative to k-means | Papers keeping their group |
|---|---|---|
| Topic map | 101% | 81% |
| Hyperplane buckets, 6 to 24 planes | 9 to 13% | 84 to 100% |

Very stable and barely semantic, as expected: two near neighbours share an 8-plane code about 22% of the time.
EraRAG retrieves over all nodes at once, so this does not measure the quality of its answers.
