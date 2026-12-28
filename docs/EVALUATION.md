# Evaluation

Rules used throughout: compare against a real baseline, run every detector on shuffled dates too, keep negative
results, and never report a human judgement that has not happened.

## 1. The paper, implemented and compared like for like

[radar/tree.py](../radar/tree.py) implements MCHRAG's index: building (Algorithm 1), inserting (Algorithm 2) and
routing (section 3.3). I found no official code, so every choice the paper leaves open is marked `Not in the paper` there.

**In short:** the tree finds almost the same passages as exact search, so its answers are about as good and not better.
A tree grown by insertion is as good as a rebuilt one. To find 95% of what exact search finds, the tree compares 13 to 41% as
many vectors; at the widths that match the paper it was not faster.

The paper is about answering questions, so that is what this tests. Between the rows compared, one thing differs: how
the passages are found. Exact search means scoring every chunk; the paper's own goal is to approximate it (section 3.1).

| | Paper | Here |
|---|---|---|
| Question sets | PopQA, QuALITY, HotpotQA, MuSiQue, 2WikiMultiHopQA, 1,000 questions each | The first four, as released by [DIGIMON](https://github.com/JayLZhou/GraphRAG), which the paper follows; 1,000 questions each, drawn at random. The fifth is not in that release |
| Chunks | 400 tokens | 400 tokens |
| Embeddings | BGE-M3 | bge-small-en-v1.5, the app's own |
| Reader | Qwen3-32B | Qwen3-4B, 4-bit, on a laptop |
| Passages read per question | not given | 8 |
| Beam width | not given | the smallest power of two that scores at least the share of chunks in the paper's Figure 5a. Set by that share alone, before any answer was seen |

### Finding the passages

The best 8 chunks for each of 1,000 questions. "Grown" is a tree built on half of the chunks and then given the rest in
five rounds, as in the paper. Raw results: [bench/results/](../bench/results/).

| | QuALITY | HotpotQA | PopQA | MuSiQue |
|---|---|---|---|---|
| Chunks | 3,879 | 66,884 | 34,048 | 29,933 |
| Chunks scored per question (paper, read off Figure 5a) | 18.7% (16%) | 3.7% (3%) | 42.0% (32%) | 29.2% (21%) |
| Questions with exactly the 8 chunks of exact search, tree / grown | 90.8 / 93.2% | 87.2 / 87.1% | 100 / 100% | 100 / 100% |
| Answer appears in the chunks, exact / tree / grown | multiple choice | 77.2 / 76.5 / 76.4% | 74.5 / 74.5 / 74.5% | 38.4 / 38.4 / 38.4% |
| Supporting articles found, exact / tree / grown | not measured | 82.6 / 81.6 / 81.2% | not measured | not measured |
| Centroids compared on the way, as a share of the number of chunks | 40.7% | 18.9% | 84.7% | 94.0% |

HotpotQA's yes/no questions are left out of the "answer appears" row. The paper's candidate ratio counts chunks only.
With the centroids included, the tree compares more vectors than exact search does on PopQA and MuSiQue at these beams.

**Work at equal quality.** A beam counts leaves, and trees with other settings have leaves of very different sizes, so the
same beam is not the same work. Here each tree uses the smallest beam that finds 95% of exact search's top 8. The first number
is the chunks it scores per question, the second adds the centroids it compares on the way, both as a share of all chunks.
Exact search is 100%.

| Chunks / chunks and centroids | QuALITY | HotpotQA | PopQA | MuSiQue |
|---|---|---|---|---|
| Three centroids, radius gate (the paper) | 11.8 / 41.0% | 2.2 / 13.3% | 3.4 / 18.9% | 4.0 / 26.1% |
| Three centroids, no gate | 38.2 / 47.7% | 6.1 / 11.6% | 15.9 / 25.7% | 11.1 / 20.0% |
| One centroid, radius gate | 26.9 / 38.3% | 7.5 / 11.6% | 15.9 / 22.4% | 18.1 / 24.9% |
| One centroid, no gate | 41.7 / 44.7% | 8.0 / 10.4% | 20.0 / 23.2% | 15.0 / 18.0% |

Counting chunks only, the paper's design looks about 3 to 5 times cheaper than the same tree without the gate. Counting every
comparison, it is the best of the four only on PopQA. 68 to 80% of its leaves hold a single chunk, so much of the work moves
from the chunks to the centroids above them.

At the beams of the first table, exact search took 1 to 23 ms per question and the tree 4 to 100 ms; on no set was the tree
clearly faster. The narrower beams were not timed.

### Answers

One reader, Qwen3-4B, answers every question. An answer is right if it contains an accepted answer; for QuALITY, if it
names the right option.

**Tree against exact search.** Where both find the same 8 chunks, the prompt is the same and so is the answer. The model was
asked about the rest. p is an exact two-sided sign test on the questions only one of the two got right.

|  | QuALITY | HotpotQA | PopQA | MuSiQue |
|---|---|---|---|---|
| Questions compared | 1,000 | 1,000 | 1,000 | 1,000 |
| The tree's chunks differ from exact search's | 92 | 128 | 0 | 0 |
| Right only with the tree / only with exact search | 7 / 5 (p = 0.77) | 2 / 7 (p = 0.18) | 0 / 0 | 0 / 0 |
| Grown tree: chunks differ | 68 | 129 | 0 | 0 |
| Right only with the grown tree / only with exact search | 3 / 2 (p = 1.00) | 4 / 7 (p = 0.55) | 0 / 0 | 0 / 0 |
| Accuracy against exact search, tree / grown tree, in points | +0.2 / +0.1 | -0.5 / -0.3 | 0.0 / 0.0 | 0.0 / 0.0 |
| In the paper: MCHRAG against Vanilla RAG, its flat dense retrieval, in points | +21.6 | +10.3 | +10.4 | +11.5 |

None of these differences is beyond chance.

![Accuracy gained over flat vector search, in the paper and here](figures/answers.svg)

**What the passages are worth.** Accuracy on the first questions of each set, asked in every arm:

|  | Questions | No passages | Exact search | Tree | Grown tree |
|---|---|---|---|---|---|
| QuALITY | 217 | 36.4% | 55.8% | 56.7% | 56.2% |
| HotpotQA | 300 | 19.0% | 49.7% | 48.7% | 49.0% |
| PopQA | 300 | 21.7% | 59.0% | 59.0% | 59.0% |

An index that returns what exact search returns cannot be 10 to 22 points better by itself. Something else must differ between
MCHRAG and Vanilla RAG in the paper's Table 1, and the paper does not say what.
[research/LANDSCAPE.md](../research/LANDSCAPE.md), section 1, lists what I could not reconcile.

### Which of the paper's claims hold here

| Claim | Here |
|---|---|
| Indexing and updating need no language model | **Holds**, by construction |
| Quality after insertion stays close to a rebuild (4.3) | **Holds.** From 50% to 100% of the chunks, passages found by the grown and the rebuilt tree differ by at most 0.4 points on all four sets |
| Insertion is cheaper than rebuilding (Figure 5b) | **Depends on the beam.** The paper inserts with the same routing as for questions. With the wide beams needed here, five rounds of insertion took 13 s against 13 s for rebuilding after each round on QuALITY, 997 against 939 s on HotpotQA, 1,114 against 261 s on PopQA and 656 against 187 s on MuSiQue. The app inserts with a beam of 16 instead: 5 ms a paper, so 10% more papers cost about 15% of a rebuild, and its tree grown from half still finds 97.2% of exact search's top 8, against 97.8% when built at once (`gates/tree.py`) |
| Without the radius gate, accuracy falls and search costs more (4.4) | **Mixed.** Without it the passages are as good. At equal quality the gate saves comparisons on QuALITY and PopQA and costs more on HotpotQA and MuSiQue |
| Three centroids per node beat one at the same cost (4.4) | **Only on PopQA.** With the gate and at equal quality, three centroids need fewer comparisons there (19% against 22%), about as many on MuSiQue (26% against 25%), and more on QuALITY (41% against 38%) and HotpotQA (13% against 12%). At the same beam both find the same passages within 0.6 points |
| The adaptive beam improves accuracy (4.4) | **No effect.** Every figure is the same with and without it. It acts when the best and the last kept node score almost the same, which does not happen at these widths: on QuALITY the doubling alone changed the chunks reached for 57% of questions at beam 1, 0.2% at beam 16 and none at 32 and 64 |
| Hashing into coarse buckets first narrows the search (3.2, optional) | **Loses passages.** With one hyperplane the answer appears in the chunks for 60% of HotpotQA questions instead of 77%, 63% instead of 75% on PopQA and 32% instead of 38% on MuSiQue. More hyperplanes lose more |
| Better answers than flat dense retrieval (4.1) | **No.** See the table above |

**Limits.** A smaller reader and embedding model than the paper's. The tolerance, bucket sizes and thresholds are mine,
because the paper gives none; another tolerance moves work between chunks and centroids. Times were measured in Python on a
busy laptop and vary by a factor of two between runs.

### As a plain vector index

An earlier test, with a prototype of the tree: share of the corpus compared per query, centroids included, for 95% agreement
with the exact top 10. Lower is better ([research/REPORT.md](../research/REPORT.md), 4.1). The paper does not claim to beat HNSW.

![Index cost](figures/index-cost.svg)

## 2. Topic map

Two-year stream, 19,561 papers ([research/ARCHITECTURE.md](../research/ARCHITECTURE.md), 3.1).

![Clustering methods](figures/clustering.svg)

The built code reached a neighbour score of 0.5264 against 0.5377 for batch k-means (97.9%, gate requires 95%).
A blind "find the outsider" check by one person scored 30 of 30 for this map and 30 of 30 for k-means: topics are
coherent, but the check hit its ceiling and does not show this map is better.

## 3. Search

nDCG@10, 300 queries per set (research/ARCHITECTURE.md, 3.6).

| Model | SciFact | NFCorpus | SciDocs (related) |
|---|---|---|---|
| Keywords only | 0.684 | 0.323 | 0.257 |
| bge-small alone / hybrid | 0.698 / 0.722 | 0.349 / 0.364 | 0.342 / 0.329 |
| Cohere v3, paid, alone / hybrid | 0.718 / 0.737 | 0.387 / 0.379 | 0.331 / 0.318 |

Paid search is slightly better on the question sets. The gap did not justify a paid dependency. The product
reproduces the hybrid scores at 0.729 and 0.363.

## 4. Trends

![Trend false alarms](figures/trends.svg)

The shipped detectors, over 23 checks: growing topics 0.22 per check on real dates against 0.03 on shuffled;
emerging phrases 1.78 against 0.00.

## 5. Feed

![Feed AUC](figures/feed.svg)

There are no users, so authors stand in as readers: rank new papers from their earlier papers and see where their
later ones land. The shipped ranking blends similarity to saved papers with a ridge classifier.

| 1,117 readers | AUC | Targets in top 1% |
|---|---|---|
| Blend (shipped) | 0.768 | 19.0% |
| Similarity only | 0.758 | 15.9% |
| Newest first | 0.474 | 0.7% |

On a second, denser set (1,500 readers, `research/iteration-4/feed_confirm.py`) the blend raised top-1% hits from
17.4% to 23.4% and AUC from 0.768 to 0.788. A third set, from other fields, had only 15 readers and showed nothing
either way. **Authors are not readers.** `gates/stage6.py <database copy>` repeats the comparison on real saves once
they exist.

## Forward test: do flags keep meaning something?

At five weekly checkpoints the product code saw only the past; what it flagged was followed for 4 more weeks
(`research/iteration-4/trend_forward.py`, 41,037 papers). "Still up" means at least 1.25 times the earlier share.

| Flagged by | n | Still up | Fell below 0.7x |
|---|---|---|---|
| Topic test (shipped) | 25 | 76% | 0% |
| "Grew 25%" rule | 108 | 43% | 1% |
| Topics not flagged | 725 | 15% | 10% |
| Phrase test (shipped) | 20 | 90% | 0% |
| Unflagged phrases, equally frequent | 100 | 16% | 14% |

Small sample, overlapping windows, one 20-week period. It does not show that a flag predicts growth beyond a month.

## 6. Reliability

| Test | Result |
|---|---|
| 10,000 random place, remove, rename, reload operations | All invariants kept; history replay equals the live map |
| 100 `kill -9` during sync, 83 trials | All 83 identical to an uninterrupted run |
| Repeated sync with no news | No table changes |

## Reproducing

| Command | Needs |
|---|---|
| `pytest -q` | nothing else |
| `python gates/stage2.py`, `python gates/stage4.py` | nothing else |
| `python gates/stage1.py`, `stage3.py`, `stage5.py`, `stage6.py` | datasets under `research/data/`, which are not in the repository |
| `python gates/tree.py [radar.db]` | your own synced database and the embedding model |
| `python -m bench.data hotpotqa popqa musique quality`, then `python -m bench.retrieval hotpotqa` and so on | the embedding model; downloads the question sets once (69 MB). Several hours on a laptop |
| `radar llm --model qwen3-4b` in one terminal, `python -m bench.answers hotpotqa` in another | the two commands above, and a 2.5 GB model. From seconds to two minutes an answer on a laptop; a stopped run continues where it was |
| `python docs/figures/make.py` | nothing else |

## Not yet established

- Whether people find the radar worth opening daily.
- Whether at least half of the emerging phrases are useful.
- Whether the feed beats newest-first for a real reader.
- Trends at full volume over more than 20 weeks.
