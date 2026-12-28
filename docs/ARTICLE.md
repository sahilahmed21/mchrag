# What survives in MCHRAG?

MCHRAG ([arXiv 2612.25238](https://arxiv.org/abs/2612.25238)) builds a tree from text embeddings, with no LLM calls, and keeps it current as documents arrive. I wanted to know whether that index was worth building a product on. Mostly it was not. What came out is a small local research radar for arXiv.

This article is about that first question. Later I implemented the paper itself, as the app's Ask view, and tested its question answering on the paper's own data. Its tree finds almost the same passages as comparing every one, so it answers about as well, not better: [EVALUATION](EVALUATION.md), section 1.

**The topic map described here is inspired by MCHRAG. It is not an implementation of it;** `radar/tree.py` is.

I found no published code or settings for the paper, so my prototype fills the gaps with its own choices (marked `DEV` in `mch.py`). Read every result below as a test of my interpretation, not of the authors' system ([REPORT](../research/REPORT.md), section 9).

## The idea, briefly

Each node of the tree holds up to 3 centroids and a radius. A query walks down the tree, keeps the best few branches and scores every chunk in the buckets it reaches. A new document takes the same walk. It joins a bucket if it falls within the radius and otherwise starts a new one. Full buckets split.

That makes it a vector index, so for my purpose its competitors are other vector indexes. **The paper itself makes no such claim.** It leaves HNSW and IVF out on purpose and compares against RAG systems such as RAPTOR and GraphRAG. What follows answers my question, not theirs, and does not refute the paper.

## As a search index, I would not use it

The fair measure is the share of the corpus compared per query to agree with exact search on 95% of the top 10. Lower is better, and it does not depend on CPU speed ([REPORT](../research/REPORT.md), 4.1).

| Index | SciFact | MuSiQue subset | FiQA 12k | FiQA 57k |
|---|---|---|---|---|
| HNSW | 6.5% | 9.8% | 3.5% | about 1.1% |
| IVF, rebuilt | 21.5% | 22.8% | 10.9% | 5.8% |
| Tree, 1 centroid, no gate | 24.5% | 25.6% | 13.0% | 6.2% |
| Tree, 3 centroids, no gate | 28.9% | 30.7% | 16.2% | not run |
| Tree, 3 centroids, gate (paper) | 33.2% | 34.2% | 21.1% | not run |

Three negative results sit in that table and around it.

**Three centroids cost more than they gained.** At equal beam width they did raise agreement (91.3% against 88.1% on FiQA 12k, beam 16). The extra comparisons were worth less than simply widening the beam with 1 centroid.

**The radius gate filled the index with tiny buckets.** On FiQA 12k, 3,902 of 5,811 buckets held one document. The paper gives no tolerance value, so four more were tried on SciFact. None beat the ungated 3-centroid tree by more than 1 point. Algorithm 1 exactly as written, with no minimum size, produced 5,183 buckets for 5,183 documents.

**The hash-based first split (LSH) risks losing neighbours.** One random hyperplane put about 30% of a query's true top 10 on the other side, and four put away 72 to 78%. That matters if the groups are hard boundaries. The tree numbers above leave this step out, so they do not even include that loss.

These numbers come from my first prototype. The full implementation, on four of the paper's own question sets, gives a more mixed picture: the gate saves comparisons on two sets and costs more on the other two, and three centroids pay off on one ([EVALUATION](EVALUATION.md), section 1).

Walking the hierarchy did not help at small sizes either. Scoring every bucket centroid directly matched it at 5k and 12k chunks, and the tree helped only at 57k (6.2% against 7.5%).

The part that did work was growth. Growing the tree from half to all of a corpus cost little or no accuracy compared with rebuilding it, while a fixed-centroid IVF index degraded (REPORT, 4.3). HNSW accepts inserts too, and was nearly unaffected by arrival order, so this is not a reason to use the tree for search.

## A claim I had to take back: stability

The first research round looked encouraging. Adding 1% more documents materially changed only 2 to 4% of buckets. That suggested a stable topic map that would rarely need updating.

It did not hold. At real weekly volume with weekly tidying, about 44% of topics in the size-limited map changed by more than 20% each week. The note at the top of [REPORT.md](../research/REPORT.md) records this.

The size limit itself then failed. With a 64-paper maximum, 40 to 65% of its splits looked no better than cutting one blob in half, and the number of topics grew without end ([ARCHITECTURE](../research/ARCHITECTURE.md), sections 2 and 3.1).

A second claim was withdrawn as well. An earlier round suggested free local search beat paid search. Under equal conditions, paid hybrid search led by 0.015 nDCG@10 on both question sets, with the SciFact gap within noise (ARCHITECTURE, 3.6). The gap is too small to justify a paid dependency, but it is not a win for free.

## What replaced the tree

The radar uses a fixed topic budget, 150 by default. A new paper joins the nearest topic. Each week papers are moved to their nearest topic once, topics are split or merged when that pays off, and very small topics are dissolved. The clustering is online k-means with established split and merge ideas. **The contribution here is the evaluation, not a new algorithm.**

On a two-year stream of 19,561 papers (ARCHITECTURE, 3.1), "neighbours" is how many of a paper's 10 nearest papers share its topic, relative to batch k-means with the same number of topics. "Kept" is how many papers have the same topic at the end as at the halfway point.

| Method | Topics | Neighbours | Kept |
|---|---|---|---|
| Topic budget (chosen) | 150 | 101% | 79% |
| Online k-means | 150 | 97% | 93% |
| Size limit 64 (old design) | 457 | 92% | 50% |
| Batch k-means | 150 | 100% | 52% |

Plain online k-means is more stable than the chosen method. It loses because it cannot adapt when a new field arrives. In a test with 4,046 papers from a new field, assigning alone gave that field 11 topics and left a largest topic of 1,910 papers. Adding split and merge gave it 21 topics, with the largest at 543. On a normal stream, split and merge does not improve quality at all (ARCHITECTURE, 3.2).

The built code was checked again: on the same 19,561 papers and 150 topics it reached 97.9% of my batch k-means baseline on neighbours ([DECISIONS](dev/DECISIONS.md), stage 1). That is below the research prototype's 101%, measured against a different baseline.

The map is also partly arbitrary. Maps built in different arrival orders agree with each other about as much as k-means runs with different seeds (AMI 0.616 against 0.610). Treat topics as a useful grouping, not as the truth.

I built a blind check with 30 buckets from this map and 30 from k-means, each with one outsider to find. I scored **30 of 30 on both**. Guessing gives about 5 of 30. This shows the topics are coherent. Both hit the ceiling, so it does **not** show that this map is better than k-means.

## What does not detect new ideas

A topic map sounds like it should reveal emerging fields. It did not.

- **New clusters:** 30 real phrases were hidden as planted concepts. The budget map, at 150 or 400 topics, gave 0 of 30 their own topic. The size-64 map managed 1.
- **Novelty by distance:** AUC 0.52 to 0.54, where 0.50 is guessing.
- **A plain phrase test:** found 30 of 30, within 1 to 5 weeks, and nothing on shuffled dates.

So the radar detects emerging phrases by counting words, not by looking at the map. Two warnings apply. The phrase test had an advantage, because the planted concepts were phrases; an earlier test using arbitrary k-means groups found nothing with either method. And the 30 of 30 was measured before two filters were added (the phrase must appear in titles, and its papers must share a subject). Those filters were tuned by eye. Without them the test mostly finds writing style, such as "percentage points" (ARCHITECTURE, 3.5 and 13).

Growth percentages had a similar problem. A "25% growth" rule raised 14.3 flags per check on data with shuffled dates, which has no trends, against 26.4 on real data. A binomial test with a false discovery correction raised 0.1 against 12.6 (ARCHITECTURE, 3.4).

The product's gate, on a thinner sample of 19,561 papers, is much quieter: 0.22 growing topics per check on real data against 0.03 shuffled, and 1.78 emerging phrases against 0.00 (DECISIONS, stage 5). Trends need volume.

## What the radar does today

It follows the arXiv categories you choose, embeds papers locally with a small model (bge-small), and stores everything in SQLite. No paid API. The one language model, for Ask, is optional and runs on the same computer. It offers:

- new papers, placed by topic;
- growing topics and emerging phrases;
- papers close to the ones you saved;
- a two-level topic map with history;
- hybrid keyword and vector search, and related papers;
- Ask: answers from your papers, found by the paper's tree.

Search reproduces the research within 0.007 nDCG@10: hybrid scores 0.729 on SciFact and 0.363 on NFCorpus (DECISIONS, stage 3). In the ingestion test, 100 kills of a sync, across 83 trials, all ended with the same map as a clean run (stage 2).

The saved-paper feed started as plain similarity to what you saved. With no real users yet, 1,117 authors stood in as readers: rank new papers from their earlier work and see where their later papers land. It reached AUC 0.758, with 15.9% of target papers in the top 1%, against 0.474 and 0.7% for newest-first (stage 6). Adding a topic boost did not help, so **the feed does not use the map at all**. Authors are not readers, so this is a proxy.

A look at rival tools changed it. arxiv-sanity-lite ranks with a small classifier, not similarity. Blending the two raised targets in the top 1% to 19.0% and AUC to 0.768, confirmed on a second, denser set of papers ([research/LANDSCAPE.md](../research/LANDSCAPE.md), section 4).

To try it, follow [USAGE.md](../USAGE.md).

## Scorecard

| MCHRAG idea | Outcome |
|---|---|
| Index built from embeddings, no LLM | Kept |
| Update without rebuilding | Kept |
| Splitting groups as data grows | Kept in a different form |
| 3 centroids, radius gate, tree search | Removed from the map after tests; Ask uses them |
| LSH split | Removed after tests; implemented for the benchmark, off in Ask because it loses papers |

## What is not established

- The two-year test used about a tenth of the real volume. The full-volume test covers 20 weeks.
- The tests show the trend and phrase signals are not noise from shuffled dates, not that they are interesting.
- Only small free embedding models were tried for the map, on one laptop.
- Trends, emergence and topic links were tested with the smaller potion model, not the bge-small model the product uses (ARCHITECTURE, 13).

## PENDING: human results that do not exist yet

> **None of the following has been done. Nothing above should be read as evidence for any of it.**
>
> - **Two weeks of real use.** Is the radar worth opening every day?
> - **Phrase usefulness.** Are at least half of the emerging phrases useful to a person? Not yet judged.
> - **The feed on real saves.** Does it beat newest-first on papers someone actually saves? Only the author proxy exists.

The scripts and raw results are in [research/](../research/), negative results included.
