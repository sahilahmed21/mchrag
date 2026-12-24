# Evaluation

Rules used throughout: compare against a real baseline, run every detector on shuffled dates too, keep negative
results, and never report a human judgement that has not happened.

## 1. Is the paper's index worth using? No

Share of the corpus compared per query for 95% agreement with exact top 10. Lower is better
([research/REPORT.md](../research/REPORT.md), 4.1). No official code for the paper was found, so this tests an
interpretation of it.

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
| `python docs/figures/make.py` | nothing else |

## Not yet established

- Whether people find the radar worth opening daily.
- Whether at least half of the emerging phrases are useful.
- Whether the feed beats newest-first for a real reader.
- Trends at full volume over more than 20 weeks.
