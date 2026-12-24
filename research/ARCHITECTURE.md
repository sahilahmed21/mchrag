# Design evidence

The tests behind the design of Research Radar, run on 24 December 2026, before the app was written. How the app works is in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md). Scripts and raw results are in [iteration-3/](iteration-3/), those of the
round before in [iteration-2/](iteration-2/).

## 1. Decisions

| Question | Answer | Why |
|---|---|---|
| Can a paper sit in more than one topic? | Yes, but this is computed, not stored | Half of papers sit within 0.016 of a second topic. Up to 3 more within 0.02 raise neighbour coverage from 0.54 to 0.73; random topics add nothing |
| Split a topic when it gets too big? | No | 40 to 65% of the splits at a limit of 64 papers looked no better than cutting one blob in half |
| Split a topic when it is no longer coherent? | No | Better than the size limit, but a fixed topic budget beat it on quality and stability |
| Keep the history? | Yes, append-only | Replaying the log gave the current map exactly in every run, including crashed ones |
| Call a topic growing when its share rises by 25%? | Not without a test | That rule raised 14.3 flags per check on data with no trends, against 26.4 on real data |
| Find new ideas as new topics? | No | The map gave 0 of 30 planted concepts a topic of their own. A phrase test found 30 of 30 |
| Find new ideas by distance? | No | AUC 0.52 to 0.54, where 0.50 is guessing |
| Rank new papers for a reader? | Yes | 16% of target papers land in the top 1% of the feed; chance is 1% |
| Show links between growing topics? | Not yet | 5 links passed, against about 0.2 by chance, but they were hard to interpret |
| Does a topic keep its meaning? | Mostly, and drift is shown | After 18 months, 95% of surviving topics still best matched their own starting point |

## 2. Data

| Set | Papers | Use |
|---|---|---|
| Six categories, two years | 19,561 | One Wednesday per week, first 200 papers |
| Six categories, 20 full weeks | 41,037 | Every submission |
| Four categories, 4 months | 10,000 | The round before |
| Biology, economics, mathematics | 4,046 | Different domain |

The six categories (`cs.IR`, `cs.AI`, `cs.CL`, `cs.DB`, `cs.DC`, `cs.SE`) received 2,158 papers in the week of 7 December 2026. That is about 112,000 a year.

## 3. Results

### 3.1 Clustering methods

Two-year stream, bge-small vectors. "Neighbours" is the share of a paper's 10 nearest papers in the same topic, relative to batch k-means **with the same number of topics**. "Kept" is the share of papers whose topic is unchanged between the halfway point and the end.

| Method | Topics | Neighbours | Kept | Notes |
|---|---|---|---|---|
| Topic budget (chosen) | 150 | 101% | 79% | 10 structural events in the second half |
| Online k-means | 150 | 97% | 93% | Cannot adapt to a new field; see 3.2 |
| Coherence splitting | 196 | 97% | 55% | |
| Size limit 64 (old design) | 457 | 92% | 50% | Topic count grows forever |
| Batch k-means | 150 | 100% | 52% | Full recomputation |
| BIRCH | 314 | 117% | 80% | At least half its topics hold one paper; the largest holds 2,137 |

The budget map and online k-means also beat the size limit with a second embedding model (potion) and in the biology, economics and mathematics set.

BERTopic (10,000 papers, refitted at each checkpoint) left 34 to 40% of papers without a topic. With those placed in their nearest topic it beat k-means on neighbours (0.59 against 0.49 after chance correction, 141 topics). On arXiv categories, which the embeddings did not supply, the gap was small: 0.284 against 0.282, and 0.318 against 0.304. On an 8,000-paper potion sample it collapsed into 2 topics. It took about 3 minutes per run and needs heavier dependencies.

### 3.2 What each step adds

150 topics, bge-small.

| Step | Normal stream, neighbours | New field followed midway (4,046 papers) |
|---|---|---|
| Assign only | 0.486 | 11 topics for the new field; largest topic 1,910 |
| + weekly tidy and clean-up | 0.533 | 12 topics; largest 1,407 |
| + split and merge | 0.520 | 21 topics; largest 543 |

Splitting and merging does not improve a normal stream. It is kept for one reason: without it, following a new field creates giant catch-all topics.

### 3.3 Is the map arbitrary?

Partly, and no more than the alternatives. Maps built in different arrival orders agree with each other (AMI 0.616) as much as k-means runs with different seeds do (0.610). Topics are a useful grouping, not the truth.

### 3.4 Trends

20 full weeks, 150 topics, last 4 weeks against the previous 8.

| Rule | Flags, real data | Flags, shuffled dates | Still elevated 4 weeks later |
|---|---|---|---|
| Growth above 25% | 26.4 | 14.3 | 75% |
| Growth above 40% | 14.8 | 3.9 | 88% |
| **Binomial test, 10% false discovery rate** | 12.6 | 0.1 | 90% |

On the thin two-year sample (5 papers per topic per month) the growth rules flagged as many topics on shuffled dates as on real ones. Trends need volume. This is why the topic budget is 150: about 57 papers per topic per month.

### 3.5 Emerging phrases

| Method | Planted concepts found |
|---|---|
| **Phrase test** | 30 of 30, within 1 to 5 weeks |
| New topic, budget map (150 or 400 topics) | 0 of 30 |
| New topic, size-64 map | 1 of 30 |

On shuffled dates the phrase test found nothing.

On real data, the raw test mostly finds changes in writing style, such as "frozen", "matched" and "percentage points". Two filters fix most of this: the phrase must appear in titles, and its papers must be about similar things. On the two-year sample 465 raw phrases became 18, led by "decision models", "looped", "coding agents" and "recursive self-improvement". Some weak ones remain, such as "remember".

The filter values were tuned by eye on this data, and the 30 of 30 was measured before the filters were added. A strict filter also drops some real news, such as "gpt-6".

### 3.6 Search, equal conditions

nDCG@10, 300 queries per set. "Hybrid" adds the same keyword engine to each model.

| Model | SciFact (questions) | NFCorpus (questions) | SciDocs (related papers) |
|---|---|---|---|
| Keywords only | 0.684 | 0.323 | 0.257 |
| potion, alone / hybrid | 0.506 / 0.616 | 0.246 / 0.310 | 0.224 / 0.268 |
| MiniLM, alone / hybrid | not run | 0.320 / 0.356 | **0.364** / 0.339 |
| **bge-small**, alone / hybrid | 0.698 / **0.722** | 0.349 / **0.364** | 0.342 / 0.329 |
| Cohere v3 (paid), alone / hybrid | 0.718 / **0.737** | **0.387** / 0.379 | 0.331 / 0.318 |

- For questions, paid hybrid search leads by 0.015 on both sets, and the SciFact gap is within noise. An earlier round had suggested that free search beats paid search; under equal conditions it does not. The gap does not justify a paid dependency.
- Search uses the hybrid. Related papers use vectors alone, because keywords made that task worse.
- MiniLM is twice as fast as bge-small and better at related papers. bge-small stays the default because it is better at questions and the clustering tests used it. SciDocs was a 6,000-paper subset, and bge-small used its question prefix there, which may have cost it a little.

### 3.7 Personalised feed

1,117 authors stood in for readers: rank new papers from an author's earlier papers and see where their own later papers land. Average similarity to saved papers gave AUC 0.758. The arXiv category alone gave 0.640 and the same topic 0.570. Adding a topic boost did not help, so the feed does not use the map.

### 3.8 Ingestion

- Crashes: three runs with 29 `kill -9` crashes and 848 concurrent renames. All ended with the same map as an uninterrupted run, no lost names and a history that replays exactly.
- Two earlier versions of the protocol failed this test. The data stayed valid, but the maps differed. Marking a fetch as placed fixed it.
- Revisions: 16% of recent papers had a second version. In 47% of sampled revisions the title and abstract were unchanged. 8% of revised papers would change topic.
- Near-duplicates: 4 of 10,000 papers had an almost identical twin. No handling is needed.
- Unfollowing categories: removing 10,549 of 41,037 papers took 1 second, broke no rule, and left quality equal to a fresh k-means (0.384 against 0.381).

### 3.9 Speed

At 100,000 papers on one thread, the vector scan takes 40 to 49 ms and keyword search 263 ms with common words removed.
Embedding runs at 20 papers a second, so a day of six categories takes about 15 seconds.

## 4. How the comparisons were made

1. Clusterings are compared at the same number of topics, or corrected for chance.
2. At least one measure is something the embeddings did not supply: arXiv category or shared authors.
3. Every detector also runs on shuffled dates, and both numbers are reported.
4. Search models are compared alone and with the same keyword engine, with confidence intervals.
5. Streams run in date order, with stability reported next to quality.
6. Every extra step is tested by removing it.

## 5. What each part has to pass

The scripts are in `acceptance/`.

| Part | Passes when |
|---|---|
| Topic map and history | 10,000 random operations keep every rule, replaying the history gives the current map, and neighbours reach at least 95% of batch k-means |
| Sync | 100 random kills give the same map as a clean run, and a second sync changes nothing |
| Search and related papers | nDCG@10 is within 0.01 of the table in 3.6 |
| Growing topics and emerging phrases | At most 1 flag per check on shuffled dates |
| Feed | It beats newest-first |
| Topics, by hand | In `iteration-3/topic_check.html`, a person finds the outsider in at least 18 of 30 topics, and at most 3 fewer than for k-means |

## 6. Limits

- The two-year test used about a tenth of the real volume. The full-volume test covers 20 weeks.
- The trend and phrase tests show that the signals are real, not that they are interesting.
- The planted concepts were hidden real phrases, so the phrase test had an advantage over the map. An earlier version of this test, using arbitrary k-means groups as concepts, found nothing with the map or the phrases.
- The trend tests used the final map for all weeks, which knows slightly more than a live one would.
- The feed test uses authors as readers. Real readers may differ.
- Trends, emergence and links were tested with the smaller potion model. The main clustering, drift and feed results use bge-small.
- Only small free embedding models were tried, because the laptop is slow.
- Timings came from a busy laptop.
