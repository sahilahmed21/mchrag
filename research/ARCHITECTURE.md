# Research radar: final architecture

Date: 2026-12-24. Status: design for review, no product code yet.

This replaces the design in [REPORT.md](REPORT.md) sections 6 to 8. Scripts and raw results for this iteration are in [iteration-3/](iteration-3/); the previous iteration is in [iteration-2/](iteration-2/).

Labels: **[Tested]** measured here, **[Assumed]** not measured, **[Proposal]** design.

## 1. The product

A local, free research briefing for the arXiv categories you follow. Each day it answers four questions:

1. What is new, and where does it belong?
2. Which topics are really growing?
3. Which phrases are suddenly appearing?
4. Which new papers are closest to the ones I saved?

It uses no paid API and no generative LLM. The topic map is the supporting structure. The briefing is the reason to open it.

## 2. Decisions on each challenge

| Challenge | Verdict | Deciding evidence [Tested] |
|---|---|---|
| Secondary topics | **Accept**, computed rather than stored | Half of papers sit within 0.016 of a second topic. Up to 3 secondaries within 0.02 raise neighbour coverage from 0.54 to 0.73; random topics add nothing |
| Arbitrary depth | **Accept in storage only** | One `parent_id` column costs nothing. The first version shows two levels |
| Size-based splitting is artificial | **Accept.** The 64-paper limit is removed | 40 to 65% of its splits looked no better than cutting one blob in half |
| Coherence-based splitting | **Reject** as tested | Better than the size limit, but beaten by a fixed topic budget on quality and stability |
| History and events | **Accept** | An append-only log rebuilt the current map exactly in every run, including crashed ones |
| Growth percentages | **Reject the naive form, accept a statistical test** | A "25% growth" rule raised 14.3 flags per check on data with no trends, against 26.4 on real data |
| Emerging topics from new clusters | **Reject** | The map gave 0 of 30 planted concepts their own topic. A phrase test found 30 of 30 |
| Novelty by distance | **Reject** | AUC 0.52 to 0.54, where 0.50 is guessing |
| Personalised feed | **Accept**, later stage | 16% of target papers land in the top 1% of the feed; chance is 1% |
| Growing links between topics | **Defer** | 5 links passed against about 0.2 by chance, but they were hard to interpret |
| Identity is not semantic stability | **Accept.** Drift is now measured | After 18 months, 95% of surviving topics still best matched their own starting point |
| Unequal search benchmark | **Accept** | The earlier claim is withdrawn; see 3.6 |

## 3. Evidence

### Data

| Set | Papers | Use |
|---|---|---|
| Six categories, two years | 19,561 | One Wednesday per week, first 200 papers |
| Six categories, 20 full weeks | 41,037 | Every submission |
| Four categories, 4 months | 10,000 | Previous iteration |
| Biology, economics, mathematics | 4,046 | Different domain |

The six categories (`cs.IR`, `cs.AI`, `cs.CL`, `cs.DB`, `cs.DC`, `cs.SE`) received **2,158 papers** in the week of 7 December 2026. That rate is about 112,000 a year, four times the earlier estimate.

### 3.1 Clustering methods

Two-year stream, bge-small vectors. "Neighbours" is the share of a paper's 10 nearest papers in the same topic, relative to batch k-means **with the same number of topics**. "Kept" is the share of papers whose topic is unchanged between the halfway point and the end.

| Method | Topics | Neighbours | Kept | Notes |
|---|---|---|---|---|
| **Topic budget (chosen)** | 150 | 101% | 79% | 10 structural events in the second half |
| Online k-means | 150 | 97% | 93% | Cannot adapt to a new field; see 3.2 |
| Coherence splitting | 196 | 97% | 55% | |
| Size limit 64 (old design) | 457 | 92% | 50% | Topic count grows forever |
| Batch k-means | 150 | 100% | 52% | Full recomputation |
| BIRCH | 314 | 117% | 80% | At least half its topics hold one paper; the largest holds 2,137 |

The budget map and online k-means also beat the size limit with a second embedding model (potion) and in the biology, economics and mathematics set.

**BERTopic** (10,000 papers, refitted at each checkpoint) left 34 to 40% of papers without a topic. With those placed in their nearest topic it beat k-means on neighbours (0.59 against 0.49 after chance correction, 141 topics). On arXiv categories, which the embeddings did not supply, the gap was small: 0.284 against 0.282, and 0.318 against 0.304. On an 8,000-paper potion sample it collapsed into 2 topics. It took about 3 minutes per run and needs heavier dependencies.

### 3.2 Do the extra steps earn their place?

150 topics, bge-small.

| Step | Normal stream, neighbours | New field followed midway (4,046 papers) |
|---|---|---|
| Assign only | 0.486 | 11 topics for the new field; largest topic 1,910 |
| + weekly tidy and clean-up | 0.533 | 12 topics; largest 1,407 |
| + split and merge | 0.520 | 21 topics; largest 543 |

Splitting and merging does not improve a normal stream. It is kept for one reason: without it, following a new field creates giant catch-all topics.

### 3.3 Is the map arbitrary?

Partly, and no more than its alternatives. Maps built in different arrival orders agree with each other (AMI 0.616) as much as k-means runs with different seeds do (0.610). The interface must present topics as a useful grouping, not as the truth.

### 3.4 Trends

20 full weeks, 150 topics, last 4 weeks against the previous 8.

| Rule | Flags, real data | Flags, shuffled dates | Still elevated 4 weeks later |
|---|---|---|---|
| Growth above 25% | 26.4 | 14.3 | 75% |
| Growth above 40% | 14.8 | 3.9 | 88% |
| **Binomial test, 10% false discovery rate** | 12.6 | 0.1 | 90% |

On the thin two-year sample (5 papers per topic per month) the growth rules flagged as many topics on shuffled dates as on real ones. **Trends need volume.** This is why the topic budget is 150: about 57 papers per topic per month.

### 3.5 Emerging phrases

| Method | Planted concepts found |
|---|---|
| **Phrase test** | 30 of 30, within 1 to 5 weeks |
| New topic, budget map (150 or 400 topics) | 0 of 30 |
| New topic, size-64 map | 1 of 30 |

On shuffled dates the phrase test found nothing.

On real data, the raw test mostly finds changes in writing style, such as "frozen", "matched" and "percentage points". Two filters fix most of this: the phrase must appear in titles, and its papers must be about similar things. On the two-year sample 465 raw phrases became 18, led by "decision models", "looped", "coding agents" and "recursive self-improvement". Some weak ones remain, such as "remember".

Two cautions: the filter values were tuned by eye on this data, and the 30 of 30 was measured before the filters were added. A strict filter also drops some real news, such as "gpt-6".

### 3.6 Search, equal conditions

nDCG@10, 300 queries per set. "Hybrid" adds the same keyword engine to each model.

| Model | SciFact (questions) | NFCorpus (questions) | SciDocs (related papers) |
|---|---|---|---|
| Keywords only | 0.684 | 0.323 | 0.257 |
| potion, alone / hybrid | 0.506 / 0.616 | 0.246 / 0.310 | 0.224 / 0.268 |
| MiniLM, alone / hybrid | not run | 0.320 / 0.356 | **0.364** / 0.339 |
| **bge-small**, alone / hybrid | 0.698 / **0.722** | 0.349 / **0.364** | 0.342 / 0.329 |
| Cohere v3 (paid), alone / hybrid | 0.718 / **0.737** | **0.387** / 0.379 | 0.331 / 0.318 |

- The earlier claim that free search beats paid search is **withdrawn**. For questions, paid hybrid leads by 0.015 on both sets, and the SciFact gap is within noise.
- That gap does not justify a paid dependency.
- **Search uses the hybrid. Related papers use vectors alone**, because keywords made that task worse.
- MiniLM is twice as fast as bge-small and better at related papers. bge-small stays the default because it is better at questions and the clustering tests used it. SciDocs was a 6,000-paper subset, and bge-small used its question prefix there, which may have cost it a little.

### 3.7 Personalised feed

There are no users yet, so 1,117 authors stood in for readers: rank new papers from an author's earlier papers and see where their own later papers land. Average similarity to saved papers gave AUC 0.758. The arXiv category alone gave 0.640 and the same topic 0.570. Adding a topic boost did not help, so the feed does not use the map.

### 3.8 Ingestion

- **Crashes:** three runs with 29 `kill -9` crashes and 848 concurrent renames. All ended with the same map as an uninterrupted run, no lost names and a history that replays exactly.
- **Two earlier versions of the protocol failed this test.** Data stayed valid, but the maps differed. The fix is the `placed` marker in section 6.
- **Revisions:** 16% of recent papers had a second version. In 47% of sampled revisions the title and abstract were unchanged. 8% of revised papers would change topic.
- **Near-duplicates:** 4 of 10,000 papers had an almost identical twin. No handling is needed.
- **Unfollowing categories:** removing 10,549 of 41,037 papers took 1 second, kept every rule, and left quality equal to a fresh k-means (0.384 against 0.381).

## 4. The topic map

A fixed **topic budget** `K`, default 150, which you can change.

1. **Start:** group the first 12 weeks of papers into `K` topics with k-means.
2. **Place:** a new paper joins the nearest topic.
3. **Tidy weekly:** move each paper to its nearest topic once. About 3% move.
4. **Rebalance weekly:** find the topic that gains most from being split and the two topics that lose least from being merged. Do both only if the gain is more than 1.5 times the loss. Repeat until it is not.
5. **Clean up:** a topic under 8 papers is dissolved into its neighbours.

The gain and loss use one measure: total similarity of papers to their topic centre. There is no size limit and no rule about how large a subject may be.

`K`, 1.5 and 8 are defaults, not proven optimal values. Results were similar for margins from 1.0 to 3.0 and for budgets from 120 to 250.

**Identity rules**

| Change | Who keeps the ID and name |
|---|---|
| Split | The larger part; the event records the new topic's origin |
| Merge | The larger topic; the other is marked gone and points to it |
| Dissolve | Nobody; the event records where most papers went |
| Drift | The ID stays, but the topic is flagged when its centre is closer to another topic's starting centre than to its own |

**Areas** are 15 groups of topics, found the same way from topic centres. In the test, 99% of topics kept their area from week to week.

**Names** are the topic's most distinctive phrases plus its most central paper. A name you type is never overwritten.

## 5. Architecture [Proposal]

```
 arXiv --> sync (scheduled command) --> SQLite <--> local web page
            fetch -> embed -> place        |          briefing, map, search, saved
                                           v
                        read-only analysis, in memory
                        search | trends | phrases | feed
```

| Module | Responsibility | Writes |
|---|---|---|
| `arxiv` | Fetch and parse metadata | Nothing |
| `embed` | Text to vectors with local bge-small | Nothing |
| `topics` | Place, tidy, rebalance; returns changes and events | Nothing |
| `store` | All SQL and transactions | The database |
| `brief` | Trends, phrases, feed; read-only | Nothing |
| `web` | Page and JSON API on 127.0.0.1 | Names, saved papers, "seen", through `store` |

Runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. SQLite and its FTS5 keyword search come with this machine's Python.

**Stored or computed?** Anything that can be recomputed from papers and membership is not stored: current centroids, secondary topics, trends, phrases and feed scores. History is stored because it cannot be recomputed.

## 6. Storage and sync

```sql
followed(category PK, since, cursor, last_ok, last_error)
paper(id PK, arxiv_id UNIQUE, version, title, abstract, authors, created,
      text_hash, embedding NULL, topic_id NULL, saved_at NULL)
paper_category(paper_id, category, PRIMARY KEY(paper_id, category))
topic(id PK, parent_id NULL REFERENCES topic, name, label, born_rev, gone_rev,
      start_centroid)
paper_fts                              -- keyword index, kept in step by triggers
meta(key PK, value)                    -- placed, seen_rev, model, schema

-- history, append-only
revision(id INTEGER PRIMARY KEY AUTOINCREMENT, at, kind)   -- map, rename, unfollow
placement(paper_id, revision, topic_id, PRIMARY KEY(paper_id, revision))
topic_event(revision, kind, source_id, target_id, papers, detail)
topic_history(topic_id, revision, papers, label, centroid)  -- weekly
```

- `placement` is the exact record: membership at any revision can be replayed. `topic_history` is a weekly summary for charts and drift.
- Weekly centroid history is about 12 MB a year (150 topics, 52 weeks, 1.5 KB each).
- Papers take about 5 MB per 1,000, so six categories need roughly 560 MB a year.
- Every map change, rename and unfollow takes its number from `revision` in the same transaction. History is therefore one ordered list.
- Unfollowing deletes a category's papers and their placements, and records the count. History for those papers is gone by design.

**Sync protocol**

1. If the last complete fetch is not yet placed, finish embedding and placing it first.
2. Otherwise fetch new pages. Save each page in its own transaction. Move the cursor after the last page.
3. Embed papers with no vector, in batches.
4. Place papers in a fixed order. Save each batch with its placements and events in **one** transaction.
5. Mark the fetch as placed.

A file lock allows one sync at a time. Sync never writes `name` or `saved_at`, so it cannot overwrite you. A changed title or abstract clears the vector, so the paper is embedded and placed again.

**Rules checked before every map commit:** each embedded paper has exactly one topic; every topic with papers is alive; the topic count is within budget. Tests also check that replaying `placement` gives the current map.

## 7. How the briefing is calculated

| Item | Rule | Shown when |
|---|---|---|
| New papers | Count by topic since you last looked | Always |
| Growing topics | Share of papers in the last 4 weeks against the previous 8; binomial test, 10% false discovery rate, growth above 25% | At least 12 weeks of data |
| Emerging phrases | Phrase share in the last 4 weeks against all earlier weeks; 1% false discovery rate, at least doubled, at least 8 papers, in at least 3 titles, focused subject | At least 12 weeks of data |
| Close to your saved papers | Nearest saved paper, shown as the reason | At least 1 saved paper |
| Map changes | Splits, merges, dissolved and drifted topics | When they happen |

Trends are recalculated over the **current** map for every week, so a split does not create a false jump. When nothing passes, the page says so. It does not fill the space with weak signals.

## 8. Interfaces

Commands: `follow`, `unfollow`, `sync`, `serve`, `check`.

| Call | Behaviour |
|---|---|
| `GET /api/briefing?since=` | Section 7 |
| `GET /api/map`, `GET /api/topic/{id}` | Tree; papers, secondary papers, lineage. `410` with its successor if gone |
| `GET /api/search?q=` | Vector and keyword results merged; up to 500 characters |
| `GET /api/paper/{id}/related` | Nearest papers, vectors only |
| `POST /api/topic/{id}/name`, `/api/paper/{id}/saved`, `/api/seen` | Safe to repeat |

```python
class TopicMap:                                  # pure logic, no I/O
    def place(self, paper_ids) -> Changes: ...
    def remove(self, paper_ids) -> Changes: ...
    def weekly(self) -> Changes: ...             # tidy, rebalance, clean up
# Changes = moved papers + events; store.commit(changes) saves both or neither
```

## 9. Failures

| Failure | Result |
|---|---|
| Crash at any point | Next sync continues from the markers; tested with a prototype |
| arXiv down or slow | Three retries, then the error is shown; search and the map still work |
| Bad map result | A rule fails before commit; the old map stays |
| Embedding model changed | Refuse to mix; re-embed and rebuild, starting a new history |
| Two syncs | The lock stops the second |
| Hostile text or websites | Text is never rendered as HTML; `Host` is checked; writes accept JSON only |
| Too few papers for trends | The section is hidden, with the reason |

At 100,000 papers on one thread, the vector scan takes 40 to 49 ms. Keyword search takes 263 ms with common words removed. Revisit search when total time passes 500 ms.

At the measured 20 papers a second, daily embedding takes about 15 seconds and the first 12 weeks take about 22 minutes.

arXiv allows one request every 3 seconds on one connection. Its metadata is CC0.

## 10. Benchmark method

Keep these rules for every future comparison:

1. Compare clusterings at the **same number of topics**, or correct for chance.
2. Use at least one measure the embeddings did not supply: arXiv category or shared authors.
3. Every detector is also run on **shuffled dates**. Report both numbers.
4. Search models are compared alone and with the same keyword engine, with confidence intervals.
5. Streams run in date order. Report stability next to quality.
6. Every extra step is tested by removing it.
7. Negative results stay in the repository.

## 11. Roadmap

| Stage | Build | Accept when |
|---|---|---|
| 0 | You complete `iteration-3/topic_check.html` (60 questions) | Our map scores at least 18 of 30 and no more than 3 below k-means |
| 1 | `topics` and `store` with history | 10,000 random operations keep every rule; replay equals the current map; neighbours at least 95% of batch k-means |
| 2 | `arxiv`, `embed`, `sync` | 100 random kills give the same map as a clean run; a second sync changes nothing |
| 3 | Search and related papers | Within 0.01 nDCG@10 of the table in 3.6 |
| 4 | Web page: new papers, map, search, rename, save | You use it for one week |
| 5 | Growing topics and emerging phrases | At most 1 flag per check on shuffled dates; you judge at least half of the phrases useful |
| 6 | Personalised feed | Beats newest-first on papers you actually save |
| 7 | Two-week use and the article "What survives in MCHRAG?" | Published with the negative results |

**First release: stages 0 to 4.** Stages 5 and 6 start only if you keep using it.

**Later, only if needed:** a third visible level, topic links, more sources, full text, optional LLM summaries, a vector index.

## 12. What survives of MCHRAG

Be plain about this in the article. The product is **inspired by** MCHRAG and is not an implementation of it.

| MCHRAG idea | Outcome |
|---|---|
| Index built from embeddings, no LLM | Kept |
| Update without rebuilding | Kept |
| Splitting groups as data grows | Kept in a different form |
| 3 centroids, radius gate, LSH, tree search | Removed after tests |

The clustering itself is online k-means with established split and merge ideas. The original contribution is the evaluation, not a new algorithm.

## 13. Not established

- **Human usefulness.** Only an AI has judged the topics, and only those of the previous design. Stage 0 fixes this.
- **Years at full volume.** The two-year test used a sample of about a tenth of the real volume. The full-volume test covers 20 weeks.
- **Trend and phrase usefulness.** The tests show the signals are real, not that they are interesting.
- **Planted concepts** were hidden real phrases, so the phrase test had an advantage over the map. An earlier version of this test, using arbitrary k-means groups as concepts, found nothing with the map or the phrases.
- **Trend tests** used the final map for all weeks, which knows slightly more than a live one would.
- **The feed test** uses authors as readers. Real readers may differ.
- **Trends, emergence and links** were tested with the smaller potion model. The main clustering, drift and feed results use bge-small.
- **Other embedding models** were limited to small free ones. Larger models were not tried because this laptop is slow.
- **Timings** came from a busy laptop.
