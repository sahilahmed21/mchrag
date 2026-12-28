# Engineering decisions

## Stage 1: topic map and store (2026-12-24)

### Built
`radar/topics.py` (pure map logic), `radar/store.py` (section 6 schema, all SQL), `gates/stage1.py`, `tests/`, an empty root `conftest.py` (puts the repo on the test path).

### Public interfaces
```python
# radar.topics
kmeans(X, k, iters=20, seed=0) -> labels
Changes(moved: {paper: topic|None}, events: [(kind, source, target, papers, detail)],
        born: {topic: start_centroid}, gone: [topic], history: [(topic, papers, centroid)])
TopicMap(vectors: {paper: unit float32}, of: {paper: topic}, start: {topic: centroid}, budget=150, next_id=1)
  .place(paper_ids) -> Changes      # one by one, in the given order; k-means if the map is empty
  .remove(paper_ids) -> Changes     # dissolves topics left under 8
  .weekly() -> Changes              # tidy, rebalance, clean up, history
  .drifted() -> [topic]; .near(paper) -> topic
  state: .vec .of .members .ids .C .start .next_id .budget

# radar.store
week_of(iso_date) -> int            # Monday-based
Store(path, budget=150)             # budget is stored at creation; .db is the sqlite3 connection, .week
  .follow(category, since)
  .add_paper(arxiv_id, title, abstract, created, categories, version=1, authors="", embedding=None) -> id
  .set_embedding(paper_id, vector|None)
  .load_map() -> TopicMap
  .commit(changes, week=None, unfollow=None) -> revision|None   # unfollow=(category, ids)
  .place(tm, paper_ids)             # the driver sync should use: dates order, weekly, commits
  .unfollow(tm, category) -> int
  .rename(topic_id, name|None)
  .current() / .replay(revision=None) -> {paper: topic}
  .check(complete=False)            # raises ValueError
```

### Decisions
- **Determinism.** Map behaviour depends only on vectors, membership, live topics' start centroids, the next topic id and the budget, all loaded from the database. Centroid sums are int64 fixed point (2^30), so incremental updates and a fresh load give identical bits. Members are always processed in paper id order; ties go to the lowest topic id. k-means has a fixed seed. No clock is read by any rule (`revision.at` is display only).
- **Weekly trigger.** `Store.place` sorts by (created, arxiv_id). When the next paper's week is later than `meta.week`, it runs `weekly()` and stores the new week in the same transaction. A quiet gap of several weeks gives one run. Older papers (a newly followed category's backfill) never trigger one.
- **Cold start.** An empty map is built by k-means from the first 12 weeks of the papers passed in (fewer if that is all there is).
- **Few papers (fewer than K*8).** k = max(1, n // 8) topics, not K. Weekly rebalancing splits any topic of 16 or more papers without a paid merge until K is reached. A map with no papers has no topics and cold-starts again, with new ids.
- **Dissolve** happens in `remove` and as the last weekly step (spec order: tidy, rebalance, clean up). The only topic is kept while it has at least one paper.
- **Removal in the log.** `placement.topic_id NULL` means the paper left the map (for revised papers). `unfollow` deletes the papers' placement rows instead, as section 6 says.
- **Events** are `born` (cold start), `split` (source = origin, target = new), `merge` (source = gone, target = survivor), `dissolve` (target = where most went), `rename`, `unfollow` (papers = count, detail = category).
- **Names and labels:** `topic.name` and rename are here. `label` stays NULL; distinctive phrases plus central paper belong to stage 4 (map page), which needs them first.
- **Areas** are recomputable from centroids, so they are not stored; stage 4 owns them.
- **Drift** is computed (`drifted()`), not stored; stage 4 shows it.
- `parent_id` is a column only.

### Deviations from the spec
- The pre-commit check does not require every embedded paper to have a topic, because sync embeds in batches before placing. `check(complete=True)` enforces it; stage 2 should call it when marking a fetch placed.
- Added `meta.budget` and `meta.week`; partial indexes `paper_unplaced` and `topic_live`.
- `add_paper` / `set_embedding` / `follow` exist only so stage 1 can fill the database. Revisions (changed text) are stage 2: commit `tm.remove([id])`, then clear the vector.

### Gate
`OMP_NUM_THREADS=4 .venv/bin/python gates/stage1.py`
```
random: 10000 operations {'place': 4511, 'reload': 558, 'remove': 2799, 'rename': 903, 'unfollow': 186, 'weekly': 1043}
random: every rule kept, replay equals current map, reload identical (161 s)
quality: 19561 papers, 150 topics, events {'born': 150, 'dissolve': 51, 'merge': 15, 'split': 66}
quality: neighbours in same topic: map 0.5264, batch k-means 0.5377, ratio 97.9%
quality: 83 s
GATE stage1: PASS
```
Unit tests: `.venv/bin/python -m pytest -q` -> 19 passed (no `research/` data needed).

The batch baseline is this repo's numpy spherical k-means, best of 3 seeds, 50 iterations (faiss is not installed). The random-operation run uses synthetic 12-dimension vectors, budget 12. It replays the placement log incrementally after every operation and in full every 100.

### Known limits
- The gate takes about 4 minutes on this laptop, above the one-minute aim.
- After a failed commit the in-memory `TopicMap` is ahead of the database: discard it and `load_map()`.
- Paper ids decide processing order inside the map, so stage 2 must insert papers in a reproducible order for crash equivalence.
- Reload identity was tested within one BLAS setup; a different thread count or numpy build could flip an exact near-tie.
- The budget cannot be changed after the database is created.
- `TopicMap` holds all vectors in memory, and `tm.vec` must contain a paper before it is placed (`load_map()` after embedding does this).

## Stage 2: arXiv, embeddings, sync (2026-12-24)

### Built
`radar/arxiv.py`, `radar/embed.py`, `radar/sync.py`, `radar/__main__.py`, sync methods in `radar/store.py`,
`gates/stage2.py`, `tests/test_sync.py`, `tests/fake_arxiv.py` (offline arXiv and fake embedder).

### Commands
```
python -m radar model                      # download the model if absent (pinned revision, sha256 checked)
python -m radar follow cs.IR --since 90d   # or a YYYY-MM-DD date
python -m radar sync
python -m radar unfollow cs.IR
python -m radar check
```
Database: `--db`, else `$RADAR_DB`, else `radar.db` in the repo root (gitignored). Model: `--model-dir`, else
`$RADAR_MODEL_DIR`, else `research/data/models/bge`. The files are Xenova/bge-small-en-v1.5
`onnx/model_quantized.onnx` (saved as `int8.onnx`) and `tokenizer.json`.

### Public interfaces
```python
# radar.arxiv
Paper(arxiv_id, version, title, abstract, authors, created, updated, categories)
parse(bytes) -> (total, [Paper])          # ValueError on anything unexpected
pages(category, since "YYYYMMDDHHMM", get=http_get, size=500) -> yields [Paper]
# radar.embed
model_dir(path=None); download(directory)
Embedder(directory=None); e(texts) -> unit float32 (n, 384); e.id
# radar.sync
sync(store, db_path, embedder, get=http_get, size=500) -> {"fetched", "embedded", "placed"}
fetch(store, get, size); embed(store, embedder); place(store); lock(db_path)
# radar.store (new)
followed(); save_page(category, since, papers, cursor); fetch_failed(category, error); fetch_ok(category)
unplaced_fetch(); mark_fetched(); mark_placed()          # mark_placed calls check(complete=True)
check_model(id); to_embed(limit); save_vectors(model, [(paper_id, vector)]); unplaced()
```

### Decisions
- **One text per model run.** int8 dynamic quantisation scales activations over the whole batch: batched and
  single vectors differed by up to 0.021 per component (cosine 0.997). Batches would make a resumed sync differ
  from a clean one. Cost: about 30% throughput (15.7 against 22.4 papers/s at load 10).
- **Model identity** is `meta.model`: hashes of the ONNX and tokenizer files, pooling (CLS), 256 tokens.
  Sync refuses to run with a different one. Text embedded is title, newline, abstract.
- **Cursor** is the newest `lastUpdatedDate` seen per category, saved with each page. Sync starts 7 days before
  it, because arXiv announces some papers days after their timestamp. The cursor never advances to "now", so
  a spurious empty result loses nothing.
- **Paging** restarts each request at the last timestamp seen (offset only when one minute fills a page).
- **Revisions.** Changed title or abstract: off the map and vector cleared in the page's transaction, one paper
  at a time so that page borders do not change the result. Version-only changes update the version.
- **`since`** filters on first submission date. Older papers revised later are not added.
- **Markers:** `meta.fetched` and `meta.placed` counters. A fetch counts only when every category succeeded.
- XML with a DTD or NUL bytes is refused; ids, dates and category names are validated by pattern.

### Deviations from the spec
- A fetch that fails in any category is not embedded or placed until a later sync completes it.
- `followed.last_ok` changes only when a fetch brought something new (or cleared an error), so that a sync
  with no news changes no row.
- `lastUpdatedDate:[..]` as a query filter is not in arXiv's API manual. It worked against the live API
  on 2026-12-24 (2 requests, `cs.IR`).

### Gate
`OMP_NUM_THREADS=4 .venv/bin/python gates/stage2.py`
```
clean sync 1: 600 papers, 17 revisions, events {'born': 8, 'merge': 1, 'split': 1}, ticks {'fetch': 9153, 'embed': 1296, 'place': 1544}
clean sync 2: 750 papers, 86 revisions, events {'born': 8, 'merge': 3, 'split': 3}, ticks {'fetch': 3480, 'embed': 411, 'place': 956}
(a) 100 kill -9 in 83 trials, landed in {'fetch': 30, 'embed': 35, 'place': 35} (first sync 53, second sync with revisions 47); 83/83 identical to the clean run, all replay
(b) repeated sync after each stage: changed tables none
time 73 s
GATE stage2: PASS
```
A tick is one SQL statement, page request or embedded text; the child SIGKILLs itself at a random one.
Sensitivity check: with `meta.week` written just after its commit instead of inside it (in a scratch copy),
the gate reported FAIL (1 trial differed). Stage 1 gate and 25 unit tests pass after the `store.commit` refactor.

Real model, 332 `cs.IR` papers from `research/data` through the fake source: sync 27 s, second sync changed
nothing, 20 topics. Cosine with the prototype's vectors: mean 0.9982, min 0.9962. Speed: 14.8 to 18.7 papers/s
on a loaded laptop (spec assumed 20).

### Known limits
- A paper announced more than 7 days after its `updated` time is missed.
- If arXiv fails mid-fetch, revised papers already saved stay off the map until a sync completes.
- Two `sync` processes are locked out; `follow` and `rename` are single transactions and do not take the lock.
- The lock uses `fcntl` (Linux, macOS only).
- `tokenizers` 1.0 API is used (`truncation`, `compile()`); 0.x will not work.
- The kill test covers process death, not power loss.

## Stage 3: search and related papers (2026-12-24)

### Built
`radar/search.py`, the keyword index migration in `radar/store.py`, `gates/stage3.py`, `tests/test_search.py`.

### Public interfaces
```python
# radar.search  (read-only; results are paper ids, best first)
PREFIX, MAX_QUERY = 500, DEPTH = 50, RRF_K = 60
merge(a, b) -> [(id, score)]                      # reciprocal rank fusion
Search(store, embedder)
  .search(query, k=10)    -> [(paper_id, score)]  # hybrid; at most 2*DEPTH; ValueError over 500 characters
  .related(paper_id, k=10) -> [(paper_id, cosine)] # vectors only, never the paper itself
                                                  # [] if it has no vector, ValueError if unknown
  .nearest(vector, k=10, skip=None) -> [(paper_id, cosine)]
  .keywords(query, k=50)  -> [paper_id]           # BM25
```

### Decisions
- **Recipe of `ret.py`:** words are `\w+` of the lowercased query minus its stopword list (all words if nothing
  is left), each quoted and joined with OR; 50 results per list; RRF k = 60; ties go to the vector list. The bge
  prefix is added to search queries only.
- **No query syntax.** Only `\w+` runs reach FTS5, always quoted, so operators, quotes and column filters are
  plain words. A query with no words uses vectors alone. Lone surrogates are replaced. A blank query returns [].
- **Index:** `paper_fts` now uses `porter unicode61` as `ret.py` did (stage 2 had the default tokeniser). Opening
  a `Store` drops and rebuilds an index that is missing or has another definition, with its triggers, in one
  transaction.
- **Vectors in memory,** reloaded when `pragma data_version` or this connection's `total_changes` moves. Search
  refuses a database embedded with another model.
- No CLI command: section 8 names none; stage 4 calls `Search`.
- `pyarrow` is used by the gate only, supplied by `uv run --with`; it is not installed in `.venv`.

### Deviations from the spec
None. SciDocs has no query paper in its corpus, so the gate adds each query title (embedded with the question
prefix, as measured) as a temporary paper and calls `related()`. In the product `related()` uses the paper's own
vector (title and abstract, no prefix), which this benchmark does not measure.

### Gate
`OMP_NUM_THREADS=4 uv run --python .venv/bin/python --with pyarrow gates/stage3.py`
```
scifact: 5183 docs, 300 queries; cached against product vectors on 64: cosine mean 0.9983 min 0.9972, nearest cached row is its own 64/64
  keywords   nDCG@10 0.684  table 0.684  -0.000
  bge alone  nDCG@10 0.699  table 0.698  +0.001
  hybrid     nDCG@10 0.729  table 0.722  +0.007
  ok: hybrid 0.7289, target 0.722 +-0.01
nfcorpus: 3633 docs, 300 queries; cached against product vectors on 64: cosine mean 0.9984 min 0.9974, nearest cached row is its own 62/64
  keywords   nDCG@10 0.323  table 0.323  -0.000
  bge alone  nDCG@10 0.351  table 0.349  +0.002
  hybrid     nDCG@10 0.363  table 0.364  -0.001
  ok: hybrid 0.3630, target 0.364 +-0.01
scidocs: 6000 docs, 300 queries; cached against product vectors on 64: cosine mean 0.9981 min 0.9950, nearest cached row is its own 64/64
  keywords   nDCG@10 0.257  table 0.257  +0.000
  bge alone  nDCG@10 0.345  table 0.342  +0.003
  hybrid     nDCG@10 0.327  table 0.329  -0.002
  related    nDCG@10 0.345  table 0.342  +0.003
  (info) title embedded without the question prefix, vectors only: 0.336
  ok: related 0.3451, target 0.342 +-0.01
latency at 100,000 papers, 30 title queries
  load vectors (first query, and after any database change): 688 ms
  embed query:   median 13 ms, max 30 ms
  vector scan:   median 31 ms, max 40 ms
  keyword:       median 195 ms, max 316 ms
  search total:  median 396 ms, max 543 ms
  related total: median 32 ms, max 48 ms
time 191 s
GATE stage3: PASS
```
The two nfcorpus sample rows whose nearest cached row is not their own are duplicate documents (the subset has
40 duplicate texts). Unit tests: 31 passed. Stage 1 and 2 gates pass again after the store change.

Latency rerun on the same synthetic set (load average 9 to 12): search total median 292 ms, max 438 ms with
`OMP_NUM_THREADS=1`; median 381 ms, max 860 ms with 4.

### Known limits
- Section 9 says to revisit search when total time passes 500 ms. At 100,000 papers the median is below that,
  but the slowest queries on a loaded laptop are above it. Keyword search is most of the time.
- ONNX Runtime uses all cores by default, so search slows when the laptop is busy.
- Every database change (each sync batch too) makes the next query reload all vectors (0.5 to 0.7 s at 100,000).
- A `Search` belongs to one thread, like its `Store` connection: stage 4 needs one per thread or a lock.
- SciFact hybrid is 0.007 above the table. Its sources were not separated: product query embeddings (one text
  per run) and cached prototype document vectors differ slightly from the prototype's run.
- The gate takes about 3 minutes, above the one-minute aim.

## Stage 4: web page (2026-12-24)

### Built
`radar/web.py`, `radar/index.html` (the one page), `radar/describe.py` (topic labels and areas), the `serve`
command, web methods in `radar/store.py`, `gates/stage4.py`, `tests/test_web.py`, `tests/web_fixture.py`,
`USAGE.md` (setup and daily commands).

### Public interfaces
```
python -m radar serve [--port 8765]          # 127.0.0.1 only
GET  /                                       # the page
GET  /api/briefing?since=REVISION            # default: the "seen" marker
GET  /api/map | /api/topic/{id}?offset= | /api/search?q= | /api/paper/{id}/related | /api/saved
POST /api/topic/{id}/name {"name": str|null} | /api/paper/{id}/saved {"saved": bool} | /api/seen {"revision": int}
```
```python
# radar.describe
describe(store)                              # writes topic.label and meta areas, areas_week; only what changed
phrases(title); distinctive(inside, overall, n, total); centres(topic_of, vectors); group(C, previous)
# radar.web
server(db_path, embedder, port) -> ThreadingHTTPServer; serve(db_path, embedder, port)
# radar.store (new)
Store(path, budget=150, **sqlite3_connect_args); meta(key); placed_titles(); save_description(labels, areas, week)
snapshot(); topics(); latest_revision(); new_since(rev); events(since); papers(ids); topic_paper_ids(t, limit, offset)
saved_ids(); set_saved(id, bool); set_seen(rev); follow_status()
```

### Decisions
- **Labels** are written by `sync` (and `unfollow`, and by `serve` if any are missing), not by the web code.
  `topic.label` is "phrases\ncentral title". A typed name is `topic.name`; nothing but `rename` writes it.
- **Phrases:** 1 to 3 words from titles, ranked by share in the topic times log lift, small bonus for length;
  words such as "language" or "model" cannot name a topic alone. Tuned by eye on `research/data`.
- **Areas:** their 15 centres are stored in `meta` and moved one step per map week (as `iteration-3/conn.py`),
  so topics keep their area. Stability on product data was not measured (spec: 99%).
- **New** means first placed after the seen revision. Revised or re-placed papers are not new again. The marker
  moves only on "Mark all as seen", never on page load.
- **One connection and one `Search` behind a lock**; each GET reads one snapshot. The page's own writes do not
  reload the vectors; another process's commits do.
- **Section 9:** Host must be `127.0.0.1:port` or `localhost:port`; POST needs `application/json`, a matching
  Origin if one is sent, and at most 4 KB; CSP allows only the page's two inline blocks by hash; all text goes
  into the DOM as text nodes; links only for well-formed arXiv ids.
- Secondary papers: up to 3 topics within 0.02 cosine of the paper's own, computed per request.

### Deviations from the spec
- Added `GET /api/saved` (section 8 has no way to list saved papers).
- `/api/briefing` has only the "New papers" and "Map changes" rows, as scoped for this stage.
- `topic_history.label` is left empty; nothing in this stage reads it.

### Gate
`OMP_NUM_THREADS=4 .venv/bin/python gates/stage4.py` (smoke test only; the acceptance "you use it for one week"
is the user's and is **not** done).
```
time 2 s
GATE stage4: PASS (smoke only; acceptance is one week of use)
```
Unit tests: 36 passed. Stage 1, 2 and 3 gates rerun after the store and sync changes: PASS (stage 1 ratio 97.9%,
stage 2 83/83 identical after 100 kills, stage 3 hybrid 0.729 / 0.363, related 0.345).

Checked in Chrome: map, New, topic, rename, save, search (dark), saved (500 px wide), related, gone topic,
keyboard (Tab to a topic link, Enter, focus on the heading). Only console error: the expected 410.

Timings, 30,000 papers (19,561 real plus noisy copies), load average 5 to 10:
page 2 ms; briefing 55 ms; map 50 ms; topic 150 ms (189 KB); search median 100 to 200 ms, max 551 ms;
related 15 to 65 ms; writes under 30 ms; vector load at startup about 2 s; `serve` memory 245 MB;
map build (`place`) 48 s; `describe` 2.5 s.

First sync of the six categories, `--since 90d`: arXiv reported 34,523 entries on 2026-12-24, 72 pages of 500
(one page took 2.1 s): about 6 minutes of fetching (estimate). Embedding measured 13.8 papers/s; for about
28,000 unique papers (estimate from the weekly rate) about 34 minutes. Total about 40 minutes, not run.

### Known limits
- While a sync writes, each request reloads the vectors (about 1.3 s at 30,000 papers).
- Topics that were born and gone between two `describe` runs have no label ("earlier topic N"); the first
  sync runs several weekly rebalances, so some lineage reads that way.
- Before the first "Mark all as seen", New lists every paper and every past map change.
- No screen reader was run.

## Stage 0 (human topic check), 2026-12-24
Result, one person: map 30/30, k-means 30/30 (guessing about 5/30). Gate (at least 18, no more than 3 below k-means): PASS.
Limit: both hit the ceiling, so the test shows the topics are coherent, not that the map is better than k-means.

## End-to-end review of stages 1 to 4
- Stage 1, 2, 3 gates re-run independently and passed. Stage 4 has no automatic acceptance (one week of use): OPEN.
- Live run: `follow cs.DB --since 21d` then `sync`: 164 fetched, embedded, placed; second sync 0/0/0; `check` ok.
  `serve`: briefing, map, search, saved answered 200; foreign Host 403; form-encoded POST 415.
- Stages 5 to 7 not started: they wait for stage 4 acceptance.

## Stage 5: growing topics and emerging phrases

Built while stage 4's acceptance, one week of use, was still open.

### Built
`radar/brief.py` (read-only, nothing stored, no schema change), `Store.dated_papers()`, three keys in
`GET /api/briefing` (`trends_reason`, `growing`, `emerging`), two plain sections on the New page,
`tests/test_brief.py`, `gates/stage5.py`.

```python
brief(store) -> {"reason": str|None, "growing": [...], "emerging": [...]}
growing(topic_of, day, end) -> [{topic, recent, before, growth}]          # growth None: no earlier paper
index(titles, abstracts) -> (vocabulary, paper, word, in_title)
emerging(indexed, vectors, day, end) -> [{phrase, recent, before, growth, rows}]   # brief() drops rows
tail(k, n, p) -> float                        # binomial P(X >= k); 1.0 at or below the mean
discoveries(pvalues, q) -> bool array         # Benjamini-Hochberg
```

### Decisions
- Weeks are 7-day steps back from the newest date, so the recent window is never a part week.
- Only the dates all followed categories cover count: from the latest `since` to the earliest cursor. Under 84
  days of that, or a category never synced, gives `reason` instead of results.
- The false discovery correction runs over all topics, and over all phrases used by at least 8 papers, before the
  other filters. Phrases come from `describe.phrases` on the title and on each abstract clause.
- "Focused subject": mean pairwise cosine of the recent papers' centred BGE vectors above 0.12 (the prototype's
  value, chosen there by eye on other vectors; not retuned). On six, style words score 0.02 to 0.07, subjects
  0.12 to 0.33; `generators` 0.07, `repair` 0.106 and `autoregressive` 0.113 fall below.
- Phrases whose recent papers overlap by 40% or more of the smaller set are merged (as in the prototype).
- The web page keeps the result until the map changes.

### Deviations from the spec
None known. The prototype also required a fifth of a phrase's papers to have it in the title; section 7 says
3 titles, so only that is applied.

### Gate
`OMP_NUM_THREADS=2 nice .venv/bin/python gates/stage5.py` (load average 14 to 25 from a running sync):
```
six: 19561 papers, 103 weeks, 150 topics, 23 checks
  real     flags per check: growing topics 0.22 (max 1), emerging phrases 1.78 (max 9)
  shuffled flags per check: growing topics 0.03 (max 1), emerging phrases 0.00 (max 0)
  emerging phrases, 4 weeks to 2026-12-16 (for the user to judge):
    looped: 12 recent, 19 earlier, 14.8x
    coding agents: 33 recent, 109 earlier, 7.1x
    prefill: 16 recent, 69 earlier, 5.4x
    prefix: 23 recent, 140 earlier, 3.9x
    world models: 18 recent, 102 earlier, 4.1x
    llm agent: 15 recent, 95 earlier, 3.7x
    robot: 34 recent, 283 earlier, 2.8x
  growing topics at the same date:
time 212 s
GATE stage5: PASS (shuffled dates only; phrase usefulness is OPEN, the user judges)
```
(example titles left out here; the script prints them.) Unit tests: 43 passed.

**OPEN (human):** at least half of the phrases judged useful. Not claimed.

### Known limits
- The first briefing after the map changes computes the trends inside the request and holds the server lock:
  indexing 19,561 papers took 52 s at load average 25 (not measured unloaded). Move it off the request if it
  hurts.
- six is a thin sample (about 190 papers a week). No run at real density: `dense` has no stored vectors, and
  `radar.db` was still embedding. Later: copy it with the sqlite3 backup API and run
  `gates/stage5.py <copy>`.
- The page's two new sections were syntax-checked, not looked at in a browser.

## Stage 6: personalised feed

Status: built. Offline proxy passes. **The real gate (beats newest-first on papers you actually save) is OPEN**:
it needs a person's saved papers.

### Built
`feed()` in `radar/brief.py`, `Store.recent_unsaved_ids()`, a `feed` key in `GET /api/briefing`, one plain
section "Close to your saved papers" on the New page, `tests/test_feed.py`, `gates/stage6.py`. No schema change,
nothing stored, no new endpoint.

```python
feed(ids, matrix, candidates, saved, limit=None) -> [(paper_id, score, nearest_saved_id)]   # best first
Store.recent_unsaved_ids(days) -> [paper_id]                                                # newest first
GET /api/briefing -> "feed": {"reason": str|None, "days": 28, "papers": [paper + "close_to": {id, title}]}
```

### Decisions
- Score is the average cosine to the saved papers (3.7). The nearest saved paper is only the reason shown (7).
  No topic boost.
- "Recent" (not defined by the spec): the 28 days (`brief.RECENT`) up to the newest embedded paper, unsaved only.
  Independent of the "seen" marker, so "Mark all as seen" does not empty the feed. Top 20.
- Zero saves: empty list, "Save a paper to see recent papers close to it."
- Computed on every briefing request (0.44 s with 3 saves on a copy of radar.db taken during the sync).

### Gate: `.venv/bin/python gates/stage6.py`
```
OFFLINE PROXY (authors as readers, not real saves)
spec split, last 40% as candidates: 1117 readers, 7825 candidates
  feed          AUC 0.758  targets in top 1% 15.9%
  newest-first  AUC 0.474  targets in top 1% 0.7%
product window, last 28 days: 320 readers, 800 candidates
  feed          AUC 0.736  targets in top 1% 11.2%
  newest-first  AUC 0.501  targets in top 1% 0.9%
proxy: PASS
real gate (beats newest-first on papers you actually save): OPEN
```
The first block reproduces 3.7 (0.758, 16%).

### Evaluating on real saves
`.venv/bin/python gates/stage6.py path/to/radar.db` (read-only) replays each save made after another one: place in
the feed against place in newest-first among the unsaved recent papers then on the map (`placement` + `revision.at`).

### Known limits
- The replay is not a fair A/B test. Where a save was made from is not recorded, so saves made from the feed favour
  the feed and saves from topic pages favour newest-first. Unsaved papers leave no trace. Recording the source of a
  save needs a schema change, which the spec does not ask for.
- Saves of papers older than the window are counted as not replayable, not scored.
- A proxy win says authors' later papers are close to their earlier ones, not that a reader would save them.

## App UI (radar as a desktop app)

Built: `radar/index.html` rewritten; `radar/jobs.py` (sync subprocess, trends thread); `radar/launch.py`
(`app`, `install`); new endpoints; `tests/test_app.py`; screenshots in `docs/screenshots/`.

Interfaces
- `GET /api/ping` -> `{app, db}`; `GET /api/sync` -> `{running, fetching, papers, unembedded, unplaced, last}`;
  `POST /api/sync` `{}` (400 nothing followed, 409 running); `GET /api/sources`; `GET /api/check` -> `{ok, message}`;
  `POST /api/follow` `{category, since="90d"|ISO}` (400, 409 already followed; at most 1100 days back);
  `POST /api/unfollow` `{category, confirm: true}` (400, 404, 409 while syncing); `GET /icon.svg`,
  `GET /manifest.webmanifest`. Additions: briefing `trends_pending`, topic `nearby`, paper `categories`.
- `jobs.Syncer(db_path, model_dir)`: `.running()`, `.start()`, `.last()`; `jobs.Trends(db_path).get(key)`.
- `launch.app(db, port, model_dir)`, `launch.install(db, port, model_dir) -> Path`; `sync.locked(db)`,
  `sync.since_date(text)` (moved from `__main__`); `Store.progress()`, `Store.sources()`.

Design: text first, one 70ch column, sidebar (top bar under 46rem), system fonts, warm neutrals, one muted
teal, light and dark by `prefers-color-scheme`. No cards, shadows or icons; small uppercase rules separate
sections. Paper rows expand the abstract in place with `<details>`. Hash routes; `/` goes to search. Removal is
confirmed in the page and states the exact number of papers deleted.

Decisions
- Sync progress is read from the database (rows without vector, rows without topic) and the file lock, so it
  survives reloads and server restarts and also shows a sync started in a terminal. `sync.py` prints nothing new.
- The sync child has its own session and logs to `<db>.sync.log`; its last line is the record of success.
- Trends run in one thread with its own connection. A request waits 1 s, then shows the previous result or
  "Computing". A thread, not a process: requests stayed at 0.04 to 0.2 s during a 29 s computation on 13,984 papers.
- Status endpoints use a second connection and lock, so they never wait for the map to load.
- No service worker: not needed for an `--app` window.
- The server keeps running after the window closes.

Gates (after the change): `pytest` 56 passed; stage4 PASS; stage5 PASS; stage6 proxy PASS. Stage gate code unchanged.

Browser check (Playwright/Chromium, scratch copy of radar.db, its 13,984 embedded papers placed, `since` moved
back to 2026-09-01 so trends had 12 weeks): every view at 1280 and 390 px, light and dark; no console errors,
no horizontal overflow. Sync progress and failure used a stand-in command (no arXiv traffic).

Known limits
- No real sync was started from the button.
- The window from `app` and the launcher were not opened on a real desktop.
- Probing the lock takes it for an instant; a terminal `sync` started in that instant would report "running".
- Removing a category runs in the request and pauses reading requests for some seconds.
- Following an unknown but well-formed category (`cs.ZZ`) is accepted and fetches nothing.
- Topic history is splits and merges only; size over time is not shown.

## Stage 7: two-week use and the article

- Article written: `docs/ARTICLE.md` ("What survives in MCHRAG?"), with the negative results. `README.md`
  links it. Not published anywhere.
- **OPEN (human):** two weeks of use. Also still open: phrase usefulness (stage 5), the feed on real saves
  (stage 6). The article lists all three under PENDING.

## Review of stages 5 to 7 (2026-12-24)

Fixed after independent review:
- `serve` answers `/api/ping` while the model and map load, so `app` no longer reports the port as taken.
- A followed category with no papers no longer disables trends; the trends cache now keys on each cursor's date.
- The sync child gets an absolute model path.
- Unfollow is refused (409) if the counts shown in the confirmation are out of date.
- Today shows 5 feed papers, the rest behind "more".

Checked: 58 tests; gates stage2 and stage4 re-run after the fixes; stage5 and stage6 re-run before them.
Real 90-day sync: 25,261 papers, `check` ok, about 60 minutes.

Still open, because they need a person: phrase usefulness, feed on real saves, two weeks of use.

## Stage 8: the paper itself, and Ask (2026-12-25)

Until here the project had used one idea of MCHRAG and implemented none of it. This stage implements the paper
(tree, incremental inserts, routing, answers), uses it in the app and tests it on the paper's own question sets.
Results: `docs/EVALUATION.md`, section 1.

### Built
`radar/tree.py`, `radar/ask.py`, `radar/llm.py`, `jobs.Index`, the Ask view, `bench/`, `gates/tree.py`; tests
`test_tree`, `test_ask`, `test_llm`, `test_bench`, `test_retrieval`, `test_answers`.

### Public interfaces
```python
# radar.tree  (numpy only, no I/O)
Settings(prototypes=3, quantile=.9, tolerance=.1, leaf_max=64, leaf_min=8, children_max=16, roots_max=16,
         beam=16, gap=.02, margin=.02, gate=True, planes=0, seed=0)
Tree.build(ids, vectors, settings) ; .insert(id, vector) ; .route(vector, beam=None) -> ids in the leaves reached
    .search(vector, k, beam=None) -> [(id, cosine)], how many were scored ; .leaves() ; .check() ; len(tree)
# radar.ask
find(search, index, question, mode) -> [(paper id, cosine)], {mode, scored, centroids, papers, shared, ms}
messages(question, papers) ; checked(text, n) -> text without citation numbers that name no paper
# radar.llm
complete(messages, max_tokens, timeout) -> {text, model, cut, prompt_tokens, seconds}   # Unavailable, Failed, TimedOut
ready() -> model name | None ; run(port, name, directory)      # becomes llama-server
# radar.jobs
Index().get(ids, vectors) -> tree, or None until it covers exactly these
```
- `GET /api/ask` -> `{model, tree: {ready, papers, error}}`; `ready`: the tree covers the current papers.
- `POST /api/ask` `{question, mode: "tree"|"exact", answer: bool}` -> `{question, sources, retrieval, answer, generation}`
  (400; 404 no papers; 409 an answer is being written; 502 unusable reply; 503 model not running or loading; 504).

### Decisions
- **The tree is separate from the topic map.** The map's tests rejected the paper's leaves as topics; Ask needs them as the
  paper has them.
- **In memory, built in a thread.** 25,280 papers take about a minute and a half. While the tree does not cover exactly the
  current papers (first build, after a sync, failed build), exact search answers and the page says so. An earlier version
  let the old tree answer; after a sync that revised a paper it missed every new one.
- **llama.cpp as its own process, on loopback.** No new Python dependency, and a graphics driver reset does not take the app
  down. It happened once in testing (`-ub 128` keeps each piece of work short; not seen since).
- **Qwen3.5-4B for Ask, Qwen3-4B for the benchmark.** On six questions over real papers Qwen3-4B misread three papers in
  one answer and cited none in another; Qwen3.5-4B misread one. The benchmark keeps the paper's model family.
- **Five papers, at most 250 tokens.** Eight papers and longer answers took 91 to 153 s under load; now 35 to 51 s.
- **The benchmark's beam comes from the paper's Figure 5a, not from our answers.** The paper gives no beam.
- **Costs are compared at equal quality.** A beam counts leaves, and trees with other settings have leaves of other sizes, so
  the same beam is not the same work.
- **Tree and exact search are compared over all 1,000 questions, and the model is asked only where their passages differ.**
  The same prompt gives the same answer. Few answers change, so the page gives their number and a sign test, not a
  bootstrap interval, which is too narrow then.
- **DIGIMON's accuracy needs all aliases of an answer at once,** which no PopQA answer does. Ours needs one of them.

### Departures from the paper
Marked `Not in the paper` in `radar/tree.py`. The ones that change behaviour: a minimum leaf size (without it a leaf of one
item has radius 0 and stays alone), no radius gate above the leaves, a stop when a layer no longer shrinks, a new leaf goes
beside the nearest one. Not implemented because the text does not define them: duplicate rejection, replacement of stale
chunks and the entropy monitor of Figure 2. The paper has no deletion; a removed or changed paper causes a rebuild.

### Gate: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python gates/tree.py`
25,280 papers, 300 titles as queries, load average 30 to 45:
```
built in one go: 84.1 s, 12,675 leaves, 81.2% with one paper; check() passed; full beam equals exact on 20 of 20
  beam 16: exact top 8 found 0.740, papers scored 0.009      beam 64: 0.935, 0.034      beam 128: 0.978, 0.062
grown from half: 12,640 inserts in 63.8 s; check() passed; full beam equals exact on 20 of 20
  beam 16: 0.733, 0.009                                      beam 64: 0.930, 0.033      beam 128: 0.972, 0.060
PASS
```
End to end in a browser with the real model: papers after 0.3 to 1.5 s, eight answers in 35 to 51 s, all five papers equal
to exact search each time. After the review, checked again: no tree is built while a sync runs, exact search answers until
the tree is ready, and the page says both. Two answers took 123 and 132 s with the machine at load 31,
and the second one 43 s at load 6.

### Known limits
- At 25,000 papers exact search is faster than the tree. The tree is there to use and examine the method.
- Citations of missing papers are removed; whether a cited paper supports the sentence is not checked.
- The smaller model, embeddings and Top-K differ from the paper's, so its table is not reproduced number by number.
