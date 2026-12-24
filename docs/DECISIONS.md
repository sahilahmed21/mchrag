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
User result: map 30/30, k-means 30/30 (guessing about 5/30). Gate (at least 18, no more than 3 below k-means): PASS.
Limit: both hit the ceiling, so the test shows the topics are coherent, not that the map is better than k-means.

## Orchestrator end-to-end review
- Stage 1, 2, 3 gates re-run independently and passed. Stage 4 has no automatic acceptance (one week of use): OPEN.
- Live run: `follow cs.DB --since 21d` then `sync`: 164 fetched, embedded, placed; second sync 0/0/0; `check` ok.
  `serve`: briefing, map, search, saved answered 200; foreign Host 403; form-encoded POST 415.
- Stages 5 to 7 not started: they wait for stage 4 acceptance.
