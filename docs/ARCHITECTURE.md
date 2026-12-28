# Architecture

How Research Radar works, and why. The experiments behind the choices are in
[research/ARCHITECTURE.md](../research/ARCHITECTURE.md).

## Goals

- Show each morning what is new, what is growing, which phrases are suddenly common and what is close to the saved papers.
- Cost nothing to run: no paid API, no hosted server. The language model behind Ask is optional and runs on the same
  computer; everything else works without it.
- Never lose topic names or saved papers, and survive being killed at any moment.

## Modules

| Module | Responsibility | Writes |
|---|---|---|
| `arxiv` | Fetch and parse metadata, rate limited | nothing |
| `embed` | Text to vectors with a local int8 ONNX model | nothing |
| `topics` | Place, tidy, split, merge; returns changes and events | nothing (pure logic) |
| `store` | All SQL and transactions | the database |
| `sync` | Runs fetch, embed, place as resumable steps | through `store` |
| `search` | FTS5 and vector search, rank fusion | nothing |
| `tree` | The paper's routing tree: build, insert, search | nothing (pure logic) |
| `ask` | Finds the papers for a question, words the request, checks citation numbers | nothing |
| `llm` | Asks the local model over loopback; `radar llm` fetches and starts it | the model files |
| `brief` | Growing topics, emerging phrases, feed | nothing |
| `web`, `jobs`, `launch` | Local JSON API, page, background sync, trends and tree, desktop launcher | names, saves, follows, through `store` |

`topics` does no I/O, so it can be tested with thousands of random operations.

## A paper's path

```mermaid
sequenceDiagram
  participant X as arXiv
  participant S as sync
  participant DB as SQLite
  S->>X: entries since the cursor
  S->>DB: save page (one transaction)
  S->>S: embed title and abstract
  S->>DB: save vectors
  S->>DB: placements and topic events (one transaction)
  S->>DB: mark the fetch as placed
```

If the process dies, the next run first places what was already fetched, then fetches more. A file lock allows one sync at
a time. Sync never writes topic names or saved papers.

The last step matters. Without that marker the data stayed valid, but a sync that was killed and run again could end with a
different map. Killing it on purpose showed this.

## The topic map

A fixed **budget** of 150 topics, grouped into 15 areas.

1. **Start:** k-means over the first 12 weeks.
2. **Place:** a new paper joins the nearest topic.
3. **Tidy weekly:** move each paper to its nearest topic once.
4. **Rebalance weekly:** split the topic that gains most and merge the two that lose least, only if the gain is more than 1.5 times the loss.
5. **Clean up:** dissolve topics under 8 papers.

The budget, the factor 1.5 and the 8 papers are defaults, not optimal values. Budgets from 120 to 250 and factors from 1.0
to 3.0 gave similar maps.

| Change | Who keeps the ID and name |
|---|---|
| Split | The larger part |
| Merge | The larger topic |
| Dissolve | Nobody; the event records where most papers went |
| Drift | The ID stays and the topic is flagged |

The map is not the paper's tree. With the tree's size limit the number of topics grew without end, and many splits were no
better than cutting one blob in half. Plain online k-means is more stable than this map, but when a new field arrives it
builds giant catch-all topics.

## Ask: the paper's method inside the app

[MCHRAG](https://arxiv.org/abs/2612.25238) finds passages with a tree of centroids and lets a language model answer from them. `tree`
implements its two algorithms and its search; Ask runs them over your papers.

```mermaid
sequenceDiagram
  participant P as page
  participant W as web
  participant T as tree (in memory)
  participant M as local model
  P->>W: question
  W->>T: route the question to a few leaves
  T-->>W: candidate papers
  W->>W: score them exactly, keep the best 5
  W-->>P: the papers, at once
  W->>M: question and abstracts (loopback only)
  M-->>W: answer with [n] citations
  W-->>P: answer, unknown citation numbers removed
```

| Decision | Why |
|---|---|
| The tree lives in memory and is rebuilt after a restart | It is derived from stored vectors, so it needs no schema and no migration |
| New papers are inserted (the paper's Algorithm 2); changed or removed ones cause a rebuild | The paper has no deletion. Until the tree covers exactly the current papers, exact search answers and the page says so |
| Every tree answer is compared with exact search | The page shows how many papers the tree missed. At this size exact search is also faster; the tree is there to use and examine the method |
| The model runs in its own process, reached over `127.0.0.1` | A crash of the model or the graphics driver does not take the app down. No new Python dependency |
| No lock is held while the model writes | An answer takes tens of seconds; the rest of the app keeps working. One answer at a time |
| Five papers, a few sentences | Reading and writing speed on a laptop decide the waiting time |

Where the paper leaves something open, `radar/tree.py` marks the choice `Not in the paper`. The main ones:
Algorithm 1 needs a minimum leaf size to work at all, upper layers are not gated, and the paper gives no value for the beam,
the tolerance or the bucket sizes. Its Figure 2 also shows duplicate rejection, replacement of stale chunks and an
entropy monitor that the text never defines; those are not implemented.

## Storage

One SQLite file: papers with vectors, topics, and an append-only history (`revision`, `placement`, `topic_event`,
`topic_history`). Anything that can be recomputed (trends, feed, centroids) is not stored. History is stored
because it cannot be recomputed. Every map change, rename and unfollow takes a revision number in the same
transaction, so history is one ordered list.

## Analysis

| Item | Rule |
|---|---|
| Growing topics | Share of the last 4 weeks against the previous 8; binomial test, 10% false discovery rate, growth above 25% |
| Emerging phrases | Last 4 weeks against all earlier; 1% false discovery rate, at least doubled, at least 8 papers, in 3+ titles, coherent subject |
| Feed | Equal blend of mean similarity to saved papers and a ridge classifier that tells them from all papers; the nearest saved paper is shown as the reason. The topic map is not used: a topic boost did not help |
| Search | BM25 and cosine, fused by reciprocal rank |
| Related | Cosine only: keywords made this task worse |

Both trend rules need 12 weeks of data and say "not enough data" otherwise.

## Web app

A standard-library HTTP server and one HTML file, with no build step and no JavaScript libraries. Sync runs as a
subprocess, so a page reload or a closed window does not stop it. Trends and the tree are computed in threads of their own.

The server listens on 127.0.0.1 and answers only requests that name it as the host. Writes must be JSON of at most 4 KB
from the same origin. Paper text is untrusted: it is put on the page as text, and the content policy allows only the page's
own two inline blocks.

## Implementation notes

| Choice | Why |
|---|---|
| The map depends only on the vectors, the membership, the topics' first centres, the next topic id and the budget. Centroid sums are fixed-point integers, ties go to the lowest id, and no rule reads a clock | A map loaded from the database behaves exactly like one that never stopped, so a killed sync ends where a clean one does |
| The embedding model reads one text per run | Its int8 quantisation scales over the whole batch, so a text gets a slightly different vector in a batch (cosine 0.997). One at a time is about 30% slower, but a resumed sync gives the same vectors |
| The database remembers which embedding model it was built with | Vectors of two models cannot be compared, so sync and search refuse another one |
| Each sync starts 7 days before the newest update it has seen | arXiv announces some papers days after their timestamp |
| A changed title or abstract clears the paper's vector | The paper is embedded and placed again, like a new one |
| Only the words of a search reach FTS5, each in quotes | No input can be query syntax |
| Trends use only dates that all followed categories cover | Otherwise a newly followed category looks like growth |
| The false discovery correction runs over all topics and all phrases in at least 8 papers, before the other filters | Filtering first would make the correction too weak |
| Sync progress is read from the database | It survives a reload and a restart, and shows a sync started in a terminal |
| Status requests have their own connection | They never wait for the map to load |
| `llama-server` runs with `-ub 128` | The Intel graphics driver resets when one piece of work takes too long. Smaller pieces were as fast |
| Ask uses Qwen3.5-4B, the benchmark Qwen3-4B | On six questions over real papers Qwen3.5-4B misread one paper; Qwen3-4B misread three in one answer and cited none in another. The benchmark stays with the paper's model family |

## Known limits

- A paper announced more than 7 days after its `updated` time is missed.
- The budget cannot be changed after the database is created.
- All vectors are held in memory; search median is about 0.4 s at 100,000 papers. Every change to the database makes the
  next search read them again (0.5 to 0.7 s at that size).
- The file lock uses `fcntl`, so Linux and macOS only.
- Ask: a small model can state something its cited paper does not say. The app removes citation numbers that do not
  exist; it cannot check whether a citation supports the sentence.
- Ask reads titles and abstracts, not full papers.
- Some topic names are weak. Topics are a way to browse, not the truth.
