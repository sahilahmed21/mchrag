# Architecture

How Research Radar works, and why each part is the way it is. The full design record, with every experiment, is
[research/ARCHITECTURE.md](../research/ARCHITECTURE.md).

## Goals and constraints

- Answer each morning: what is new, what is growing, what is suddenly being talked about, what is close to my interests.
- Cost nothing to run: no paid API, no LLM, no hosted server.
- Never silently lose user data (names, saved papers) and survive being killed at any moment.

## Components

| Module | Responsibility | Writes |
|---|---|---|
| `arxiv` | Fetch and parse metadata, rate limited | nothing |
| `embed` | Text to vectors with a local int8 ONNX model | nothing |
| `topics` | Place, tidy, split, merge; returns changes and events | nothing (pure logic) |
| `store` | All SQL and transactions | the database |
| `sync` | Runs fetch, embed, place as resumable steps | through `store` |
| `search` | FTS5 and vector search, rank fusion | nothing |
| `brief` | Growing topics, emerging phrases, feed | nothing |
| `web`, `jobs`, `launch` | Local JSON API, page, background sync, desktop launcher | names, saves, follows, through `store` |

Keeping `topics` free of I/O is what makes it testable with thousands of random operations.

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

If the process dies anywhere, the next run finishes the unplaced fetch first, then fetches. A file lock allows one
sync at a time. Sync never writes topic names or saved state.

An earlier protocol kept data valid but produced a different map after a crash. The fix was the explicit
"this fetch is placed" marker, found by killing the process on purpose.

## The topic map

A fixed **budget** of 150 topics, grouped into 15 areas.

1. **Start:** k-means over the first 12 weeks.
2. **Place:** a new paper joins the nearest topic.
3. **Tidy weekly:** move each paper to its nearest topic once.
4. **Rebalance weekly:** split the topic that gains most and merge the two that lose least, only if the gain is more than 1.5 times the loss.
5. **Clean up:** dissolve topics under 8 papers.

| Change | Who keeps the ID and name |
|---|---|
| Split | The larger part |
| Merge | The larger topic |
| Dissolve | Nobody; the event records where most papers went |
| Drift | The ID stays and the topic is flagged |

**Why not the paper's tree?** As a vector index it needed several times more comparisons than HNSW (a comparison the paper does not claim to win). As a map, its size
limit made topics grow without end, and many of its splits were no better than cutting one blob in half.

**Why not plain online k-means?** It is more stable, but when a new field arrives it builds giant catch-all topics.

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
subprocess so a page reload or closed window does not stop it. Trend computation runs off the request path.

## Known limits

- A paper announced more than 7 days after its `updated` time is missed.
- The budget cannot be changed after the database is created.
- All vectors are held in memory; search median is about 0.4 s at 100,000 papers.
- The file lock uses `fcntl`, so Linux and macOS only.
- Some topic names are weak. Topics are a way to browse, not the truth.
