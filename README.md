<p align="center"><img src="assets/icon.svg" width="72" height="72" alt=""></p>
<h1 align="center">Research Radar</h1>
<p align="center">A local-first arXiv reader: a topic map that grows with the literature, trend detection, a personal feed,<br>
hybrid search, and cited answers from a language model on your own computer.</p>
<p align="center">
<a href="https://github.com/sahilahmed21/mchrag/actions/workflows/ci.yml"><img src="https://github.com/sahilahmed21/mchrag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<img src="https://img.shields.io/badge/python-3.12%E2%80%933.14-blue" alt="Python 3.12 to 3.14">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
<a href="https://arxiv.org/abs/2612.25238"><img src="https://img.shields.io/badge/arXiv-2612.25238-b31b1b" alt="The paper: arXiv 2612.25238"></a>
</p>
<p align="center">
<a href="USAGE.md">Usage</a> · <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="docs/EVALUATION.md">Evaluation</a> · <a href="docs/ARTICLE.md">Article</a> · <a href="research/LANDSCAPE.md">Related work</a>
</p>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/today-dark.png">
<img src="docs/screenshots/today.png" alt="The Today view: recent papers close to the ones you saved">
</picture>

- **It stays on your computer.** No paid API, no account, no telemetry. One Python app, one SQLite file, three runtime
  dependencies.
- **It is hard to break.** I killed its sync with `kill -9` 100 times. All 83 trials ended with the same map as a run left
  alone.
- **It is measured.** Each feature was tested against a baseline, the trend detectors on shuffled dates too.
  [What did not work](#what-did-not-work-and-what-is-not-yet-known) is written down as well.
- **It puts a paper to the test.** It contains an implementation of MCHRAG and a like-for-like
  [comparison with exact search](#does-the-paper-hold-up) on the paper's own question sets.

## What it does

| View | What you get |
|---|---|
| **Today** | Recent papers close to what you saved, growing topics, emerging phrases, new papers by topic, splits and merges |
| **Topics** | A two-level map (areas, topics) with history, nearby topics and renaming |
| **Search** | Keyword (FTS5) and vector search fused by reciprocal rank; related papers by vector |
| **Ask** | A question answered from five papers, found by the MCHRAG tree or by exact search and written by a local model, with citations to check |
| **Saved** | Your reading list, which also drives the feed |
| **Sources** | Follow arXiv categories, sync with live progress, check the database |

<table>
<tr><td><img src="docs/screenshots/ask.png" alt="Ask: an answer with citations, above the papers it read"></td><td><img src="docs/screenshots/topics.png" alt="Topic map"></td></tr>
<tr><td><img src="docs/screenshots/topic.png" alt="One topic"></td><td><img src="docs/screenshots/search.png" alt="Search"></td></tr>
<tr><td><img src="docs/screenshots/sources.png" alt="Sources: followed categories and sync"></td><td><img src="docs/screenshots/today-dark.png" alt="Dark mode"></td></tr>
</table>

## Quick start

Needs Linux or macOS and Python 3.12 to 3.14 (`onnxruntime` has no packages for 3.15 yet).

```sh
git clone https://github.com/sahilahmed21/mchrag.git && cd mchrag
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
radar model          # downloads the small embedding model once
radar app            # opens the app; pick categories under Sources, press Sync now
radar llm            # optional, for Ask: fetches a 3 GB model once and runs it; leave it open
```

The first sync of six busy categories over 90 days takes about an hour on a laptop CPU. One small category takes
minutes. On macOS, Ask needs [llama.cpp](https://github.com/ggml-org/llama.cpp) installed first. All commands:
[USAGE.md](USAGE.md).

## Does the paper hold up?

[MCHRAG](https://arxiv.org/abs/2612.25238) answers questions from documents through a tree of text embeddings that can grow
without being rebuilt. The paper reports 10 to 22 points more accuracy than flat vector search. I found no official code,
so I implemented it: the tree, the routing, the insertion and the answers. Then I compared it with exact search on four of
the paper's question sets, with the same reader, the same embeddings and the same number of passages.

![Accuracy gained over flat vector search: 10 to 22 points in the paper, nothing beyond chance here](docs/figures/answers.svg)

- **The answers are no better.** Of 1,000 questions, right only with the tree / only with exact search: HotpotQA 2 / 7,
  QuALITY 7 / 5, both within chance. On PopQA and MuSiQue the passages were the same, so the answers were too.
- **The reason is simple.** The tree finds the same 8 passages as exact search for 87 to 100% of questions. Such an index
  cannot answer much better by itself.
- **Growth holds up.** A tree extended piece by piece finds as much as a rebuilt one, within 0.4 points. The topic map is
  built on that idea.
- **Limits.** My reader and embedding model are smaller than the paper's, and I chose the settings it does not give.

The tree runs in the app: **Ask** answers through it or through exact search, and shows how much each compared. Tables and
method: [docs/EVALUATION.md](docs/EVALUATION.md), section 1. The longer story:
[What survives in MCHRAG?](docs/ARTICLE.md)

## Architecture

```mermaid
flowchart LR
  A[arXiv API] -->|1 request / 3 s| F
  subgraph S[sync process]
    direction LR
    F[fetch] --> E[embed<br/>bge-small ONNX] --> P[place on topic map]
  end
  S -->|atomic batches| DB[(SQLite + FTS5<br/>papers, vectors,<br/>topics, history)]
  DB --> R[read-only analysis<br/>search, trends, feed]
  R --> W[web app<br/>127.0.0.1]
  W -->|follow, save, rename| DB
  DB --> T[routing tree<br/>MCHRAG, in memory]
  T --> W
  W <-->|optional, loopback only| M[local language model<br/>llama.cpp]
```

Three runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. Details and the reasoning behind each choice:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Measured, not assumed

| Claim | Result |
|---|---|
| Topic map keeps similar papers together | 97.9% of batch k-means (built code, 19,561 papers) |
| Survives crashes | 100 `kill -9` in 83 trials; all 83 identical to a clean run |
| Map invariants | 10,000 random operations; replaying the history equals the live map |
| Search quality (nDCG@10, hybrid) | 0.729 SciFact, 0.363 NFCorpus |
| Search latency at 100,000 papers | median under 0.4 s on a laptop CPU |
| Trend detector false alarms | 0.03 topics and 0.00 phrases per check on shuffled dates |
| Feed against newest-first | AUC 0.768 against 0.474; 19% of targets in the top 1% against 0.7% (offline proxy) |
| Flags still up 4 weeks later | 76% of flagged topics against 15% of the rest; 90% of phrases against 16% |
| Real run | 25,261 papers from six categories synced in about an hour |

![Quality against stability for five clustering methods](docs/figures/clustering.svg)

![Flags on real and shuffled dates](docs/figures/trends.svg)

### What did not work, and what is not yet known

- At the widths that match the paper, its tree was not faster than exact search, up to 67,000 passages. As a plain vector
  index it needed several times more comparisons than HNSW. (The paper does not claim to beat HNSW.)
- For the topic map, the paper's three centroids, radius gate, LSH split and tree search were all removed after tests. All
  but the LSH split live on in Ask.
- The topic map does **not** discover new ideas: it gave 0 of 30 planted concepts their own topic. A phrase test found 30
  of 30, so detection uses phrases.
- An early claim that free search beats paid search was **withdrawn** under equal conditions.
- The topic map is partly arbitrary: maps built in different orders agree about as much as k-means runs with different
  seeds.
- **Open:** the feed has only been tested with authors as stand-in readers; nobody has yet judged whether the emerging
  phrases are useful; there is no long-term user study.

Method, tables and reproduction commands: [docs/EVALUATION.md](docs/EVALUATION.md). Related work and rivals:
[research/LANDSCAPE.md](research/LANDSCAPE.md).

## Repository

```
radar/        the application: topic map, storage, sync, search, trends, routing tree, Ask, web app
bench/        the paper's question sets: retrieval and answers, tree against exact search
tests/        unit and endpoint tests; no network, no datasets, no model
gates/        acceptance gates for each build stage (some need research datasets)
docs/         architecture, evaluation, article, figures, development log
research/     the experiments and raw results behind the decisions, negative ones included
```

Checks and ground rules: [CONTRIBUTING.md](CONTRIBUTING.md).

## Security and privacy

The server binds to `127.0.0.1` only, checks the `Host` and `Origin` headers, accepts JSON-only writes and renders
paper text as text, never as HTML. Outbound traffic goes to arXiv, plus one-time downloads from Hugging Face (models) and
GitHub (llama.cpp), each checked against a pinned SHA-256. Questions and papers go to the language model over `127.0.0.1`
only; any other address is refused. There is no telemetry.

## License

[MIT](LICENSE). Paper metadata comes from the arXiv API. Thank you to arXiv for use of its open access
interoperability.
