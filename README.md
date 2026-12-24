<p align="center"><img src="assets/icon.svg" width="72" height="72" alt=""></p>
<h1 align="center">Research Radar</h1>
<p align="center">A local arXiv reader: topics that grow with the literature, trends, a personal feed and search.</p>
<p align="center">
<a href="https://github.com/sahilahmed21/mchrag/actions/workflows/ci.yml"><img src="https://github.com/sahilahmed21/mchrag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<img src="https://img.shields.io/badge/python-3.12+-blue" alt="Python 3.12+">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
</p>

![The Today view: recent papers close to the ones you saved](docs/screenshots/today.png)

Research Radar follows the arXiv categories you choose. It sorts new papers into topics, shows what is growing, and ranks
recent papers by how close they are to the ones you saved. It runs on your computer as one Python app with one SQLite file.
There is no account, no paid API and no LLM.

It started with a paper. [MCHRAG](https://arxiv.org/abs/2612.25238) proposes a tree index over text embeddings, and I tested it
before building on it. As a vector index it needed several times more comparisons than HNSW,
which the paper does not claim to beat, so the app does not use it as one. What I kept is the idea of a grouping that can
grow without being rebuilt. The app is inspired by the paper and is not an implementation of it.

![Share of the corpus compared per query: HNSW against the tree](docs/figures/index-cost.svg)

## What it does

| View | What you get |
|---|---|
| **Today** | Recent papers close to what you saved, growing topics, emerging phrases, new papers by topic, splits and merges |
| **Topics** | A two-level map (areas, topics) with history, nearby topics and renaming |
| **Search** | Keyword (FTS5) and vector search fused by reciprocal rank; related papers by vector |
| **Saved** | Your reading list, which also drives the feed |
| **Sources** | Follow arXiv categories, sync with live progress, check the database |

<table>
<tr><td><img src="docs/screenshots/topics.png" alt="Topic map"></td><td><img src="docs/screenshots/topic.png" alt="One topic"></td></tr>
<tr><td><img src="docs/screenshots/search.png" alt="Search"></td><td><img src="docs/screenshots/today-dark.png" alt="Dark mode"></td></tr>
</table>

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
```

Three runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. Details and the reasoning behind each choice:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

| What | Result |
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

## Limitations

- The topic map does not use the paper's three centroids, radius gate, LSH split or tree search. They did not help there.
- The topic map does not find new ideas by itself: none of 30 planted concepts got a topic of its own. A phrase test found
  all 30, so that is what the app uses.
- The map is partly arbitrary. Maps built in different orders agree about as much as k-means runs with different seeds.
- The feed has only been tested with authors in place of readers, nobody has judged yet whether the emerging phrases are
  useful, and there is no long-term user study.

Tables and commands to reproduce them: [docs/EVALUATION.md](docs/EVALUATION.md).
Related tools and papers: [research/LANDSCAPE.md](research/LANDSCAPE.md). The longer write-up: [What survives in MCHRAG?](docs/ARTICLE.md)

## Quick start

Needs Linux or macOS and Python 3.12+.

```sh
git clone https://github.com/sahilahmed21/mchrag.git && cd mchrag
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
radar model          # downloads the small embedding model once
radar app            # opens the app; pick categories under Sources, press Sync now
```

The first sync of six busy categories over 90 days takes about an hour on a laptop CPU. One small category takes
minutes. `radar install` adds a desktop launcher on Linux. All commands: [USAGE.md](USAGE.md).

## Repository

```
radar/        the application: topic map, storage, sync, search, trends, web app
tests/        unit and endpoint tests; no network, no datasets
acceptance/   slower checks: crashes, search quality, trends, feed (some need research datasets)
docs/         architecture, evaluation, article, figures
research/     the experiments and raw results behind the decisions
```

```sh
pip install -e ".[dev]" && pytest -q
```

## Security and privacy

The server binds to `127.0.0.1` only, checks the `Host` and `Origin` headers, accepts JSON-only writes and renders
paper text as text, never as HTML. Outbound traffic goes to arXiv, plus the one-time model download from Hugging
Face. There is no telemetry.

## License

[MIT](LICENSE). Paper metadata comes from the arXiv API. Thank you to arXiv for use of its open access
interoperability.
