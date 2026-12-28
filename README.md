<p align="center"><img src="assets/icon.svg" width="72" height="72" alt=""></p>
<h1 align="center">Research Radar</h1>
<p align="center">A local arXiv reader: topics that grow with the literature, trends, a personal feed, search,<br>
and answers with citations from a language model on your own computer.</p>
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

Research Radar follows the arXiv categories you choose. It sorts new papers into topics, shows what is growing, and ranks
recent papers by how close they are to the ones you saved. It runs on your computer as one Python app with one SQLite file.
There is no account, no paid API and no telemetry.

It started with a paper. [MCHRAG](https://arxiv.org/abs/2612.25238) proposes a tree index for question answering that can
grow without being rebuilt, and I wanted to know whether that was good enough to build on. So the repository also has my
implementation of the paper and a [comparison with exact search](#the-paper) on four of its question sets.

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

## The paper

MCHRAG reports 10 to 22 points more accuracy than flat vector search. I found no official code, so this repository has its own
implementation: the tree, the routing, the insertion and the answers. The comparison with exact search uses the same reader,
the same embeddings and the same number of passages on both sides.

![Accuracy gained over flat vector search: 10 to 22 points in the paper, nothing beyond chance here](docs/figures/answers.svg)

The answers were equally good, within chance. Out of 1,000 questions, only the tree was right on 2 and only exact search on
7 (HotpotQA); on QuALITY it was 7 and 5. On PopQA and MuSiQue both found the same passages, so the answers could not differ.
For 87 to 100% of the questions the tree returns the same 8 passages as exact search, which leaves little room for better
answers.

The claim about growth held up. A tree extended piece by piece finds as much as a rebuilt one, within 0.4 points. The topic
map in the app builds on that idea.

My reader and embedding model are smaller than the paper's, and I had to pick the settings it leaves out. The method and all
tables are in [docs/EVALUATION.md](docs/EVALUATION.md); [What survives in MCHRAG?](docs/ARTICLE.md) is the longer write-up.
In the app, **Ask** can use either method and shows how many papers each one compared.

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

Three runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the
parts and the reasons for them.

## Results

| What | Result |
|---|---|
| Topic map | keeps similar papers together 97.9% as well as batch k-means, on 19,561 papers |
| Crashes | 100 `kill -9` during syncs, in 83 trials; all 83 ended with the same map as an uninterrupted run |
| Map history | 10,000 random operations; replaying the history always gives the current map |
| Search quality | nDCG@10 of 0.729 on SciFact and 0.363 on NFCorpus |
| Search speed | median under 0.4 s at 100,000 papers on a laptop CPU |
| Trends on shuffled dates | 0.03 topics and 0.00 phrases flagged per check |
| Flags 4 weeks later | 76% of flagged topics still up, against 15% of the others; 90% of phrases against 16% |
| Feed against newest-first | AUC 0.768 against 0.474; 19% of the target papers in the top 1% against 0.7% (authors stand in for readers) |
| First sync | 25,261 papers from six categories in about an hour |

![Quality against stability for five clustering methods](docs/figures/clustering.svg)

![Flags on real and shuffled dates](docs/figures/trends.svg)

## Limitations

- At the widths that match the paper, the tree was not faster than exact search on up to 67,000 passages. As a plain vector
  index it needed several times more comparisons than HNSW, which the paper does not claim to beat.
- The topic map does not use the paper's three centroids, radius gate, LSH split or tree search. They did not help there.
- The topic map does not find new ideas by itself: none of 30 planted concepts got a topic of its own. A phrase test found
  all 30, so that is what the app uses.
- The map is partly arbitrary. Maps built in different orders agree about as much as k-means runs with different seeds.
- The feed has only been tested with authors in place of readers, nobody has judged yet whether the emerging phrases are
  useful, and there is no long-term user study.

Tables and commands to reproduce them: [docs/EVALUATION.md](docs/EVALUATION.md). Related tools and papers:
[research/LANDSCAPE.md](research/LANDSCAPE.md).

## Repository

```
radar/        the application: topic map, storage, sync, search, trends, routing tree, Ask, web app
bench/        the paper's question sets: retrieval and answers, tree against exact search
tests/        unit and endpoint tests; no network, no datasets, no model
acceptance/   slower checks: crashes, search quality, trends, feed (some need research datasets)
docs/         architecture, evaluation, article, figures
research/     the experiments and raw results behind the decisions
```

To work on it, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Security and privacy

The server binds to `127.0.0.1` only, checks the `Host` and `Origin` headers, accepts JSON-only writes and renders
paper text as text, never as HTML. Outbound traffic goes to arXiv, plus one-time downloads from Hugging Face (models) and
GitHub (llama.cpp), each checked against a pinned SHA-256. Questions and papers go to the language model over `127.0.0.1`
only; any other address is refused. There is no telemetry.

## License

[MIT](LICENSE). Paper metadata comes from the arXiv API. Thank you to arXiv for use of its open access
interoperability.
