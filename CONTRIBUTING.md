# Contributing

Issues and pull requests are welcome. For anything larger than a fix, please open an issue first.

## Setup and checks

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check
pytest -q                   # no network, no datasets, no model
python acceptance/web.py    # every endpoint, over a real port
```

CI runs the same on Linux, with the oldest and the newest supported Python. Pull requests are also tested on macOS.

`acceptance/` holds the slower checks: 100 `kill -9` during a sync, search quality on BEIR, trend detection on shuffled
dates and so on. Some need datasets that are not in the repository; [docs/EVALUATION.md](docs/EVALUATION.md#reproducing)
lists them. If you change a part that has one, please run it.

## Guidelines

- No paid API and no hosted service. The language model behind Ask is optional and local, and everything else has to work
  without it.
- Three runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. Please don't add one without a good reason.
- arXiv allows one request every 3 seconds over one connection. Tests never use the network.
- `research/` keeps the experiments as they were run. Add new ones instead of changing old results.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the parts fit together and why they are the way they are.
