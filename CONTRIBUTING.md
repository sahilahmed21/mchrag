# Contributing

Issues and pull requests are welcome. For anything larger than a fix, open an issue first.

## Checks

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check
pytest -q                   # no network, no datasets, no model
python gates/stage4.py      # every endpoint, over a real port
```

CI runs the same on Linux, with the oldest and the newest supported Python. Pull requests are also tested on macOS.

`gates/` holds the acceptance test of each stage: 100 `kill -9` during a sync, search quality on BEIR, detectors on
shuffled dates and so on. Some need datasets that are not in the repository;
[docs/EVALUATION.md](docs/EVALUATION.md#reproducing) lists them. Run the gate of the part you changed.

## Ground rules

- No paid API and no hosted service. The only language model is the optional local one behind Ask, and everything else
  must work without it.
- Three runtime dependencies: `numpy`, `onnxruntime`, `tokenizers`. The standard library does the rest.
- arXiv allows one request every 3 seconds over one connection. Tests never use the network.
- Never weaken a threshold or edit a test to make it pass. Report the number you measured, also when it is bad.
- `research/` is a record of what was run. Add to it; do not edit or delete results.

## Where things are explained

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works, and why each part is the way it is.
- [docs/dev/DECISIONS.md](docs/dev/DECISIONS.md): the log of each stage, with interfaces, deviations, gate output and limits.
