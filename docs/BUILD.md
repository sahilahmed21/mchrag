# Build brief (read first; binding for every stage)

Spec: `research/ARCHITECTURE.md` (authority). Prototypes to learn from: `research/iteration-3/` (`map3.py` = topic map, `sync.py` = sync protocol, `ret.py` = search).

## Constraints
- Zero paid APIs, no generative LLM, no server dependencies.
- Runtime deps only `numpy`, `onnxruntime`, `tokenizers` + stdlib (incl. sqlite3 FTS5). `pytest` for tests only. Use `.venv/` (Python 3.12, `uv pip`).
- Package `radar/` at repo root, tests in `tests/`, gate scripts in `gates/`. Smallest code that meets the spec. No features from later stages.
- Do NOT edit or delete anything in `research/`. Do NOT run git commit/add/reset.
- Data: `research/data/` (gitignored): `arxiv/` (six.json, six_bge.npy, six_ids.json, ...), `models/bge/{int8.onnx,tokenizer.json}`, `beir/`, `retrieval/`. Unit tests must pass without it; gate scripts may use it.
- arXiv: max 1 request per 3 s, one connection. Tests never hit the network.
- Laptop is slow and shared: aim for tests/gates that run in about a minute; set `OMP_NUM_THREADS` when parallel.
- Hooks may block a first Bash/Write call asking for facts; state them and retry.

## Gates
Never weaken a threshold, edit a test to pass, or report a number you did not see. If a gate fails and you cannot fix it honestly, report BLOCKED with the numbers.

## Handoff (every stage)
Append to `docs/DECISIONS.md`: what was built, public interfaces (signatures), key decisions and why, deviations from the spec, gate command + exact output, known limits.
Write no subagents. Final reply: status (DONE/BLOCKED), gate numbers, concerns; under 200 words.
