# Using the research radar

Runs on this machine only. No accounts, no paid API. Needs Linux or macOS, Python 3.12 and `uv`.

## Setup (once)

```sh
cd mchrag    # the repository folder
uv venv --python 3.12 .venv                      # skip if .venv exists
uv pip install --python .venv/bin/python numpy onnxruntime tokenizers
.venv/bin/python -m radar model                  # downloads the model only if it is absent

for c in cs.IR cs.AI cs.CL cs.DB cs.DC cs.SE; do
  .venv/bin/python -m radar follow "$c" --since 90d
done
.venv/bin/python -m radar sync                   # first run: about 40 minutes, see below
```

The first sync of those six categories fetches about 35,000 entries (72 requests, 3 seconds apart; a few
minutes), then embeds each paper once (25 to 35 minutes on this laptop), then builds the map (about a minute).
It is safe to stop with Ctrl-C and run again: it continues where it was. Fewer categories take less time.

## Every day

```sh
cd mchrag    # the repository folder
.venv/bin/python -m radar sync                   # a few minutes
.venv/bin/python -m radar serve                  # then open http://127.0.0.1:8765/ ; Ctrl-C stops
```

`sync` can run while `serve` is running. Pages are slower (1 to 2 seconds) while it does.

On the page:

- **New**: new papers per topic since you last pressed **Mark all as seen**, and splits, merges, dissolved and
  drifted topics. After the first sync every paper is new: press the button once.
- **Map**: areas, then topics, then papers. Topics are a grouping to browse by, not the truth.
- A topic page: rename it (leave the box empty to get the automatic name back), its papers, papers from other
  topics that sit close to it, and where it came from.
- **Search** (up to 500 characters), **Related papers** and **Save** on every paper. **Saved** lists them.

To run the sync by itself every morning, add this with `crontab -e`:

```
30 7 * * * cd /path/to/mchrag && .venv/bin/python -m radar sync >> sync.log 2>&1
```

## Other commands

```sh
.venv/bin/python -m radar unfollow cs.SE         # deletes that category's papers
.venv/bin/python -m radar check                  # verifies the database
.venv/bin/python -m radar serve --port 9000
```

The database is `radar.db` in this folder (about 180 MB at 30,000 papers); use `--db PATH` or `$RADAR_DB` to
put it elsewhere. Copy the file while nothing is running to back it up.
