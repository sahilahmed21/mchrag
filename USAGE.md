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

## Open it as an app

```sh
.venv/bin/python -m radar install     # once: adds "Research radar" to the application menu (Linux)
.venv/bin/python -m radar app         # or open it from here
```

`app` starts the server if it is not running and opens a window (Chrome or Chromium if installed, else your
browser). Closing the window leaves the server running. It listens on 127.0.0.1 only and logs to
`radar.db.serve.log`. After updating the code, stop the old server (`pkill -f "radar .* serve"`). If you move
the repository, run `install` again.

## Every day

Open the app. Everything below is done inside it.

- **Sources**: follow or remove categories, **Sync now** with progress, last result, database check. A new
  install starts here: pick categories, then sync (the first sync of six categories takes about 40 minutes).
  A sync started here keeps running if you close the window; its output is in `radar.db.sync.log`. Removing a
  category deletes the papers no other followed category holds, after you confirm, and is refused during a sync.
- **Today**: papers close to what you saved, growing topics, emerging phrases, new papers by topic, topic
  changes, **Mark all as seen**. Trends say "Computing" for a while after the data changes.
- **Topics**: areas, then topics. A topic page has its papers, rename (leave empty for the automatic name),
  history, nearby topics and papers from other topics that sit close to it.
- **Search** (press `/`), **Saved**, and on every paper **Save**, **Related** and **arXiv**.

To sync by itself every morning, add this with `crontab -e`:

```
30 7 * * * cd /path/to/mchrag && .venv/bin/python -m radar sync >> sync.log 2>&1
```

Without the app window, `python -m radar serve` and http://127.0.0.1:8765/ still work.

## Other commands

```sh
.venv/bin/python -m radar follow cs.LG --since 30d
.venv/bin/python -m radar sync
.venv/bin/python -m radar unfollow cs.SE         # deletes that category's papers
.venv/bin/python -m radar check                  # verifies the database
.venv/bin/python -m radar serve --port 9000
```

The database is `radar.db` in this folder (about 180 MB at 30,000 papers); use `--db PATH` or `$RADAR_DB` to
put it elsewhere. Copy the file while nothing is running to back it up.
