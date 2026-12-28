# Using Research Radar

Runs on this machine only. No accounts, no paid API. Needs Linux or macOS and Python 3.12 to 3.14 (`onnxruntime` has no
packages for 3.15 yet).

## Setup (once)

```sh
git clone https://github.com/sahilahmed21/mchrag.git && cd mchrag
python3 -m venv .venv && . .venv/bin/activate    # activate it in every new terminal
pip install -e .
radar model                                      # downloads the embedding model only if it is absent

for c in cs.IR cs.AI cs.CL cs.DB cs.DC cs.SE; do
  radar follow "$c" --since 90d
done
radar sync                                       # first run: about an hour, see below
```

The first sync of those six categories stored 25,261 papers in about an hour on the laptop this was written on. It
fetches them (one request every 3 seconds), embeds each paper once and builds the map. It is safe to stop with Ctrl-C and
run again: it continues where it was. Fewer categories take less time.

## Open it as an app

```sh
radar install     # once: adds "Research radar" to the application menu (Linux)
radar app         # or open it from here
```

`app` starts the server if it is not running and opens a window (Chrome or Chromium if installed, else your
browser). Closing the window leaves the server running. It listens on 127.0.0.1 only and logs to
`radar.db.serve.log`. After updating the code, stop the old server (`pkill -f "radar .* serve"`). If you move
the repository, run `install` again.

## Every day

Open the app. Everything below is done inside it.

- **Sources**: follow or remove categories, **Sync now** with progress, last result, database check. A new
  install starts here: pick categories, then sync (the first sync of six categories takes about an hour).
  A sync started here keeps running if you close the window; its output is in `radar.db.sync.log`. Removing a
  category deletes the papers no other followed category holds, after you confirm, and is refused during a sync.
- **Today**: papers close to what you saved, growing topics, emerging phrases, new papers by topic, topic
  changes, **Mark all as seen**. Trends say "Computing" for a while after the data changes.
- **Topics**: areas, then topics. A topic page has its papers, rename (leave empty for the automatic name),
  history, nearby topics and papers from other topics that sit close to it.
- **Search** (press `/`), **Saved**, and on every paper **Save**, **Related** and **arXiv**.
- **Ask**: a question about your papers, answered by a language model on this computer. See below.

To sync by itself every morning, add this with `crontab -e`:

```
30 7 * * * cd /path/to/mchrag && .venv/bin/radar sync >> sync.log 2>&1
```

Without the app window, `radar serve` and http://127.0.0.1:8765/ still work.

## Ask

```sh
radar llm        # first time: downloads llama.cpp (30 MB) and Qwen3.5-4B (3 GB); Ctrl-C stops it
```

Leave it running and open **Ask**. The papers appear within a second or two; the answer took 35 to 51 seconds on the
laptop this was written on (Intel graphics, power-saver mode, other programs running), and two minutes when that
laptop was very busy. It needs about 4 GB of free memory. Everything else works without it.

- **Routing tree (MCHRAG)** finds the papers the way the paper does; **Exact search** compares your question with every
  paper. The note under an answer says how much each compared and how many of the chosen papers exact search shares.
- The tree is built when you first open Ask after a start: about a minute and a half for 25,000 papers. After a sync it
  has to catch up. While it does not cover all your papers, exact search answers and the page says so.
- The model is small and can misread a paper. Check the papers it cites.
- It uses the graphics chip through Vulkan where there is one. If answers start failing, restart the command.
- On macOS, or to use your own build, install llama.cpp first; `$RADAR_LLAMA_SERVER` names a specific `llama-server`.
  `$RADAR_LLM_DIR` moves the model, `$RADAR_LLM_URL` points the app at another port (this computer only).

## Other commands

```sh
radar follow cs.LG --since 30d
radar sync
radar unfollow cs.SE         # deletes that category's papers
radar check                  # verifies the database
radar serve --port 9000
```

The database is `radar.db` in this folder (about 180 MB at 30,000 papers); use `--db PATH` or `$RADAR_DB` to
put it elsewhere. Copy the file while nothing is running to back it up.
