"""bge vectors for the 20-full-week set, saved to research/data/arxiv/dense_bge.npy (gitignored).
Reuses vectors from a local radar.db when title and abstract are identical. Run from the repo root."""
import json, sqlite3, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from radar.embed import Embedder

D = ROOT / "research/data/arxiv"
papers, ids = json.load(open(D / "dense.json")), json.load(open(D / "dense_ids.json"))
have = {}
if (ROOT / "radar.db").exists():
    for t, a, v in sqlite3.connect(f"file:{ROOT}/radar.db?mode=ro", uri=True).execute(
            "select title, abstract, embedding from paper where embedding is not null"):
        have[(t, a)] = np.frombuffer(v, np.float32)
out = np.zeros((len(ids), 384), np.float32)
todo = []
for i, k in enumerate(ids):
    p = papers[k]
    key = (p["title"], p["abs"])
    if key in have: out[i] = have[key]
    else: todo.append(i)
print(f"{len(ids)} papers, {len(ids) - len(todo)} reused, {len(todo)} to embed", flush=True)
embed = Embedder()
for n in range(0, len(todo), 500):
    part = todo[n:n + 500]
    out[part] = embed([f"{papers[ids[i]]['title']}\n{papers[ids[i]]['abs']}" for i in part])
    print(n + len(part), flush=True)
np.save(D / "dense_bge.npy", out)
print("saved")
