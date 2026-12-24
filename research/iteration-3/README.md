# Iteration 3 experiments

Research scripts, written to be run once. Conclusions are in [../ARCHITECTURE.md](../ARCHITECTURE.md); raw outputs are in `results/`.

`WORK` is a folder with `v3/` (these scripts), `d3/` (data), `exp/` (`../iteration-2/ox.py`) and `m/` (the two ONNX models). Data is not stored here: `fetch2y.py`, `dense.py` and `revs.py` download it from arXiv, and `axemb.py` embeds it.

| Question | Script | Result file |
|---|---|---|
| Clustering methods | `bench.py`, `par.sh`, `show.py`, `berfair.py`, `berfair2.py` | `bench*.jsonl`, `chance.txt` |
| Are size-based splits real? | `split.py` | `split.txt` |
| Arrival order | `order.py` | `order.txt` |
| Secondary topics | `second.py` | `second_six.txt` |
| Drift | `drift.py` | `drift_bge.txt` |
| Split and merge ablation | `shift.py` | `shift_*.txt` |
| Trends | `trend.py`, `trend2.py` | `trend_thin_150.txt`, `trend2_150.txt` |
| Emergence | `emerge.py`, `burst.py` (both negative), `terms.py`, `plant2.py` | `emerge_*`, `burst_*`, `terms_*`, `plant2_*` |
| Novelty (negative) | `novel.py` | `novel.txt` |
| Topic links, areas, deletion | `conn.py` | `conn.txt` |
| Revisions and duplicates | `misc.py` | `misc.txt` |
| Feed | `feed.py` | `feed_bge.txt` |
| Search | `ret.py` | `ret_*.txt` |
| Crash safety | `sync.py`, `synctest.sh`, `synccheck.py` | `sync_before_fix.txt`, `sync_after_fix.txt` (both failing), `sync_after_fix2.txt` |

`topic_check.html` is the outsider test: find the paper that does not belong. Open it in a browser. The answers are in its source.
