"""The retrieval claims of MCHRAG (Table 1, Figures 5 and 6): the routing tree against exact search, same vectors.

python -m bench.retrieval <name> [--workers 4]   A stopped run continues where it was.
The beam is calibrated over BEAMS, then by doubling until the target share or a beam as large as the leaf count."""
import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # before numpy; workers inherit it

import argparse
import copy
import functools
import json
import multiprocessing
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from bench import data as qa
from bench.score import CLOSED, normalize
from radar.tree import Settings, Tree

RESULTS = Path(__file__).resolve().parent / "results"
RUNS = qa.OUT / "runs"
K = 8
BEAMS = [2 ** i for i in range(9)]
TARGETS = {"hotpotqa": 0.03, "popqa": 0.32, "musique": 0.21, "quality": 0.16}  # share scored, Figure 5a
MAIN = ("static", 3, True, 0, 100)    # (kind, prototypes, gate, planes, percent of the chunks)
GROWN = ("grow", 3, True, 0, 100)
STAGES = (50, 60, 70, 80, 90, 100)
JOBS = [MAIN, ("static", 3, False, 0, 100), ("static", 1, True, 0, 100), ("static", 1, False, 0, 100),
        GROWN, ("grow", 3, False, 0, 100), ("grow", 1, True, 0, 100), ("grow", 1, False, 0, 100),
        *(("rebuild", 3, True, 0, p) for p in STAGES[1:-1]),
        *(("static", 3, True, planes, 100) for planes in (1, 2, 4)),
        *(("cost", prototypes, gate, 0, 100) for prototypes in (3, 1) for gate in (True, False))]
TOPS = ("exact", "tree", "grown")
FOUND = 0.95    # share of exact search's top K found at which costs are compared, as in research/REPORT.md 4.1


def calibrated(curve, target):
    """The smallest beam whose share scored reaches `target`, or None."""
    return min((row["beam"] for row in curve if row["scored"] >= target), default=None)


def judge(data, name):
    """judge(top, exact): the measures of one top list a question against the exact one."""
    wanted = [[] if name == "quality" else [a for a in map(normalize, q["answers"]) if a and a not in CLOSED]
              for q in data.questions]
    said = functools.cache(lambda c: f" {normalize(data.chunks[c])} ")

    def measures(top, exact):
        rows = [[int(c) for c in row if c >= 0] for row in top]
        best = [[int(c) for c in row if c >= 0] for row in exact]
        hits = [any(f" {a} " in said(c) for c in row for a in answers)
                for row, answers in zip(rows, wanted) if answers]
        evidence = [len(set(q["evidence"]) & {data.titles[c] for c in row}) / len(set(q["evidence"]))
                    for row, q in zip(rows, data.questions) if q["evidence"]]
        return {"overlap": float(np.mean([len(set(r) & set(b)) / len(b) for r, b in zip(rows, best)])),
                "same": float(np.mean([r == b for r, b in zip(rows, best)])),
                "hit": float(np.mean(hits)) if hits else None,
                "evidence": float(np.mean(evidence)) if evidence else None}
    return measures


def enough(row):
    """Does this beam find FOUND of the exact top K? For a row that still has its lists."""
    return np.mean([len(set(t) & set(e)) for t, e in zip(row["top"].tolist(), row["exact"].tolist())]) >= FOUND * K


def measure(tree, V, Q, order, beams):
    """Top K of exact search and of the tree at each beam, over the chunks the tree holds: the first len(tree) arrivals.

    V: the vectors in arrival order. order: the chunk number of each arrival. Both sides rank the same scores, and
    equal scores go to the earlier arrival, so only the set of chunks reached differs.
    "scored" counts chunks and "centroids" those compared on the way down, both as a share of the chunks held.
    """
    n = len(tree)
    position = np.argsort(order)
    exact = np.full((len(Q), K), -1, np.int64)
    tops = [exact.copy() for _ in beams]
    reach = [0] * len(beams)       # chunks scored, summed over the questions
    visited = [0] * len(beams)     # centroids, the same way
    for i, q in enumerate(Q):
        scores = V[:n] @ q
        best = order[np.argsort(-scores, kind="stable")[:K]]
        exact[i, :len(best)] = best
        for j, beam in enumerate(beams):
            before = tree.compared
            reached = tree.route(q, beam)          # in arrival order
            visited[j] += tree.compared - before
            best = reached[np.argsort(-scores[position[reached]], kind="stable")[:K]]
            tops[j][i, :len(best)] = best
            reach[j] += len(reached)
    return {"exact": exact, "tops": tops, "scored": [r / (n * len(Q)) for r in reach],
            "centroids": [v / (n * len(Q)) for v in visited]}


def _rows(tree, beams):
    """One row of the beam curve for each beam."""
    V, Q, order = _shared
    got = measure(tree, V, Q, order, beams)
    return [{"beam": b, "scored": s, "centroids": c, "exact": got["exact"], "top": top}
            for b, s, c, top in zip(beams, got["scored"], got["centroids"], got["tops"])]


def _measured(tree, beam, row=None):
    """The row at `beam` with the shape of the tree; a row already on the curve is not measured again."""
    leaves = [len(leaf.members) for leaf in tree.leaves()]
    return {**(row or _rows(tree, [beam])[0]),
            "held": sum(leaves), "leaves": len(leaves), "one_chunk": sum(m == 1 for m in leaves) / len(leaves)}


def _fixed(settings):
    return replace(settings, gap=0, margin=0)


_shared = None      # (V, Q, order), set once in each worker


def _start(*shared):
    global _shared
    os.nice(10)
    _shared = shared


def work(task):
    """One tree built and measured. task: (job, beam, target); the main static tree has no beam yet and finds it."""
    (kind, prototypes, gate, planes, percent), beam, target = task
    V, Q, order = _shared
    started = time.monotonic()
    settings = Settings(prototypes=prototypes, gate=gate, planes=planes, **({"beam": beam} if beam else {}))

    def size(p):
        return round(len(V) * p / 100)

    def build(n):
        t = time.monotonic()
        tree = Tree.build(order[:n], V[:n], settings)
        return tree, time.monotonic() - t

    out = {}
    if kind == "cost":
        # "scored" counts chunks only, as Figure 5a does; the curve adds centroids, to compare trees at equal quality
        tree, out["build_seconds"] = build(len(V))
        out["leaves"] = len(tree.leaves())
        curve = _rows(tree, [2 ** i for i in range(beam.bit_length())])      # beam is a power of two
        found = next((i for i, row in enumerate(curve) if enough(row)), 0)
        if found:       # halve the gap below until the smallest beam that finds enough is known
            low, high = curve[found - 1]["beam"], curve[found]["beam"]
            while high - low > 1:
                curve += _rows(tree, [(low + high) // 2])
                low, high = (low, curve[-1]["beam"]) if enough(curve[-1]) else (curve[-1]["beam"], high)
        out["curve"] = sorted(curve, key=lambda row: row["beam"])

        def exact(q):
            np.argpartition(-(V @ q), K)[:K]

        out["ms"] = {}
        # one loop each: the tree's work would push the matrix of exact search out of the processor's cache
        for how, answer in (("exact", exact), ("tree", lambda q: tree.search(q, K))):
            spent = []
            for q in Q:
                t = time.perf_counter()
                answer(q)
                spent.append(1000 * (time.perf_counter() - t))
            out["ms"][how] = float(np.median(spent))
    elif kind == "grow":
        tree, out["build_seconds"] = build(size(50))
        other = copy.deepcopy(tree)
        other.settings = _fixed(settings)
        stages = STAGES if (prototypes, gate) == (3, True) else (50, 100)
        if len(stages) > 2:
            out["stages"] = [{"percent": 50, "build_seconds": out["build_seconds"], **_measured(tree, beam)}]
        for grown, percents in ((tree, stages), (other, (50, 100))):
            seconds = 0.0
            for low, high in zip(percents, percents[1:]):
                t = time.monotonic()
                for i in range(size(low), size(high)):
                    grown.insert(order[i], V[i])
                spent = time.monotonic() - t
                seconds += spent
                if grown is tree and len(stages) > 2:
                    out["stages"].append({"percent": high, "insert_seconds": spent, **_measured(tree, beam)})
            out["adaptive" if grown is tree else "fixed"] = {"insert_seconds": seconds, **_measured(grown, beam)}
    else:
        tree, out["build_seconds"] = build(size(percent))
        row = None
        if beam is None:
            curve = out["curve"] = _rows(tree, BEAMS)
            leaves = len(tree.leaves())
            while calibrated(curve, target) is None and curve[-1]["beam"] < leaves:
                curve += _rows(tree, [2 * curve[-1]["beam"]])
            found = calibrated(curve, target)
            out["target_reached"] = found is not None
            beam = out["beam"] = found or curve[-1]["beam"]
            row = next(r for r in curve if r["beam"] == beam)
            tree.settings = replace(settings, beam=beam)
        out["adaptive"] = _measured(tree, beam, row)
        if kind == "static" and not planes:
            tree.settings = _fixed(tree.settings)
            out["fixed"] = _measured(tree, beam)
    out["seconds"] = time.monotonic() - started
    return task[0], out


@contextmanager
def pool(workers, V, Q, order):
    """imap(function, tasks), results as they finish."""
    with multiprocessing.get_context("spawn").Pool(workers, _start, (V, Q, order)) as processes:
        yield processes.imap_unordered


def _write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name("tmp_" + path.name)
    write(part)
    part.replace(path)


def _judged(value, measures):
    """The worker's result with every top list replaced by what it scores."""
    if isinstance(value, list):
        return [_judged(v, measures) for v in value]
    if not isinstance(value, dict):
        return value
    if "top" not in value:
        return {k: _judged(v, measures) for k, v in value.items()}
    exact = measures(value["exact"], value["exact"])
    return {**{k: v for k, v in value.items() if k not in ("top", "exact")}, **measures(value["top"], value["exact"]),
            "exact": {"hit": exact["hit"], "evidence": exact["evidence"]}}


def _key(job):
    return " ".join(map(str, job))


def tables(parts):
    """The curve, growth, ablation and LSH tables, as far as the finished parts go."""
    def at(kind, prototypes=3, gate=True, planes=0, percent=100):
        return parts.get(_key((kind, prototypes, gate, planes, percent)), {})

    main, grown = at("static"), at("grow")
    growth = []
    for stage in grown.get("stages", []):
        percent = stage["percent"]
        # the tree grown from 50% starts as the one built on 50%, and the one built on 100% is the static tree
        if percent == 50:
            rebuilt = {**stage}
        else:
            part = main if percent == 100 else at("rebuild", percent=percent)
            rebuilt = part and {**part["adaptive"], "build_seconds": part["build_seconds"]}
        if rebuilt:
            exact = stage["exact"]
            drop = ("exact", "percent", "beam", "build_seconds", "insert_seconds")
            growth.append({"percent": percent, "chunks": stage["held"], "exact": exact,
                           "insert_seconds": stage.get("insert_seconds"), "build_seconds": rebuilt["build_seconds"],
                           "grown": {k: v for k, v in stage.items() if k not in drop},
                           "rebuilt": {k: v for k, v in rebuilt.items() if k not in drop}})
    ablation = [{"prototypes": k, "adaptive": adaptive, "gate": gate,
                 "static": at("static", k, gate).get(kind), "grown": at("grow", k, gate).get(kind)}
                for k in (1, 3) for adaptive, kind in ((False, "fixed"), (True, "adaptive")) for gate in (False, True)]
    lsh = [{"planes": p, **at("static", planes=p)["adaptive"]} for p in (1, 2, 4) if at("static", planes=p)]
    cost = [{"prototypes": k, "gate": gate, **{key: part[key] for key in ("leaves", "curve", "ms")},
             "enough": next((row for row in part["curve"] if row["overlap"] >= FOUND), None)}
            for k in (3, 1) for gate in (True, False) if (part := at("cost", k, gate))]
    return {"curve": main.get("curve", []), "growth": growth, "ablation": ablation, "lsh": lsh, "cost": cost}


def run(name, data, meta, results=RESULTS, runs=RUNS, workers=4):
    """meta: the embedder id and the digest of the texts, what the vectors of `data` depend on."""
    path = results / f"retrieval_{name}.json"
    final, partial = runs / f"{name}_top.npz", runs / f"{name}_top.part.npz"
    order = np.random.default_rng(0).permutation(len(data.X))
    head = {"name": name, "embedder": meta["embedder"], "texts": meta["texts"],
            "settings": json.loads(json.dumps(asdict(Settings()))),
            "sizes": {"chunks": len(data.X), "questions": len(data.Q), "dim": int(data.X.shape[1])},
            "target": TARGETS[name]}
    result = json.loads(path.read_text()) if path.exists() else {}
    if any(result.get(k) != v for k, v in head.items()):
        result = {**head, "seconds": 0, "parts": {}}
        final.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    top = {}
    for saved in (partial, final):
        if saved.exists():
            with np.load(saved) as arrays:
                top.update(arrays)

    def done(job):
        needs = {MAIN: ("exact", "tree"), GROWN: ("grown",)}.get(job, ())
        return _key(job) in result["parts"] and set(needs) <= set(top)

    todo = [job for job in JOBS if not done(job)]
    if not todo:
        return result
    measures = judge(data, name)
    started, before = time.monotonic(), result["seconds"]

    def keep(job, out):
        # the top lists go to disk before the part counts as finished
        if job == MAIN:
            top["exact"], top["tree"] = out["adaptive"]["exact"], out["adaptive"]["top"]
        if job == GROWN:
            top["grown"] = out["adaptive"]["top"]
        if job in (MAIN, GROWN):
            complete = set(TOPS) <= set(top)
            _write(final if complete else partial, lambda p: np.savez(p, **top))
            if complete:
                partial.unlink(missing_ok=True)
        if job == MAIN:
            result["beam"], result["target_reached"] = out.pop("beam"), out.pop("target_reached")
        result["parts"][_key(job)] = _judged(out, measures)
        result.update(tables(result["parts"]))
        result["seconds"] = before + time.monotonic() - started
        result["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _write(path, lambda p: p.write_text(json.dumps(result, indent=1)))
        print(f"{name}: {_key(job)} done in {out['seconds']:.0f} s", flush=True)

    with pool(workers, data.X[order], data.Q, order) as imap:
        # every other tree needs the beam, which the main static tree finds
        if MAIN in todo:
            for job, out in imap(work, [(MAIN, None, TARGETS[name])]):
                keep(job, out)
        for job, out in imap(work, [(job, result["beam"], None) for job in todo if job != MAIN]):
            keep(job, out)
    return result


def show(result):
    def cell(value):
        return f"{'-':>8}" if value is None else f"{value:8.3f}"

    def row(label, m):
        print(f"{label:<28}" + "".join(cell(m.get(k)) for k in ("scored", "overlap", "same", "hit", "evidence")))

    def title(text):
        print(f"\n{text:<28}" + "".join(f"{c:>8}" for c in ("scored", "overlap", "same", "hit", "evidence")))

    sizes = result["sizes"]
    widest = max((m["beam"] for m in result["curve"]), default=0)
    reached = "" if result["target_reached"] else f" NOT REACHED by any beam up to {widest}"
    print(f"{result['name']}: {sizes['chunks']} chunks, {sizes['questions']} questions, {result['seconds']:.0f} s")
    print(f"beam {result['beam']}, target share scored {result['target']}{reached}")
    title("static tree, by beam")
    row("exact search", {"scored": 1.0, "overlap": 1.0, "same": 1.0,
                         **(result["curve"][0]["exact"] if result["curve"] else {})})
    for m in result["curve"]:
        row(f"beam {m['beam']}", m)
    title("growth")
    for g in result["growth"]:
        spent = "" if g["insert_seconds"] is None else f", inserted in {g['insert_seconds']:.0f} s"
        print(f"{g['percent']}%: {g['chunks']} chunks, built in {g['build_seconds']:.0f} s{spent}")
        row("  exact", {"scored": 1.0, "overlap": 1.0, "same": 1.0, **g["exact"]})
        for kind in ("grown", "rebuilt"):
            m = g[kind]
            row(f"  {kind}", m)
            print(f"    {m['leaves']} leaves, {m['one_chunk']:.0%} with one chunk, {m['held']} chunks held")
    title("ablation (K, beam, gate)")
    for a in result["ablation"]:
        for kind in ("static", "grown"):
            if a[kind]:
                beam, gate = "adaptive" if a["adaptive"] else "fixed", "on" if a["gate"] else "off"
                row(f"{a['prototypes']} {beam} {gate} {kind}", a[kind])
    title("LSH")
    for m in result["lsh"]:
        row(f"{m['planes']} planes", m)
    print(f"\ncost: the smallest beam that finds {FOUND:.0%} of the exact top {K}, and the chunks and centroids it"
          " compares\na question, as a share of the chunk count; centroids alone and median times at the full beam")
    for m in result["cost"]:
        least = m["enough"]
        at = f"beam {least['beam']} compares {least['scored'] + least['centroids']:.3f}" if least else "not reached"
        print(f"{m['prototypes']} adaptive {'on' if m['gate'] else 'off'}".ljust(28)
              + f"{m['leaves']:6} leaves, {at}, centroids {m['curve'][-1]['centroids']:.3f},"
              f" exact {m['ms']['exact']:.1f} ms, tree {m['ms']['tree']:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TARGETS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    loaded = qa.load(args.name)
    sidecar = json.loads((qa.OUT / f"{args.name}.json").read_text())
    show(run(args.name, loaded, sidecar, workers=args.workers))
