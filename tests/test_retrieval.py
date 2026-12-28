import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from bench import retrieval
from radar.tree import Settings, Tree


def dataset(n=400, questions=20, dim=8):
    """Clustered unit vectors with every tenth one repeated, so that exact ties are common.

    They lie on a grid of 1/1024: every dot product is exact in float32. Otherwise a CPU may round equal vectors
    differently, depending on their place in the matrix, and the ties are gone.
    """
    rng = np.random.default_rng(1)
    centres = rng.standard_normal((12, dim))
    X = centres[rng.integers(12, size=n)] + 0.4 * rng.standard_normal((n, dim))
    X[1::10] = X[::10]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[rng.choice(n, questions)] + 0.1 * rng.standard_normal((questions, dim))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    X, Q = ((np.round(v * 1024) / 1024).astype(np.float32) for v in (X, Q))
    asked = [{"question": f"q{i}", "answers": [f"w{i}"], "evidence": [f"t{i}"]} for i in range(questions)]
    return SimpleNamespace(chunks=[f"t{i}\nw{i} text" for i in range(n)], titles=[f"t{i}" for i in range(n)],
                           X=X, Q=Q, questions=asked)


def brute(X, q, arrived):
    """The exact top 8 among `arrived`, ties to the earlier arrival."""
    scores = X[arrived] @ q
    return arrived[sorted(range(len(arrived)), key=lambda i: (-scores[i], i))[:8]]


def test_calibrated_takes_the_smallest_beam_that_reaches_the_share_and_reads_nothing_else():
    curve = [{"beam": 4, "scored": 0.2}, {"beam": 1, "scored": 0.01}, {"beam": 2, "scored": 0.16}]
    assert retrieval.calibrated(curve, 0.16) == 2
    assert retrieval.calibrated(curve, 0.17) == 4
    assert retrieval.calibrated(curve, 0.5) is None


def test_measures_match_hand_computed_values():
    data = SimpleNamespace(
        chunks=["A\nThe Eiffel Tower, in Paris.", "B\nParisian life", "C\nyes it is", "D\nnothing", "E\nnew york"],
        titles=["A", "B", "C", "D", "E"],
        questions=[{"answers": ["Paris"], "evidence": ["A", "D"]},
                   {"answers": ["yes"], "evidence": ["C"]},
                   {"answers": ["New York", "no"], "evidence": ["A", "B"]}])
    exact = np.array([[0, 1], [2, 3], [4, 3]])
    top = np.array([[1, 3], [2, 3], [3, 4]])
    judge = retrieval.judge(data, "hotpotqa")
    got = judge(top, exact)
    assert got["overlap"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert got["same"] == pytest.approx(1 / 3)      # the third has both chunks in the other order
    assert got["hit"] == pytest.approx(1 / 2)       # "Parisian" is not "Paris"; the yes/no question is left out
    assert got["evidence"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert judge(exact, exact)["hit"] == 1.0
    assert retrieval.judge(data, "quality")(top, exact)["hit"] is None


def test_whole_words_only():
    def hit(text, answer):
        data = SimpleNamespace(chunks=[text], titles=["t"], questions=[{"answers": [answer], "evidence": None}])
        return retrieval.judge(data, "popqa")(np.array([[0]]), np.array([[0]]))["hit"]

    assert hit("The Eiffel Tower, in Paris.", "paris") == 1
    assert hit("Parisian comparison", "paris") == 0
    assert hit("in New  York City", "new york") == 1
    assert hit("new yorkers", "new york") == 0


def test_enough_is_95_percent_of_the_exact_top():
    exact = np.arange(160).reshape(20, 8)
    top = exact.copy()
    top[0] = -1                         # 152 of 160
    assert retrieval.enough({"top": top, "exact": exact})
    top[1, 0] = -1
    assert not retrieval.enough({"top": top, "exact": exact})


def test_cost_goes_down_to_the_smallest_beam_that_finds_enough(monkeypatch):
    data = dataset()
    order = np.random.default_rng(0).permutation(len(data.X))
    monkeypatch.setattr(retrieval, "_shared", (data.X[order], data.Q, order))
    _, out = retrieval.work((("cost", 1, True, 0, 100), 8, None))
    assert [(row["beam"], bool(retrieval.enough(row))) for row in out["curve"]] == [
        (1, False), (2, False), (4, False), (5, True), (6, True), (8, True)]


def test_tree_and_exact_are_compared_over_the_chunks_that_arrived_with_ties_broken_alike():
    data = dataset()
    order = np.random.default_rng(0).permutation(len(data.X))
    n = 250
    tree = Tree.build(order[:n], data.X[order[:n]], Settings(leaf_max=8, leaf_min=2, children_max=4, roots_max=4))
    got = retrieval.measure(tree, data.X[order], data.Q, order, [1, 10_000])
    for q, row in zip(data.Q, got["exact"]):
        assert set(row) == set(brute(data.X, q, order[:n]))
        assert set(row) <= set(order[:n])
    assert (got["tops"][1] == got["exact"]).all() and got["scored"][1] == 1
    assert 0 < got["scored"][0] < 1
    for beam, centroids in zip([1, 10_000], got["centroids"]):
        before = tree.compared
        for q in data.Q:
            tree.route(q, beam)
        assert centroids == pytest.approx((tree.compared - before) / (n * len(data.Q))) and centroids > 0
    for q, row in zip(data.Q, got["tops"][0]):
        reached = tree.route(q, 1)
        assert set(row[row >= 0]) <= set(reached) and (row >= 0).sum() == min(8, len(reached))


def expected(data, beam, grow=False, **settings):
    """What a tree of these settings reaches, built here: (leaves, share scored, top 8 a question)."""
    order = np.random.default_rng(0).permutation(len(data.X))
    start = len(data.X) // 2 if grow else len(data.X)
    tree = Tree.build(order[:start], data.X[order[:start]], Settings(beam=beam, **settings))
    for i in order[start:]:
        tree.insert(i, data.X[i])
    reached = [tree.route(q) for q in data.Q]
    return (len(tree.leaves()), np.mean([len(r) for r in reached]) / len(data.X),
            [(brute(data.X, q, r).tolist() + [-1] * 8)[:8] for q, r in zip(data.Q, reached)])


@pytest.fixture
def stoppable(monkeypatch):
    """Jobs run in this process; `stop_after` ends the run like Ctrl-C would."""
    state = {"ran": [], "stop_after": None}

    @contextmanager
    def pool(workers, V, Q, order):
        monkeypatch.setattr(retrieval, "_shared", (V, Q, order))

        def imap(fn, jobs):
            for job in jobs:
                if len(state["ran"]) == state["stop_after"]:
                    raise KeyboardInterrupt
                state["ran"].append(job)
                yield fn(job)
        yield imap

    monkeypatch.setattr(retrieval, "pool", pool)
    return state


def test_a_stopped_run_continues(tmp_path, stoppable):
    data, meta = dataset(), {"embedder": "fake", "texts": "abc"}
    args = "hotpotqa", data, meta, tmp_path / "out", tmp_path / "runs"
    stoppable["stop_after"] = 3
    with pytest.raises(KeyboardInterrupt):
        retrieval.run(*args)
    saved = json.loads((tmp_path / "out" / "retrieval_hotpotqa.json").read_text())
    assert len(saved["parts"]) == 3 and saved["beam"] in retrieval.BEAMS
    assert not (tmp_path / "runs" / "hotpotqa_top.npz").exists()

    first, stoppable["ran"], stoppable["stop_after"] = stoppable["ran"], [], None
    result = retrieval.run(*args)
    assert not set(first) & set(stoppable["ran"])
    assert len(result["parts"]) == len(first) + len(stoppable["ran"])
    stoppable["ran"] = []
    assert retrieval.run(*args) == result and stoppable["ran"] == []

    order = np.random.default_rng(0).permutation(len(data.X))
    top = np.load(tmp_path / "runs" / "hotpotqa_top.npz")
    for key in ("exact", "tree", "grown"):
        assert top[key].shape == (20, 8) and top[key].dtype == np.int64
    for q, row in zip(data.Q, top["exact"]):
        assert set(row) == set(brute(data.X, q, order))
    assert [s["chunks"] for s in result["growth"]] == [200, 240, 280, 320, 360, 400]
    assert all(s[kind]["held"] == s["chunks"] for s in result["growth"] for kind in ("grown", "rebuilt"))
    assert len(result["ablation"]) == 8 and [r["planes"] for r in result["lsh"]] == [1, 2, 4]
    assert [r["beam"] for r in result["curve"]] == retrieval.BEAMS
    assert [(r["prototypes"], r["gate"]) for r in result["cost"]] == [(3, True), (3, False), (1, True), (1, False)]
    beam = result["beam"]
    for a in result["ablation"]:
        fixed = {} if a["adaptive"] else {"gap": 0, "margin": 0}
        for kind in ("static", "grown"):
            leaves, scored, _ = expected(data, beam, kind == "grown", prototypes=a["prototypes"], gate=a["gate"],
                                         **fixed)
            assert (a[kind]["leaves"], a[kind]["scored"]) == (leaves, pytest.approx(scored)), (a, kind)
    for row in result["lsh"]:
        leaves, scored, _ = expected(data, beam, planes=row["planes"])
        assert (row["leaves"], row["scored"]) == (leaves, pytest.approx(scored))
    assert top["grown"].tolist() == expected(data, beam, True)[2]
    for r in result["cost"]:
        assert set(r) == {"prototypes", "gate", "leaves", "curve", "enough", "ms"}
        assert {2 ** i for i in range(beam.bit_length())} <= {m["beam"] for m in r["curve"]}
        assert r["enough"] == next((m for m in r["curve"] if m["overlap"] >= retrieval.FOUND), None)
        leaves, scored, _ = expected(data, beam, prototypes=r["prototypes"], gate=r["gate"])
        assert (r["leaves"], r["curve"][-1]["scored"]) == (leaves, pytest.approx(scored))
        assert all(m["centroids"] > 0 for m in r["curve"]) and set(r["ms"]) == {"exact", "tree"}
    retrieval.show(result)

    retrieval.run("hotpotqa", data, {"embedder": "other", "texts": "abc"}, *args[3:])
    assert len(stoppable["ran"]) == len(result["parts"])     # other vectors: nothing is reused


def test_the_beam_keeps_doubling_past_the_list_until_the_share_or_the_leaves_are_reached(monkeypatch):
    data = dataset()
    order = np.random.default_rng(0).permutation(len(data.X))
    measured, measure = [], retrieval.measure

    def counted(tree, V, Q, order, beams):
        measured.extend(beams)
        return measure(tree, V, Q, order, beams)

    monkeypatch.setattr(retrieval, "measure", counted)
    monkeypatch.setattr(retrieval, "BEAMS", [1, 2])
    monkeypatch.setattr(retrieval, "_shared", (data.X[order], data.Q, order))
    for target, reached in ((0.5, True), (1.1, False)):
        measured.clear()
        _, out = retrieval.work((retrieval.MAIN, None, target))
        beams = [row["beam"] for row in out["curve"]]
        assert beams == [2 ** i for i in range(len(beams))] and len(beams) > 2
        assert out["beam"] == beams[-1] and out["target_reached"] is reached
        assert measured == beams + [out["beam"]]        # the last is the fixed-beam row, other settings
        leaves = out["adaptive"]["leaves"]
        if reached:
            assert out["curve"][-2]["scored"] < target <= out["curve"][-1]["scored"]
        else:
            assert beams[-2] < leaves <= beams[-1]
