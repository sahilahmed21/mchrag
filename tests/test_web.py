import numpy as np
import pytest

from radar.describe import describe, distinctive, group, phrases
from radar.store import Store
from tests.web_fixture import Client, build, running


def test_phrases_skip_filler_and_prefer_what_is_distinctive():
    assert phrases("A New Approach to Graph Retrieval") == {"graph", "retrieval", "graph retrieval"}
    titles = ["graph retrieval for models"] * 10
    other = ["robot arms and models"] * 90
    from collections import Counter
    overall = Counter(p for t in titles + other for p in phrases(t))
    inside = Counter(p for t in titles for p in phrases(t))
    best = distinctive(inside, overall, 10, 100)
    assert "retrieval" in best[0] and "models" not in best      # "models" is in every title


def test_areas_keep_their_slot_from_week_to_week():
    rng = np.random.default_rng(0)
    C = rng.standard_normal((60, 16))
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    A = group(C, None)
    B = group(C + 0.01 * rng.standard_normal(C.shape), A)
    assert len(A) == len(B) == 15
    assert ((C @ A.T).argmax(1) == (C @ B.T).argmax(1)).mean() > 0.9


def test_labels_never_touch_a_typed_name(tmp_path):
    store = Store(tmp_path / "r.db")
    for i in range(20):
        store.add_paper(f"2601.{i:05d}", f"graph retrieval {i}", "", "2026-01-05", ["a"], embedding=[1.0, 0.0])
    store.place(store.load_map(), store.unplaced())
    topic = next(iter(store.topics()))
    store.rename(topic, "mine")
    describe(store)
    name, label, _ = store.topics()[topic]
    assert name == "mine" and label.startswith("graph retrieval\ngraph retrieval 0")
    before = store.db.total_changes
    describe(store)
    assert store.topics()[topic][:2] == (name, label) and store.db.total_changes - before <= 2   # area rows only


def test_saved_and_seen(tmp_path):
    store = Store(tmp_path / "r.db")
    pid = store.add_paper("2601.00001", "t", "", "2026-01-05", ["a"])
    store.set_saved(pid, True)
    first = store.papers([pid])[pid]["saved_at"]
    store.set_saved(pid, True)
    assert store.papers([pid])[pid]["saved_at"] == first
    with pytest.raises(LookupError):
        store.set_saved(99, True)
    store.set_seen(50)
    assert store.meta("seen_rev") == 0        # never past what exists


def test_server(tmp_path):
    data = build(tmp_path / "r.db", n=200)
    with running(tmp_path / "r.db", data) as httpd:
        c = Client(httpd.server_address[1])
        assert c.raw("GET", "/")[0] == 200
        assert c.get("/api/map")[1]["papers"] == 201
        assert c.raw("GET", "/api/map", {"Host": "evil.example"})[0] == 403
        assert c.raw("POST", "/api/seen", {"Content-Type": "text/plain"}, b"{}")[0] == 415
        assert c.post("/api/seen", {"revision": True})[0] == 400
