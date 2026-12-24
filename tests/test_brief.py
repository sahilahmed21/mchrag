import math
from datetime import date, timedelta

import numpy as np

from radar.brief import brief, discoveries, emerging, growing, index, tail
from radar.store import Store
from tests.web_fixture import Client, build, running

END = date(2026, 6, 30).toordinal()


def test_tail_is_the_binomial_survival_function():
    for k, n, p in ((9, 12, 0.3), (20, 20, 0.5), (60, 100, 0.25)):
        exact = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))
        assert math.isclose(tail(k, n, p), exact, rel_tol=1e-9)
    assert tail(3, 12, 0.5) == 1.0


def test_discoveries_is_step_up():
    assert discoveries([0.04, 0.03, 0.9], 0.1).tolist() == [True, True, False]
    assert discoveries([0.06, 0.9], 0.1).tolist() == [False, False]
    assert discoveries([], 0.1).tolist() == []


def test_only_the_topic_that_grew_is_flagged():
    topic, day = [], []
    for week in range(12):
        day += [END - 7 * week] * (60 if week < 4 else 40)
        topic += [1] * (30 if week < 4 else 10) + [2] * 30
    found = growing(np.array(topic), np.array(day), END)
    assert [(f["topic"], f["recent"], f["before"]) for f in found] == [(1, 120, 80)]
    assert growing(np.array(topic), np.array(day), END + 400) == []


def corpus():
    """A focused new phrase, an unfocused new phrase (style) and an old phrase."""
    rng = np.random.default_rng(0)
    titles, vectors, day = [], [], []
    subject = rng.normal(size=32) * 3
    for i in range(400):
        recent = i < 100
        day.append(END - (i % 28 if recent else 28 + i % 100))
        vector = rng.normal(size=32)
        if recent and i < 20:
            title, vector = f"quantum gizmo study {i}", vector + subject
        elif recent and i < 40:
            title = f"remember everything {i}"
        else:
            title = f"graph retrieval {i}"
        titles.append(title)
        vectors.append(vector)
    return titles, np.array(vectors, np.float32), np.array(day)


def test_emerging_keeps_the_focused_phrase_only():
    titles, vectors, day = corpus()
    found = emerging(index(titles, ["Plain text."] * len(titles)), vectors, day, END)
    assert [f["phrase"] for f in found] == ["quantum gizmo"]
    assert (found[0]["recent"], found[0]["before"], found[0]["growth"]) == (20, 0, None)
    assert sorted(found[0]["rows"]) == list(range(20))


def test_emerging_needs_the_phrase_in_titles():
    titles, vectors, day = corpus()
    abstracts = ["We study quantum gizmo." if "quantum" in t else "Plain." for t in titles]
    found = emerging(index([t.replace("quantum gizmo", "thing") for t in titles], abstracts), vectors, day, END)
    assert not [f for f in found if "gizmo" in f["phrase"]]


def filled(tmp_path, weeks, since="2026-01-01"):
    store = Store(tmp_path / "t.db", budget=4)
    rng = np.random.default_rng(1)
    last = date(2026, 6, 30)
    store.follow("cs.IR", since)
    for i in range(weeks * 20):
        v = rng.normal(size=8)
        store.add_paper(f"x{i}", f"paper {i}", "abstract", (last - timedelta(i % (weeks * 7))).isoformat(),
                        ["cs.IR"], embedding=v / np.linalg.norm(v))
    store.place(store.load_map(), store.unplaced())
    return store


def test_brief_says_why_there_is_nothing_and_writes_nothing(tmp_path):
    store = filled(tmp_path, 13)
    assert "not synced" in brief(store)["reason"]
    store.db.execute("update followed set cursor='2026-06-30T00:00:00Z'")
    changes = store.db.total_changes
    assert brief(store)["reason"] is None and store.db.total_changes == changes
    store.db.execute("update followed set since='2026-05-01'")
    assert brief(store)["reason"] == "Not enough data: trends need 12 weeks, the followed categories share 8."


def test_briefing_has_trends(tmp_path):
    data = build(tmp_path / "w.db")
    with running(tmp_path / "w.db", data) as httpd:
        status, body = Client(httpd.server_port).get("/api/briefing")
    assert status == 200 and {"trends_reason", "growing", "emerging"} <= body.keys()


def test_a_category_with_no_papers_does_not_block_trends(tmp_path):
    store = filled(tmp_path, 13)
    store.db.execute("update followed set cursor='2026-06-30T00:00:00Z'")
    store.follow("math.ZZ", "2026-01-01")
    assert "math.ZZ not synced" in brief(store)["reason"]
    store.fetch_ok("math.ZZ")
    assert brief(store)["reason"] is None
