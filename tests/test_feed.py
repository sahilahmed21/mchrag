import numpy as np

from acceptance.feed import replay
from radar.brief import feed
from radar.store import Store
from tests.web_fixture import Client, build, running

A, B, MIX = [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]


NEUTRAL = np.tile([A, B, [-1.0, 0.0], [0.0, -1.0]], (500, 1))     # papers in every direction: no background bias


def test_feed_ranks_by_average_and_names_the_nearest():
    ids = np.arange(1, 6 + len(NEUTRAL))
    matrix = np.array([A, B, A, MIX, [1.0, 0.0], *NEUTRAL], np.float32)
    got = feed(ids, matrix, [3, 4, 5, 999999], [1, 2])
    assert [p for p, _, _ in got] == [4, 3, 5]      # average, not nearest; a tie keeps candidate order; 999999: no vector
    assert got[0][2] == 2 and got[1][2] == 1
    assert feed(ids, matrix, [3], []) == [] and feed(ids, matrix, [], [1]) == []


def test_feed_prefers_what_is_rare_among_all_papers():
    common, rare, saved = [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]
    mine = [0.8, 0.6]                                   # saved leans to neither: average cosine to it is equal
    matrix = np.array([common] * 50 + [rare, mine, saved], np.float32)
    matrix[52] = [np.sqrt(.5), np.sqrt(.5)]
    got = feed(np.arange(53), matrix, [0, 50], [52])
    assert [p for p, _, _ in got] == [50, 0]


def add(store, i, day, vector):
    return store.add_paper(f"2601.{i:05d}", f"paper {i}", "", day, ["a"], embedding=vector)


def test_recent_unsaved(tmp_path):
    store = Store(tmp_path / "r.db")
    old, edge = add(store, 1, "2026-01-01", A), add(store, 2, "2026-02-01", A)
    in_window, newest = add(store, 3, "2026-02-02", A), add(store, 4, "2026-03-01", A)
    assert store.recent_unsaved_ids(28) == [newest, in_window]
    store.set_saved(newest, True)
    assert store.recent_unsaved_ids(28) == [in_window]      # the window still ends at the newest paper
    assert old not in store.recent_unsaved_ids(28) and edge not in store.recent_unsaved_ids(28)
    add(store, 5, "2026-09-01", None)                       # not embedded yet: does not move the window
    assert store.recent_unsaved_ids(28) == [in_window]


def test_replay_of_saves(tmp_path):
    store = Store(tmp_path / "r.db")
    first, liked = add(store, 1, "2026-01-05", A), add(store, 2, "2026-01-06", A)
    add(store, 3, "2026-01-07", B)                          # newer, about something else
    store.place(store.load_map(), store.unplaced())
    store.db.execute("update revision set at='2026-01-08 00:00:00'")
    for p, at in ((first, "2026-01-09 00:00:00"), (liked, "2026-01-10 00:00:00")):
        store.db.execute("update paper set saved_at=? where id=?", (at, p))
    store.db.close()
    done, skipped = replay(tmp_path / "r.db")
    assert skipped == 0 and done == [(0.0, 0.5)]            # feed first, newest-first behind the newer one


def test_feed_in_the_api(tmp_path):
    data = build(tmp_path / "r.db", n=200)
    with running(tmp_path / "r.db", data) as httpd:
        c = Client(httpd.server_address[1])
        empty = c.get("/api/briefing")[1]["feed"]
        assert empty["papers"] == [] and empty["reason"].startswith("Save a paper")
        saved = c.get("/api/search?q=kw1")[1]["results"][0]["id"]
        c.post(f"/api/paper/{saved}/saved", {"saved": True})
        got = c.get("/api/briefing")[1]["feed"]
        assert got["reason"] is None and got["papers"]
        assert all(p["id"] != saved and not p["saved"] and p["close_to"]["id"] == saved for p in got["papers"])
