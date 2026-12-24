import numpy as np
import pytest
from radar.store import Store, week_of
from test_topics import blobs


def filled(tmp_path, n=300, budget=10, per_week=20):
    """n papers, per_week a week, alternating categories, some in both."""
    db = Store(tmp_path / "r.db", budget=budget)
    db.follow("a", "2025-01-01")
    db.follow("b", "2025-01-01")
    vec = blobs(n, 8)
    ids = []
    for i in range(n):
        day = np.datetime64("2025-01-06") + np.timedelta64(7 * (i // per_week), "D")
        cats = ["a"] if i % 3 == 0 else ["b"] if i % 3 == 1 else ["a", "b"]
        ids.append(db.add_paper(f"x{i}", f"title {i}", "abstract words", str(day), cats, embedding=vec[i + 1]))
    return db, ids


def state(tm):
    return tm.of, tm.ids, tm.C.tobytes(), tm.next_id, {t: v.tobytes() for t, v in tm.start.items()}


def test_week_of_starts_on_monday():
    assert week_of("2025-01-06T00:00:00Z") == week_of("2025-01-12") == week_of("2025-01-05") + 1


def test_place_runs_weekly_by_paper_date(tmp_path):
    db, ids = filled(tmp_path)  # 15 weeks: 12 cold start, then 3 weekly runs
    tm = db.load_map()
    db.place(tm, ids)
    assert db.db.execute("select count(distinct revision) from topic_history").fetchone()[0] == 3
    assert db.week == week_of("2025-01-06") + 14
    assert db.replay() == db.current() == tm.of and len(tm.of) == 300
    db.check(complete=True)
    db.place(tm, ids)  # repeat changes nothing
    assert db.db.execute("select count(distinct revision) from topic_history").fetchone()[0] == 3


def test_reload_equals_never_restarted(tmp_path):
    (tmp_path / "1").mkdir(), (tmp_path / "2").mkdir()
    a, ids = filled(tmp_path / "1")
    b, _ = filled(tmp_path / "2")
    ta = a.load_map()
    a.place(ta, ids)
    a.commit(ta.remove(ids[::5]))
    a.commit(ta.weekly())
    for chunk in (ids[:250], ids[250:280], ids[280:]):
        b.place(b.load_map(), chunk)
    b.commit(b.load_map().remove(ids[::5]))
    b.commit(b.load_map().weekly())
    assert state(a.load_map()) == state(ta) == state(b.load_map())


def test_failed_commit_leaves_the_old_map(tmp_path):
    db, ids = filled(tmp_path)
    tm = db.load_map()
    db.place(tm, ids[:250])
    before = db.current(), db.db.execute("select max(id) from revision").fetchone()[0]
    ch = tm.place(ids[250:])
    ch.moved[ids[250]] = 999  # no such topic
    with pytest.raises(Exception):
        db.commit(ch)
    assert before == (db.current(), db.db.execute("select max(id) from revision").fetchone()[0])


def test_budget_rule_blocks_commit(tmp_path):
    db, ids = filled(tmp_path)
    tm = db.load_map()
    tm.budget = 20  # database says 10
    with pytest.raises(ValueError):
        db.commit(tm.place(ids))
    assert db.current() == {}


def test_rename_survives_and_is_logged(tmp_path):
    db, ids = filled(tmp_path)
    tm = db.load_map()
    db.place(tm, ids[:240])
    t = tm.ids[0]
    db.rename(t, "mine")
    db.rename(t, "mine")
    assert db.db.execute("select count(*) from revision where kind='rename'").fetchone()[0] == 1
    db.place(tm, ids[240:])
    assert db.db.execute("select name from topic where id=?", (t,)).fetchone()[0] == "mine"
    with pytest.raises(ValueError):
        db.rename(999, "x")


def test_unfollow(tmp_path):
    db, ids = filled(tmp_path)
    tm = db.load_map()
    db.place(tm, ids)
    assert db.unfollow(tm, "a") == 100  # only-in-a papers; shared ones stay
    assert len(tm.of) == 200 and len(tm.vec) == 200
    assert db.replay() == db.current() == tm.of == db.load_map().of
    assert db.db.execute("select count(*) from placement where paper_id=?", (ids[0],)).fetchone()[0] == 0
    ev = db.db.execute("select papers, detail from topic_event where kind='unfollow'").fetchall()
    assert ev == [(100, "a")]
    assert db.db.execute("select category from followed").fetchall() == [("b",)]
    db.check(complete=True)


def test_keyword_index_follows_papers(tmp_path):
    db, ids = filled(tmp_path)
    q = "select count(*) from paper_fts where paper_fts match 'words'"
    assert db.db.execute(q).fetchone()[0] == 300
    db.unfollow(db.load_map(), "a")
    assert db.db.execute(q).fetchone()[0] == 200
