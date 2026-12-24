from datetime import datetime

import pytest

from radar import arxiv
from radar.__main__ import main
from radar.store import Store
from radar.sync import lock, sync
from tests.fake_arxiv import FakeEmbedder, feed, source, world


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr(arxiv, "DELAY", 0)


def make(tmp_path):
    path = str(tmp_path / "r.db")
    store = Store(path, budget=8)
    store.follow("cs.CL", "2026-01-01")
    return path, store


def run(store, path, papers, **kw):
    return sync(store, path, FakeEmbedder(), source(papers), size=kw.get("size", 40))


def test_sync_revision_and_unfollow(tmp_path):
    path, store = make(tmp_path)
    store.follow("cs.IR", "2026-01-01")
    assert run(store, path, world(1, n=200))["placed"] == 200
    again = run(store, path, world(1, n=200))
    assert again == {"fetched": 0, "embedded": 0, "placed": 0}
    done = run(store, path, world(2, n=200, more=40))
    assert done["fetched"] == done["placed"] > 40          # new papers and changed texts
    store.check(complete=True)
    assert store.replay() == store.current()
    store.unfollow(store.load_map(), "cs.IR")
    assert {r[0] for r in store.db.execute("select category from paper_category")} >= {"cs.CL"}
    store.check(complete=True)


def test_since_skips_old_papers(tmp_path):
    path = str(tmp_path / "r.db")
    store = Store(path, budget=8)
    store.follow("cs.CL", "2026-04-01")
    run(store, path, world(1, n=200))
    assert store.db.execute("select min(created) from paper").fetchone()[0] >= "2026-04-01"


def test_failed_fetch_is_not_placed_then_resumes(tmp_path):
    path, store = make(tmp_path)
    good, calls = source(world(1, n=200)), []

    def flaky(url):
        calls.append(url)
        if len(calls) > 1:
            raise OSError("arXiv down")
        return good(url)

    with pytest.raises(OSError):
        sync(store, path, FakeEmbedder(), flaky, size=40)
    assert len(calls) == 1 + 1 + arxiv.RETRIES             # one good page, then one try and three retries
    assert store.current() == {}
    assert "arXiv down" in store.db.execute("select last_error from followed").fetchone()[0]
    sync(store, path, FakeEmbedder(), good, size=40)
    assert len(store.current()) == store.db.execute("select count(*) from paper").fetchone()[0] > 100
    assert store.db.execute("select last_error from followed").fetchone()[0] is None


def test_other_model_and_second_sync_are_refused(tmp_path):
    path, store = make(tmp_path)
    run(store, path, world(1, n=50))
    other = FakeEmbedder()
    other.id = "other"
    with pytest.raises(ValueError, match="refusing"):
        sync(store, path, other, source([]))
    with lock(path), pytest.raises(RuntimeError):
        run(store, path, [])


def test_parse_is_strict():
    now = datetime(2026, 1, 1)
    p = {"id": "2601.00001", "v": 2, "title": "a <b> & c", "abs": "x\n  y", "cats": ["cs.CL"], "created": now, "updated": now}
    total, [got] = arxiv.parse(feed([p], 1))
    assert (total, got.arxiv_id, got.version, got.title, got.abstract) == (1, "2601.00001", 2, "a <b> & c", "x y")
    for bad in (b"<!DOCTYPE a [<!ENTITY x 'y'>]><feed/>", b"<html>rate limited", b"<feed/>",
                feed([p], 1).decode().encode("utf-16"),
                feed([p], 1).replace(b"abs/2601.00001v2", b"api/errors#bad")):
        with pytest.raises(ValueError):
            arxiv.parse(bad)
    with pytest.raises(ValueError):
        arxiv.check_category("cs.CL OR all:x")


def test_cli(tmp_path, capsys):
    db = str(tmp_path / "c.db")
    assert main(["--db", db, "follow", "cs.IR", "--since", "90d"]) == 0
    assert main(["--db", db, "check"]) == 0
    assert main(["--db", db, "unfollow", "cs.CL"]) == 1
    assert main(["--db", db, "unfollow", "cs.IR"]) == 0
    assert main(["--db", db, "--model-dir", str(tmp_path), "sync"]) == 1
    assert "python -m radar" in capsys.readouterr().err
