import sqlite3

import numpy as np
import pytest

from radar.search import PREFIX, Search
from radar.store import Store
from tests.fake_arxiv import source, world
from radar.sync import sync

WORDS = ["graph", "protein", "retrieval", "robot"]


class Embedder:
    """One dimension per known word."""
    id = "words"

    def __call__(self, texts):
        self.seen = texts
        v = np.array([[t.replace(PREFIX, "").lower().count(w) for w in WORDS] + [0.1] for t in texts], np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def make(tmp_path, texts):
    store = Store(tmp_path / "r.db")
    e = Embedder()
    ids = [store.add_paper(f"x{i}", t, "abstract", "2026-01-05", ["a"], embedding=e([t])[0])
           for i, t in enumerate(texts)]
    return store, Search(store, e), ids


def consistent(store):
    store.db.execute("insert into paper_fts(paper_fts, rank) values ('integrity-check', 1)")


def test_hybrid_search_and_related(tmp_path):
    store, s, ids = make(tmp_path, ["graph networks", "protein folding", "graph retrieval", "robot arms"])
    assert [p for p, _ in s.search("the graphs", k=2)] == [ids[0], ids[2]]      # stemmed, stopword dropped
    assert s.embedder.seen == [PREFIX + "the graphs"]
    assert s.keywords("the of graphs") == s.keywords("graph")
    assert [p for p, _ in s.related(ids[0], k=1)] == [ids[2]]
    assert ids[0] not in [p for p, _ in s.related(ids[0])]
    late = store.add_paper("late", "unembedded zebrafish", "", "2026-01-05", ["a"])
    assert s.related(late) == [] and late in [p for p, _ in s.search("zebrafish")]     # found by keyword only
    with pytest.raises(ValueError):
        s.related(999)


def test_query_text_is_never_syntax(tmp_path):
    _, s, _ = make(tmp_path, ["graph networks", "near and not or"])
    for q in ['"', 'a" OR "b', "graph NOT networks", "NEAR(graph, 2)", "title:graph*", "^ - + ( ) { } : *",
              "AND", "x\0y", "\ud800 graph", " ".join("ab" for _ in range(166)),
              " ".join(f"{i}" for i in range(200))[:500], "", "   "]:
        s.search(q)
    assert s.keywords("graph NOT protein") == [1]        # NOT is a dropped stopword, not an operator
    with pytest.raises(ValueError):
        s.search("x" * 501)


def test_sees_changes_from_this_and_other_connections(tmp_path):
    store, s, ids = make(tmp_path, ["graph networks"])
    assert len(s.search("graph")) == 1
    other = Store(tmp_path / "r.db")
    other.add_paper("y", "graph two", "", "2026-01-05", ["a"], embedding=Embedder()(["graph two"])[0])
    assert len(s.search("graph")) == 2
    store.db.execute("delete from paper where arxiv_id='y'")
    assert len(s.search("graph")) == 1
    store.db.execute("insert into meta values ('model', 'other')")
    with pytest.raises(ValueError, match="refusing"):
        s.search("graph")


def test_index_follows_revisions_and_unfollow(tmp_path, monkeypatch):
    monkeypatch.setattr("radar.arxiv.DELAY", 0)
    path = str(tmp_path / "r.db")
    store = Store(path, budget=8)
    store.follow("cs.CL", "2026-01-01")
    store.follow("cs.IR", "2026-01-01")
    for seed, more in ((1, 0), (2, 40)):
        sync(store, path, Embedder(), source(world(seed, n=200, more=more)), size=40)
        consistent(store)
    store.unfollow(store.load_map(), "cs.IR")
    consistent(store)


@pytest.mark.parametrize("old", [
    "create virtual table paper_fts using fts5(title, abstract, content='paper', content_rowid='id')",  # stage 2
    None,                                                                                             # no index
])
def test_existing_database_is_reindexed(tmp_path, old):
    make(tmp_path, ["graph networks"])[0].db.close()
    db = sqlite3.connect(tmp_path / "r.db", isolation_level=None)
    db.execute("drop table paper_fts")
    if old:
        db.execute(old)
        db.execute("insert into paper_fts(paper_fts) values ('rebuild')")
    else:
        for t in ("paper_ai", "paper_ad", "paper_au"):
            db.execute(f"drop trigger {t}")
    db.close()
    store = Store(tmp_path / "r.db")
    consistent(store)
    assert Search(store, Embedder()).keywords("graphs") == [1]
    store.db.execute("delete from paper")
    consistent(store)
