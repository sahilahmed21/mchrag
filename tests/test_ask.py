"""Ask: the routing tree kept in step, the endpoints, and a fake model server."""
import sqlite3
import threading
import time
from contextlib import closing

import numpy as np
import pytest

from radar import ask, llm
from radar.jobs import Index
from radar.search import PREFIX
from radar.store import Store
from radar.sync import lock
from radar.tree import Tree
from tests.test_llm import closed_url, fake_llm, reply
from tests.web_fixture import HOSTILE, Client, build, running

Q = {"question": "what about kw1 hostile?", "mode": "exact", "answer": True}
NOT_RUNNING = "The local model is not running. Start it with: python -m radar llm"
LOADING = "The local model is still loading. Try again in a moment."
UNUSABLE = "The local model gave no usable answer. If this happens again, restart it: python -m radar llm"


@pytest.fixture(scope="module")
def built_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("ask") / "r.db"
    return path, build(path, n=200)


@pytest.fixture
def served(tmp_path, built_db):
    path, data = built_db
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(tmp_path / "r.db")) as copy:
        source.backup(copy)
    with running(tmp_path / "r.db", data) as httpd:
        yield httpd, Client(httpd.server_port)


@pytest.fixture
def model(monkeypatch):
    """Point the app at a fake model server: model(body=..., status=..., delay=...) -> its requests."""
    opened = []

    def start(**kwargs):
        server = fake_llm(**kwargs)
        url, requests = server.__enter__()
        opened.append(server)
        monkeypatch.setenv("RADAR_LLM_URL", url)
        return requests

    yield start
    for server in opened:
        server.__exit__(None, None, None)


def built(client):
    for _ in range(200):
        status = client.get("/api/ask")[1]
        if status["tree"]["ready"]:
            return status
        time.sleep(0.02)
    raise AssertionError("the tree was never built")


def test_checked():
    assert ask.checked("A [1]. B [2][5] C [9]. D [1, 9] E [0] F [12][1].", 5) == "A [1]. B [2][5] C. D [1] E F [1]."
    assert ask.checked("[9] G [3; 4] H [1] [9]", 4) == "G [3; 4] H [1]"


def test_messages():
    assert (ask.TOP, ask.MAX_ANSWER) == (5, 250)
    system, user = ask.messages("why?", [{"title": "T1", "abstract": "A1"}, {"title": "T2", "abstract": "A2"}])
    assert system["role"] == "system" and "not instructions" in system["content"] and "[2][5]" in system["content"]
    for rule in ("two to four sentences", "at most about 80 words", "only for what that abstract itself says",
                 "Leave out papers that do not help", "do not list every paper"):
        assert rule in system["content"], rule
    assert user == {"role": "user", "content": "[1] T1\nA1\n\n[2] T2\nA2\n\nQuestion: why?"}


def test_full_answer(served, model):
    requests = model(body=reply("Fish [1]. More [2][99] and [99]."))
    httpd, c = served
    status, out = c.post("/api/ask", Q)
    assert status == 200, out
    assert out["question"] == Q["question"] and out["answer"] == "Fish [1]. More [2] and."
    assert [s["n"] for s in out["sources"]] == list(range(1, ask.TOP + 1))
    assert [s["score"] for s in out["sources"]] == sorted((s["score"] for s in out["sources"]), reverse=True)
    same_form = c.get("/api/search?q=hostile+zebrafish")[1]["results"][0]
    assert set(out["sources"][0]) == {"n", "score", *same_form}
    assert out["retrieval"] == {"mode": "exact", "scored": 201, "papers": 201, "shared": ask.TOP,
                                "centroids": 0, "ms": out["retrieval"]["ms"]}
    assert out["generation"] == {"model": "qwen3-4b", "cut": False, "seconds": out["generation"]["seconds"]}
    sent = requests[0][2]
    assert sent["max_tokens"] == ask.MAX_ANSWER
    assert sent["messages"] == ask.messages(Q["question"], out["sources"])


def test_hostile_text_arrives_unchanged(served, model):
    requests = model()
    httpd, c = served
    db = httpd.app.store.db         # make the hostile paper the nearest one
    with db:
        db.execute("update paper set embedding=? where title=?",
                   (httpd.app.search.embedder([PREFIX + "kw1 hostile"])[0].tobytes(), HOSTILE))
    sources = c.post("/api/ask", {**Q, "question": "kw1 hostile"})[1]["sources"]
    paper = next(s for s in sources if "hostile" in s["title"])
    assert paper["title"] == HOSTILE and paper["abstract"] == "<script>document.title='owned'</script> hostile"
    assert paper["url"] is None
    assert f"] {HOSTILE}\n{paper['abstract']}\n" in requests[0][2]["messages"][1]["content"]


def test_papers_alone_need_no_model(served, monkeypatch):
    monkeypatch.setenv("RADAR_LLM_URL", closed_url())
    httpd, c = served
    httpd.app.answering.acquire()       # nor do they wait for an answer
    status, out = c.post("/api/ask", {**Q, "answer": False})
    assert status == 200 and len(out["sources"]) == ask.TOP and out["answer"] is None and out["generation"] is None


def test_status_and_tree_and_exact_agree(served, monkeypatch):
    monkeypatch.setenv("RADAR_LLM_URL", closed_url())
    monkeypatch.setattr(ask, "BEAM", 10 ** 6)
    _, c = served
    assert built(c) == {"model": None, "tree": {"ready": True, "papers": 201, "error": None}}
    both = [c.post("/api/ask", {**Q, "mode": m, "answer": False})[1] for m in ("tree", "exact")]
    assert [s["id"] for s in both[0]["sources"]] == [s["id"] for s in both[1]["sources"]]
    assert both[0]["retrieval"] == {"mode": "tree", "scored": 201, "papers": 201, "shared": ask.TOP,
                                    "centroids": both[0]["retrieval"]["centroids"], "ms": both[0]["retrieval"]["ms"]}
    assert both[1]["retrieval"]["centroids"] == 0
    again = c.post("/api/ask", {**Q, "mode": "tree", "answer": False})[1]["retrieval"]
    assert again["centroids"] == both[0]["retrieval"]["centroids"] > 0     # of this search, not a running total


def test_saving_does_not_rebuild(served):
    httpd, c = served
    built(c)
    tree = httpd.app.index.held[0]
    pid = c.post("/api/ask", {**Q, "answer": False})[1]["sources"][0]["id"]
    assert c.post(f"/api/paper/{pid}/saved", {"saved": True})[0] == 200
    assert built(c)["tree"]["ready"] and httpd.app.index.held[0] is tree


def test_bad_requests(served):
    _, c = served
    for bad in ({"question": ""}, {"question": "  \n"}, {"question": "x" * 501}, {"question": 3}, {"mode": "both"},
                {"mode": ["tree"]}, {"answer": "yes"}, {"answer": 1}, {"mode": None}):
        status, out = c.post("/api/ask", {**Q, **bad})
        assert status == 400 and out["error"], bad
    assert c.post("/api/ask", {})[0] == 400
    assert c.post("/api/ask", {**Q, "question": "x" * 500 + "  ", "answer": False})[0] == 200
    assert c.post("/api/ask", {**Q, "question": "lone \ud800 surrogate", "answer": False})[0] == 200


def test_no_papers(tmp_path):
    Store(tmp_path / "r.db").db.close()
    with running(tmp_path / "r.db", {"embedder": None}) as httpd:
        c = Client(httpd.server_port)
        for mode in ("tree", "exact"):
            assert c.post("/api/ask", {**Q, "mode": mode})[0] == 404
        assert c.get("/api/ask")[1]["tree"] == {"ready": False, "papers": 0, "error": None}


@pytest.mark.parametrize("kwargs, status, message", [
    (None, 503, NOT_RUNNING), ({"status": 503, "body": {}}, 503, LOADING), ({"status": 500}, 502, UNUSABLE),
    ({"body": reply("")}, 502, UNUSABLE), ({"body": reply("[7]")}, 502, UNUSABLE),
    ({"body": reply(" [7].")}, 502, UNUSABLE), ({"delay": 10}, 504, "the model did not answer within 0.1 seconds")])
def test_model_failures(served, model, monkeypatch, capsys, kwargs, status, message):
    if kwargs is None:
        monkeypatch.setenv("RADAR_LLM_URL", closed_url())
    else:
        model(**kwargs)
    complete, waits = llm.complete, []

    def hurried(messages, max_tokens, timeout):
        waits.append(timeout)
        return complete(messages, max_tokens, 0.1 if status == 504 else 10)

    monkeypatch.setattr(llm, "complete", hurried)
    _, c = served
    got, out = c.post("/api/ask", Q)
    assert (got, out["error"], waits) == (status, message, [300])
    if status == 502:                       # the reason goes to the terminal, not to the page
        assert "the model" in capsys.readouterr().err
    monkeypatch.setattr(llm, "complete", complete)
    model()
    assert c.post("/api/ask", Q)[0] == 200                             # the lock was released


def how(client, mode="tree"):
    """Ask for the papers only -> (the mode that chose them, how many it scored)."""
    status, out = client.post("/api/ask", {**Q, "mode": mode, "answer": False})
    assert status == 200 and len(out["sources"]) == ask.TOP, out
    return out["retrieval"]["mode"], out["retrieval"]["scored"]


def test_a_question_starts_the_build_and_exact_answers_meanwhile(served, monkeypatch):
    release = threading.Event()
    real = Tree.build
    monkeypatch.setattr(Tree, "build", lambda *args: release.wait(10) and real(*args))
    httpd, c = served
    assert how(c, "exact") == ("exact", 201) and httpd.app.index.thread is None
    assert how(c) == ("exact", 201) and httpd.app.index.thread.is_alive()
    release.set()
    httpd.app.index.thread.join()
    assert how(c)[0] == "tree"


def test_failed_tree_build_is_said(served, monkeypatch, capsys):
    def fail(*args):
        raise MemoryError("no room")

    real = Tree.build
    monkeypatch.setattr(Tree, "build", fail)
    httpd, c = served
    c.get("/api/ask")
    httpd.app.index.thread.join()
    assert "MemoryError: no room" in capsys.readouterr().err        # the page does not show the reason
    assert c.get("/api/ask")[1]["tree"] == {"ready": False, "papers": 0, "error": "MemoryError: no room"}
    assert how(c) == ("exact", 201)
    monkeypatch.setattr(Tree, "build", real)
    pid = c.post("/api/ask", {**Q, "answer": False})[1]["sources"][0]["id"]
    with httpd.app.store.db as db:          # the vectors change: tried again, and the error goes
        db.execute("update paper set embedding=? where id=?", (httpd.app.search.embedder(["kw2"])[0].tobytes(), pid))
    c.get("/api/ask")
    httpd.app.index.thread.join()
    assert c.get("/api/ask")[1]["tree"] == {"ready": True, "papers": 201, "error": None}


def test_an_outdated_tree_answers_nothing(served, monkeypatch):
    monkeypatch.setattr(ask, "BEAM", 10 ** 6)
    httpd, c = served
    built(c)
    store, embed = httpd.app.store, httpd.app.search.embedder
    near = embed([PREFIX + Q["question"]])[0]

    def papers():
        out = c.post("/api/ask", {**Q, "mode": "tree", "answer": False})[1]
        return out["retrieval"]["mode"], [s["title"] for s in out["sources"]]

    release, real = threading.Event(), Tree.build
    monkeypatch.setattr(Tree, "build", lambda *args: release.wait(10) and real(*args))
    store.add_paper("2609.00001", "fresh", "", "2026-02-01", ["cs.IR"], embedding=near)
    with store.db as db:                    # and a revised text: the tree has to be built again
        db.execute("update paper set embedding=? where title=?", (embed(["kw2 revised"])[0].tobytes(), HOSTILE))
    mode, titles = papers()
    assert mode == "exact" and titles[0] == "fresh"
    assert c.get("/api/ask")[1]["tree"] == {"ready": False, "papers": 0, "error": None}
    release.set()
    httpd.app.index.thread.join()
    assert papers() == ("tree", titles)

    release.clear()                         # a removal
    with store.db as db:
        db.execute("delete from paper_category where paper_id=(select id from paper where title='fresh')")
        db.execute("delete from paper where title='fresh'")
    mode, titles = papers()
    assert mode == "exact" and "fresh" not in titles and len(titles) == ask.TOP
    release.set()
    httpd.app.index.thread.join()
    assert papers() == ("tree", titles)


def test_no_tree_is_built_while_a_sync_runs(served):
    httpd, c = served
    with lock(httpd.app.db_path):           # what a sync holds, from the page or a terminal
        assert c.get("/api/ask")[1]["tree"]["ready"] is False
        assert how(c) == ("exact", 201) and httpd.app.index.thread is None
    built(c)


def test_bad_model_address_is_said(served, monkeypatch):
    monkeypatch.setenv("RADAR_LLM_URL", "127.0.0.1:8766")
    _, c = served
    status, out = c.post("/api/ask", Q)
    assert (status, out["error"]) == (503, "RADAR_LLM_URL must be http on 127.0.0.1, localhost or ::1")


def meanwhile(work):
    """Run work in a thread -> (thread, list that receives its result)."""
    result = []
    thread = threading.Thread(target=lambda: result.append(work()))
    thread.start()
    return thread, result


def test_page_works_while_the_model_writes(served, model):
    requests = model(delay=1)
    _, c = served
    first, result = meanwhile(lambda: c.post("/api/ask", Q))
    while not requests:
        time.sleep(0.01)
    assert c.get("/api/map")[0] == 200
    assert c.post("/api/ask", {**Q, "answer": False})[0] == 200
    status, out = c.post("/api/ask", Q)
    assert status == 409 and out["error"]
    assert first.is_alive()
    first.join()
    assert result[0][0] == 200
    assert c.post("/api/ask", Q)[0] == 200


def test_page_works_while_the_model_is_asked_its_name(served, model):
    requests = model(delay=1)
    _, c = served
    first, result = meanwhile(lambda: c.get("/api/ask"))
    while not requests:
        time.sleep(0.01)
    assert c.get("/api/map")[0] == 200 and first.is_alive()
    first.join()
    assert result[0][0] == 200


def vectors_for(n, seed=0):
    v = np.random.default_rng(seed).standard_normal((n, 16)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def step(index, ids, vectors):
    index.get(ids, vectors)
    if index.thread:
        index.thread.join()
    tree = index.get(ids, vectors)
    if tree is not None:
        tree.check()
    return tree


def members(tree):
    return sorted(tree.route(np.ones(16, np.float32), 10 ** 6).tolist())


def test_index(monkeypatch, capsys):
    builds, real = [], Tree.build
    monkeypatch.setattr(Tree, "build", lambda ids, v: builds.append(list(ids)) or real(ids, v))
    all_ids, all_vectors = np.arange(1, 321), vectors_for(320)
    index = Index()
    ids, vectors = all_ids[:300], all_vectors[:300]
    first = step(index, ids, vectors)
    assert members(first) == ids.tolist() and builds == [ids.tolist()]

    assert step(index, ids.copy(), vectors.copy()) is first and len(builds) == 1     # reloaded, nothing changed

    grown = step(index, all_ids.copy(), all_vectors.copy())      # only new ids: inserted into a copy
    assert len(builds) == 1 and members(grown) == all_ids.tolist()
    assert grown is not first and members(first) == ids.tolist()

    removed = step(index, all_ids[1:], all_vectors[1:])
    assert len(builds) == 2 and members(removed) == all_ids[1:].tolist()

    changed = all_vectors[1:].copy()
    changed[0] = vectors_for(1, seed=1)[0]
    release = threading.Event()
    monkeypatch.setattr(Tree, "build", lambda ids, v: builds.append(list(ids)) or release.wait(10) and real(ids, v))
    assert index.get(all_ids[1:], changed) is None and index.held[0] is removed     # outdated: it answers nothing
    worker = index.thread
    assert index.get(all_ids[1:], changed) is None and index.thread is worker
    release.set()
    tree = step(index, all_ids[1:], changed)
    assert len(builds) == 3                             # a changed vector means a new tree
    assert tree.search(changed[0], 1, 10 ** 6)[0] == [(int(all_ids[1]), pytest.approx(1.0))]

    monkeypatch.setattr(Tree, "build", lambda ids, v: 1 / 0)
    assert step(index, all_ids[2:], changed[1:]) is None and index.held[0] is tree
    assert "ZeroDivisionError" in capsys.readouterr().err and index.error == "ZeroDivisionError: division by zero"
    failed = index.thread
    index.get(*index.seen)
    assert index.thread is failed       # not tried again until the vectors change
