"""The app's endpoints and commands. No network: the sync child is a stand-in, the browser is not started."""
import socket
import sys
import threading
import time

import pytest

from radar import embed, launch, web
from radar.__main__ import main
from radar.sync import lock, locked
from tests.web_fixture import Client, build, running


@pytest.fixture
def served(tmp_path):
    path = tmp_path / "r.db"
    data = build(path, n=200)
    with running(path, data) as httpd:
        yield path, httpd, Client(httpd.server_port)


def stand_in(httpd, code):
    httpd.app.syncer.command = [sys.executable, "-c", code]


def wait_until_idle(client):
    for _ in range(200):
        status = client.get("/api/sync")[1]
        if not status["running"]:
            return status
        time.sleep(0.05)
    raise AssertionError("the sync never ended")


def test_manifest_and_icon(served):
    _, _, c = served
    status, headers, _ = c.raw("GET", "/icon.svg")
    assert status == 200 and headers["Content-Type"].startswith("image/svg+xml")
    assert c.get("/manifest.webmanifest")[1]["display"] == "standalone"
    assert "manifest-src 'self'" in c.raw("GET", "/")[1]["Content-Security-Policy"]
    assert c.get("/api/ping")[1]["app"] == "radar"


def test_a_page_left_early_is_not_an_error(served, capsys):
    _, httpd, c = served
    entered, go = threading.Event(), threading.Event()
    httpd.app.quick_get = lambda path: (entered.set(), go.wait(10), {"text": "x" * 5_000_000})[2]
    left = socket.create_connection(("127.0.0.1", httpd.server_port))
    left.sendall(f"GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{httpd.server_port}\r\n\r\n".encode())
    assert entered.wait(10)
    left.close()
    before = threading.active_count()
    go.set()
    for _ in range(200):
        if threading.active_count() < before:
            break
        time.sleep(0.05)
    assert threading.active_count() < before
    assert "Traceback" not in capsys.readouterr().err


def test_follow_sources_unfollow(served):
    path, _, c = served
    for body in ({"category": "../x"}, {"category": "cs.LG", "since": "nonsense"}, {"category": "cs.LG", "since": "9999d"},
                 {"category": "cs.LG", "since": "99999d"}, {"category": 3}):
        assert c.post("/api/follow", body)[0] == 400, body
    assert c.post("/api/follow", {"category": "cs.LG", "since": "30d"})[0] == 200
    assert c.post("/api/follow", {"category": "cs.LG"})[0] == 409

    followed = {f["category"]: f for f in c.get("/api/sources")[1]["followed"]}
    assert followed["cs.LG"]["papers"] == 0 and followed["cs.IR"]["only"] > 0
    pid = c.get("/api/search?q=hostile+zebrafish")[1]["results"][0]["id"]
    c.post(f"/api/paper/{pid}/saved", {"saved": True})
    ir = {f["category"]: f for f in c.get("/api/sources")[1]["followed"]}["cs.IR"]
    assert ir["saved"] == 1

    assert c.post("/api/unfollow", {"category": "cs.IR"})[0] == 400          # no confirmation
    assert c.post("/api/unfollow", {"category": "cs.XX", "confirm": True})[0] == 404
    with lock(path):
        assert c.post("/api/unfollow", {"category": "cs.IR", "confirm": True})[0] == 409
    before = c.get("/api/map")[1]["papers"]
    assert c.post("/api/unfollow", {"category": "cs.IR", "confirm": True})[0] == 200
    assert c.get("/api/map")[1]["papers"] == before - ir["only"]            # the view reloaded
    assert c.get("/api/saved")[1]["results"] == []
    assert c.get("/api/check")[1] == {"ok": True, "message": "ok"}


def test_sync_from_the_page(served):
    path, httpd, c = served
    assert c.get("/api/sync")[1]["running"] is False and c.get("/api/sync")[1]["last"] is None
    assert c.raw("POST", "/api/sync", {"Content-Type": "text/plain"}, b"{}")[0] == 415

    stand_in(httpd, "import time; time.sleep(1); print('1 fetched, 1 embedded, 1 placed')")
    assert c.post("/api/sync", {})[0] == 200
    assert c.post("/api/sync", {})[0] == 409
    assert c.get("/api/sync")[1]["running"] is True
    assert c.post("/api/unfollow", {"category": "cs.IR", "confirm": True})[0] == 409
    last = wait_until_idle(c)["last"]
    assert last["ok"] and last["message"] == "1 fetched, 1 embedded, 1 placed"

    stand_in(httpd, "import sys; sys.exit('radar: arXiv is down')")
    assert c.post("/api/sync", {})[0] == 200
    last = wait_until_idle(c)["last"]
    assert not last["ok"] and last["message"] == "radar: arXiv is down"

    with lock(path):                                                        # another process's sync
        assert c.get("/api/sync")[1]["running"] is True
        assert c.post("/api/sync", {})[0] == 409
    assert not locked(path)


def test_sync_needs_a_category(tmp_path):
    with running(tmp_path / "r.db", {"embedder": None}) as httpd:
        assert Client(httpd.server_port).post("/api/sync", {})[0] == 400


def test_slow_trends_do_not_block(served, monkeypatch):
    import radar.jobs
    _, httpd, c = served
    real = radar.jobs.brief
    monkeypatch.setattr(radar.jobs, "WAIT", 0.05)
    monkeypatch.setattr(radar.jobs, "brief", lambda store: time.sleep(1) or real(store))
    first = c.get("/api/briefing")[1]
    assert first["trends_pending"] and first["trends_reason"] == "Computing trends."
    httpd.app.computed.thread.join()
    assert not c.get("/api/briefing")[1]["trends_pending"]


def test_install_writes_a_launcher(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(embed, "download", lambda directory: None)
    assert main(["--db", str(tmp_path / "my radar.db"), "--model-dir", str(tmp_path / "m"), "install"]) == 0
    text = (tmp_path / "home/.local/share/applications/research-radar.desktop").read_text()
    assert f'"--db" "{tmp_path / "my radar.db"}"' in text and '"app" "--port" "8765"' in text
    assert "Terminal=false" in text and f"Path={launch.ROOT}" in text
    assert launch._quote('a"$%\\') == '"a\\\\"\\\\$%%\\\\\\\\"'


def test_app_reuses_a_running_server(served, monkeypatch):
    path, httpd, _ = served
    opened = []
    monkeypatch.setattr(launch, "open_window", opened.append)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: pytest.fail("started a second server"))
    launch.app(path, httpd.server_port)
    assert opened == [f"http://127.0.0.1:{httpd.server_port}/"]
    with pytest.raises(ValueError, match="already serves"):
        launch.app(path.with_name("other.db"), httpd.server_port)


def test_app_starts_the_server(tmp_path, monkeypatch):
    class Child:
        def poll(self):
            return 1
    started, answers = [], iter([None, None])
    monkeypatch.setattr(launch, "ping", lambda port: next(answers))
    monkeypatch.setattr(launch.subprocess, "Popen", lambda command, **k: started.append(command) or Child())
    with pytest.raises(RuntimeError, match="did not start"):
        launch.start_server(tmp_path / "r.db", 1234)
    assert started[0][-3:] == ["serve", "--port", "1234"]
    answers = iter([None, str(tmp_path / "r.db")])
    launch.start_server(tmp_path / "r.db", 1234)


def test_app_opens_chrome_as_a_window(monkeypatch):
    ran = []
    monkeypatch.setattr(launch.shutil, "which", lambda name: "/bin/chromium" if name == "chromium" else None)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda command, **k: ran.append(command))
    launch.open_window("http://127.0.0.1:1/")
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    monkeypatch.setattr(launch.webbrowser, "open", ran.append)
    launch.open_window("http://127.0.0.1:1/")
    assert ran == [["/bin/chromium", "--app=http://127.0.0.1:1/"], "http://127.0.0.1:1/"]


def test_server_answers_ping_while_still_loading(tmp_path):
    path, release = tmp_path / "r.db", threading.Event()
    data = build(path, n=200)

    class Slow:
        def __getattr__(self, name):
            return getattr(data["embedder"], name)

        def __call__(self, texts):
            release.wait(30)
            return data["embedder"](texts)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=web.serve, args=(path, Slow(), port), daemon=True).start()
    try:
        for _ in range(100):
            if found := launch.ping(port):
                break
            time.sleep(0.05)
        assert found == str(path.resolve())
    finally:
        release.set()
