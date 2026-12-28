"""The local model's client against a fake server, and `radar llm` without a download or a llama-server."""
import hashlib
import io
import json
import socket
import tarfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from radar import __main__, llm

ASK = [{"role": "user", "content": "why?"}]


def reply(text="Because.", finish="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "model": "qwen3-4b", "usage": {"prompt_tokens": 12}}


@contextmanager
def fake_llm(body=None, status=200, delay=0):
    """A stand-in for llama-server. Yields (url, requests): requests collects (method, path, JSON body or None).

    body is the chat reply (a dict, or bytes sent as they are); /v1/models names one model unless status is not 200."""
    requests, done = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            requests.append((self.command, self.path, json.loads(sent) if sent else None))
            done.wait(delay)
            answer = body if body is not None else reply()
            if self.path == "/v1/models" and status == 200 and body is None:
                answer = {"data": [{"id": "qwen3-4b"}]}
            data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass        # the client gave up

        do_POST = do_GET

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", requests
    finally:
        done.set()
        httpd.shutdown()
        httpd.server_close()


def closed_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def test_good_reply_and_request(monkeypatch):
    with fake_llm() as (url, requests):
        monkeypatch.setenv("RADAR_LLM_URL", url)
        out = llm.complete(ASK, 50)
        assert llm.ready() == "qwen3-4b"
    assert 0 <= out.pop("seconds") < 5
    assert out == {"text": "Because.", "model": "qwen3-4b", "cut": False, "prompt_tokens": 12}
    assert requests == [("POST", "/v1/chat/completions", {"messages": ASK, "max_tokens": 50, "temperature": 0,
                                                          "seed": 0, "cache_prompt": False, "stream": False}),
                        ("GET", "/v1/models", None)]


def test_cut_reply(monkeypatch):
    with fake_llm(reply(finish="length")) as (url, _):
        monkeypatch.setenv("RADAR_LLM_URL", url)
        assert llm.complete(ASK, 1)["cut"] is True


@pytest.mark.parametrize("kwargs, error", [
    ({"status": 503, "body": {"error": {"message": "Loading model"}}}, llm.Unavailable),
    ({"status": 500}, llm.Failed),
    ({"status": 302}, llm.Failed),
    ({"body": b"<html>"}, llm.Failed),
    ({"body": []}, llm.Failed),
    ({"body": {"choices": []}}, llm.Failed),
    ({"body": reply("")}, llm.Failed),
    ({"body": reply(" \n")}, llm.Failed),
    ({"body": reply(None)}, llm.Failed),
])
def test_bad_replies(monkeypatch, kwargs, error):
    with fake_llm(**kwargs) as (url, _):
        monkeypatch.setenv("RADAR_LLM_URL", url)
        with pytest.raises(error):
            llm.complete(ASK, 50)
        assert llm.ready() is None


@pytest.mark.parametrize("loading, message", [
    (False, "The local model is not running. Start it with: python -m radar llm"),
    (True, "The local model is still loading. Try again in a moment.")])
def test_unavailable_says_what_to_do(monkeypatch, loading, message):
    with fake_llm(status=503, body={}) as (url, _):
        monkeypatch.setenv("RADAR_LLM_URL", url if loading else closed_url())
        with pytest.raises(llm.Unavailable) as e:
            llm.complete(ASK, 50)
    assert str(e.value) == message


def test_slow_reply(monkeypatch):
    with fake_llm(delay=10) as (url, _):
        monkeypatch.setenv("RADAR_LLM_URL", url)
        with pytest.raises(llm.TimedOut):
            llm.complete(ASK, 50, timeout=0.1)
        start = time.monotonic()
        assert llm.ready() is None
        assert time.monotonic() - start < 2


def test_nothing_listening(monkeypatch):
    monkeypatch.setenv("RADAR_LLM_URL", closed_url())
    with pytest.raises(llm.Unavailable):
        llm.complete(ASK, 50)
    assert llm.ready() is None


@pytest.mark.parametrize("url", ["https://127.0.0.1:8766", "http://example.com", "http://10.0.0.2:8766",
                                 "http://127.0.0.1@example.com", "http://localhost.example.com", "127.0.0.1:8766",
                                 "http://127.0.0.1:port", "http://127.0.0.1:99999", "http://["])
def test_only_this_computer(monkeypatch, url):
    def connect(*args, **kwargs):
        raise AssertionError("tried to connect")

    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.setenv("RADAR_LLM_URL", url)
    with pytest.raises(llm.Unavailable, match="RADAR_LLM_URL must be http"):
        llm.complete(ASK, 50)
    assert llm.ready() is None


@pytest.mark.parametrize("url, address", [(None, ("127.0.0.1", 8766)), ("http://localhost:9/", ("localhost", 9)),
                                          ("http://[::1]:9", ("::1", 9)), ("http://[::1]", ("::1", 80))])
def test_accepted_addresses(monkeypatch, url, address):
    seen = []

    def connect(where, *args, **kwargs):
        seen.append(where)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.delenv("RADAR_LLM_URL", raising=False)
    if url:
        monkeypatch.setenv("RADAR_LLM_URL", url)
    with pytest.raises(llm.Unavailable):
        llm.complete(ASK, 50)
    assert seen == [address]


def test_no_proxy(monkeypatch):
    with fake_llm() as (url, _):
        monkeypatch.setenv("RADAR_LLM_URL", url)
        for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, closed_url())
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        assert llm.complete(ASK, 50)["text"] == "Because."


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A Linux x86-64 with nothing fetched: downloads come from memory and execv only records."""
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"llama-{llm.BUILD}/llama-server")
        info.mode = 0o755
        tar.addfile(info, io.BytesIO())
    served = {llm.PROGRAM_URL: packed.getvalue()}
    models = {}
    for name, (file, url, _, size) in llm.MODELS.items():
        served[url] = name.encode()
        models[name] = file, url, hashlib.sha256(name.encode()).hexdigest(), size
    fetched, ran = [], []

    def retrieve(url, path):
        fetched.append(url)
        path.write_bytes(served[url])

    monkeypatch.setattr(llm.urllib.request, "urlretrieve", retrieve)
    monkeypatch.setattr(llm.os, "execv", lambda program, args: ran.append((program, args)))
    monkeypatch.setattr(llm.sys, "platform", "linux")
    monkeypatch.setattr(llm.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(llm, "PROGRAM_DIR", tmp_path / "program")
    monkeypatch.setattr(llm, "MODELS", models)
    monkeypatch.setattr(llm, "PROGRAM_SHA", hashlib.sha256(packed.getvalue()).hexdigest())
    monkeypatch.delenv("RADAR_LLAMA_SERVER", raising=False)
    monkeypatch.setenv("RADAR_LLM_DIR", str(tmp_path / "model"))
    return {"served": served, "fetched": fetched, "ran": ran, "tmp": tmp_path}


def test_run_fetches_once_and_builds_the_command(machine, capsys):
    llm.run(1234)
    llm.run(1234)
    assert machine["fetched"] == [llm.PROGRAM_URL, llm.MODELS["qwen3.5-4b"][1]]
    program = str(machine["tmp"] / "program" / f"llama-{llm.BUILD}" / "llama-server")
    model = str(machine["tmp"] / "model" / "Qwen3.5-4B-Q4_K_M.gguf")
    command = (program, [program, "-m", model, "--alias", "qwen3.5-4b", "--host", "127.0.0.1", "--port", "1234",
                         "-c", "8192", "-ub", "128", "-np", "1", "--reasoning", "off", "--no-ui", "--no-slots",
                         "--cors-origins", "localhost", "--offline"])
    assert machine["ran"] == [command, command]
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and "30 MB" in out[0] and "3.0 GB" in out[1]
    assert sorted(p.name for p in (machine["tmp"] / "program").iterdir()) == [f"llama-{llm.BUILD}"]


def test_run_takes_the_benchmark_model(machine):
    llm.run(1, "qwen3-4b")
    args = machine["ran"][0][1]
    assert args[2].endswith("/Qwen3-4B-Q4_K_M.gguf") and args[args.index("--alias") + 1] == "qwen3-4b"
    assert machine["fetched"][1] == llm.MODELS["qwen3-4b"][1]


@pytest.mark.parametrize("url", [llm.MODELS[llm.MODEL][1], llm.PROGRAM_URL])
def test_run_refuses_a_wrong_checksum(machine, url):
    machine["served"][url] = b"tampered"
    with pytest.raises(ValueError, match="checksum"):
        llm.run(1234)
    assert not machine["ran"]
    assert not [p for p in machine["tmp"].rglob("*") if p.is_file() and p.read_bytes() == b"tampered"]


def test_run_takes_the_directory_and_program_it_is_given(machine, monkeypatch):
    monkeypatch.setenv("RADAR_LLAMA_SERVER", "/opt/llama-server")
    llm.run(1, directory=machine["tmp"] / "other")
    (program, args), = machine["ran"]
    assert program == "/opt/llama-server" and args[2] == str(machine["tmp"] / "other" / llm.MODELS[llm.MODEL][0])
    assert machine["fetched"] == [llm.MODELS[llm.MODEL][1]]


def test_run_on_other_systems(machine, monkeypatch):
    monkeypatch.setattr(llm.sys, "platform", "darwin")
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="install llama.cpp"):
        llm.run(1)
    assert not machine["fetched"]
    monkeypatch.setattr(llm.shutil, "which", lambda name: f"/usr/local/bin/{name}")
    llm.run(1)
    assert machine["ran"][0][0] == "/usr/local/bin/llama-server"


def test_command(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(llm, "run", lambda port, name: ran.append((port, name)))
    assert __main__.main(["--db", str(tmp_path / "x.db"), "llm"]) == 0
    assert __main__.main(["llm", "--port", "9", "--model", "qwen3-4b"]) == 0
    assert ran == [(8766, "qwen3.5-4b"), (9, "qwen3-4b")]
    assert not list(tmp_path.iterdir())     # no database is opened
