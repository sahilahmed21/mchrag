"""Stage 4 smoke test: serve a fixture database on a real port and exercise every endpoint and every rule of
ARCHITECTURE section 9. The stage's acceptance ("you use it for one week") is a human one: not tested here.

    OMP_NUM_THREADS=4 .venv/bin/python gates/stage4.py
"""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.web_fixture import HOSTILE, Client, build, running  # noqa: E402

FAILED = []


def check(name, ok):
    print(("  ok    " if ok else "  FAIL  ") + name)
    if not ok:
        FAILED.append(name)


def main():
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.db"
        data = build(path)
        with running(path, data) as app_server:
            c = Client(app_server.server_address[1])
            print("page")
            status, headers, body = c.raw("GET", "/")
            check("page served", status == 200 and b"<main" in body)
            check("policy: nothing but its own two inline blocks",
                  "default-src 'none'" in headers["Content-Security-Policy"]
                  and "unsafe" not in headers["Content-Security-Policy"])
            page = body.decode()
            check("page never parses strings as HTML", not any(
                w in page for w in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(")))

            print("endpoints")
            _, b = c.get("/api/briefing")
            check("briefing: all papers new before 'seen'", b["new_total"] == b["papers"] > 500
                  and sum(t["new"] for t in b["topics"]) == b["new_total"])
            check("briefing: split, merge or dissolve listed", len(b["changes"]) > 0)
            _, m = c.get("/api/map")
            topics = [t for a in m["areas"] for t in a["topics"]]
            check("map: areas -> topics, every paper once", sum(t["papers"] for t in topics) == m["papers"] == b["papers"])
            check("map: topics labelled", all(t["phrases"] and t["central"] for t in topics))
            tid = max(topics, key=lambda t: t["papers"])["id"]
            _, t = c.get(f"/api/topic/{tid}")
            check("topic: papers, total, lineage", t["papers"] and t["total"] >= len(t["papers"])
                  and set(t["lineage"]) == {"split_from", "split_off", "absorbed"})
            _, t2 = c.get(f"/api/topic/{tid}?offset={len(t['papers'])}")
            check("topic: paging", not {p["id"] for p in t["papers"]} & {p["id"] for p in t2["papers"]})
            check("topic: secondary papers come from other topics",
                  any(c.get(f"/api/topic/{x['id']}")[1]["secondary"] for x in topics)
                  and all(p["topic"]["id"] != tid for p in t["secondary"]))
            gone = data["gone"]
            status, g = c.get(f"/api/topic/{gone}")
            check("gone topic: 410 with its successor", status == 410 and g["successor"]["id"] in {x["id"] for x in topics})
            check("unknown topic: 404", c.get("/api/topic/99999")[0] == 404)
            _, s = c.get("/api/search?q=kw3+paper")
            check("search finds", len(s["results"]) > 0)
            check("search: 500 characters allowed, 501 refused",
                  c.get("/api/search?q=" + "a" * 500)[0] == 200 and c.get("/api/search?q=" + "a" * 501)[0] == 400)
            pid = s["results"][0]["id"]
            _, r = c.get(f"/api/paper/{pid}/related")
            check("related: others, never itself", r["results"] and pid not in [p["id"] for p in r["results"]])
            check("unknown paper: 404", c.get("/api/paper/999999/related")[0] == 404)

            print("writes, each safe to repeat")
            for _ in range(2):
                ok = c.post(f"/api/topic/{tid}/name", {"name": "  My   topic "})[0] == 200
            check("rename", ok and c.get(f"/api/topic/{tid}")[1]["topic"]["name"] == "My topic")
            for _ in range(2):
                ok = c.post(f"/api/paper/{pid}/saved", {"saved": True})[0] == 200
            check("save", ok and [p["id"] for p in c.get("/api/saved")[1]["results"]] == [pid])
            for _ in range(2):
                ok = c.post("/api/seen", {"revision": b["latest"]})[0] == 200
            check("seen: nothing new afterwards", ok and c.get("/api/briefing")[1]["new_total"] == 0)
            check("seen: since= still answers", c.get("/api/briefing?since=0")[1]["new_total"] == b["papers"])

            print("sync while serving")
            data["sync"](2)
            _, after = c.get("/api/briefing")
            check("new papers appear, only the new ones", 0 < after["new_total"] <= 150)
            now = [x for a in c.get("/api/map")[1]["areas"] for x in a["topics"]]
            named = [x for x in now if x["renamed"]]
            check("sync kept the typed name", [x["name"] for x in named] == ["My topic"])
            check("sync kept saved", [p["id"] for p in c.get("/api/saved")[1]["results"]] == [pid])
            check("unsave", c.post(f"/api/paper/{pid}/saved", {"saved": False})[0] == 200
                  and c.get("/api/saved")[1]["results"] == [])
            errors = []

            def hammer():
                try:
                    for _ in range(10):
                        assert c.get("/api/map")[0] == 200
                        assert c.post("/api/seen", {"revision": 1})[0] == 200
                except Exception as e:
                    errors.append(repr(e))

            threads = [threading.Thread(target=hammer) for _ in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            check("60 reads and writes from 6 threads", not errors)

            print("security (section 9)")
            port = app_server.server_address[1]
            check("listens on 127.0.0.1 only", app_server.server_address[0] == "127.0.0.1")
            for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}"):
                check(f"GET with Host {host.replace(str(port), 'PORT')}: 403",
                      c.raw("GET", "/api/map", {"Host": host})[0] == 403)
            check("page with a wrong Host: 403", c.raw("GET", "/", {"Host": "evil.example"})[0] == 403)
            check("localhost is allowed", c.raw("GET", "/api/map", {"Host": f"localhost:{port}"})[0] == 200)
            check("POST with a wrong Host: 403",
                  c.raw("POST", "/api/seen", {"Host": "evil.example", "Content-Type": "application/json"},
                        b'{"revision":1}')[0] == 403)
            for kind in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
                check(f"POST {kind}: 415", c.raw("POST", "/api/seen", {"Content-Type": kind}, b'{"revision":1}')[0] == 415)
            check("POST from another Origin: 403",
                  c.raw("POST", "/api/seen", {"Content-Type": "application/json", "Origin": "http://evil.example"},
                        b'{"revision":1}')[0] == 403)
            check("no CORS grant to a preflight", "Access-Control-Allow-Origin" not in c.raw("OPTIONS", "/api/seen")[1])
            bad = {"not JSON": b"{", "a list": b"[1]", "deep": b"[" * 3000, "too large": b'{"a":"' + b"x" * 5000 + b'"}'}
            for label, body in bad.items():
                status = c.raw("POST", "/api/seen", {"Content-Type": "application/json"}, body)[0]
                check(f"POST {label}: refused", status in (400, 413))
            check("wrong types refused", [c.post(u, v)[0] for u, v in (
                ("/api/seen", {"revision": "1"}), (f"/api/paper/{pid}/saved", {"saved": "yes"}),
                (f"/api/topic/{tid}/name", {"name": 5}), (f"/api/topic/{tid}/name", {"name": "x" * 101}))] == [400] * 4)
            check("text is returned as data, never as a page", all(
                c.raw("GET", u)[1]["Content-Type"].startswith("application/json")
                and c.raw("GET", u)[1]["X-Content-Type-Options"] == "nosniff"
                for u in ("/api/search?q=hostile", "/api/map")))
            _, h = c.get("/api/search?q=hostile+zebrafish")
            hostile = [p for p in h["results"] if p["title"] == HOSTILE]
            check("hostile title comes back unchanged", bool(hostile))
            every = [p for p in h["results"] + t["papers"] + r["results"]]
            check("links are https arxiv.org or absent",
                  all(p["url"] is None or p["url"].startswith("https://arxiv.org/abs/") for p in every))
            check("a bad arXiv id gets no link", any(p["url"] is None for p in h["results"]))
            for url in ("/radar/web.py", "/../README.md", "/%2e%2e/radar.db", "/index.html"):
                check(f"no file serving: {url}", c.raw("GET", url)[0] == 404)
    print(f"time {time.time() - start:.0f} s")
    print("GATE stage4:", "FAIL " + str(FAILED) if FAILED else "PASS (smoke only; acceptance is one week of use)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
