"""The web page and its JSON API, on 127.0.0.1 only (ARCHITECTURE sections 8 and 9).

Writes only names, saved papers and the "seen" marker, through store. One database connection and one Search
serve every request, behind a lock. Paper text is untrusted: it leaves here only as JSON, and the page puts it
on screen as text."""
import base64
import hashlib
import json
import re
import sys
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .describe import centres, describe, stored_areas
from .search import Search
from .store import Store
from .sync import lock

PAGE_FILE = Path(__file__).with_name("index.html")
PER_PAGE = 50
SECONDARIES = 3             # a paper is secondary in at most this many topics,
MARGIN = 0.02               # each within this cosine of its own topic (ARCHITECTURE 2)
RESULTS = 20
MAX_BODY = 4096
MAX_NAME = 100
ARXIV_ID = re.compile(r"[a-z.\-]+/\d{7}|\d{4}\.\d{4,5}", re.I)


class Fail(Exception):
    def __init__(self, status, message, **extra):
        self.status, self.body = status, {"error": message, **extra}


def number(text):
    if not re.fullmatch(r"\d{1,15}", text):
        raise Fail(400, "not a number")
    return int(text)


class View:
    """The map in memory, rebuilt after any database change."""

    def __init__(self, store, search):
        self.store, self.search, self._stamp = store, search, None

    def stamp(self):
        db = self.store.db
        return db.execute("pragma data_version").fetchone()[0], db.total_changes

    def keep(self, before):
        """Our own writes touch no vector and no topic membership: what was current before one stays so."""
        after = before[0], self.store.db.total_changes      # data_version: another process's commits still count
        for cache in (self, self.search):
            if cache._stamp == before:
                cache._stamp = after

    def load(self):
        db, stamp = self.store.db, self.stamp()
        self.topics = self.store.topics()       # small, and renamed by us
        if stamp == self._stamp:
            return self
        ids, matrix = self.search._vectors()
        of = self.store.current()
        self.row = np.array([i for i, p in enumerate(ids.tolist()) if p in of], np.int64)
        self.ids, self.matrix = ids, matrix
        self.of = np.array([of[p] for p in ids[self.row].tolist()], np.int64)
        self.live, self.C, self.drifted, self.area = [], None, set(), {}
        if len(self.row):
            vectors = matrix[self.row]
            live, self.C = centres(self.of, vectors)
            self.live = live.tolist()
            start = db.execute("select id, start_centroid from topic where gone_rev is null").fetchall()
            start = {t: np.frombuffer(b, np.float32) for t, b in start}
            sim = self.C @ np.stack([start[t] for t in self.live]).astype(float).T
            self.drifted = {t for k, t in enumerate(self.live) if sim[k].max() > sim[k, k] + 1e-6}
            A = stored_areas(self.store, matrix.shape[1])
            if A is not None:
                self.area = dict(zip(self.live, (self.C @ A.T).argmax(1).tolist()))
        self._stamp = stamp
        return self

    def brief(self, t):
        """{id, name, renamed, phrases, central} of a topic, live or not."""
        name, label, gone = self.topics.get(t, (None, None, None))
        phrases, _, central = (label or "").partition("\n")
        return {"id": t, "name": name or phrases or (f"earlier topic {t}" if gone else f"Topic {t}"), "renamed": name is not None,
                "phrases": phrases, "central": central, "gone": gone is not None}

    def paper(self, row, new=()):
        t = row["topic_id"]
        a = row["arxiv_id"]
        return {"id": row["id"], "arxiv_id": a,
                "url": f"https://arxiv.org/abs/{a}" if ARXIV_ID.fullmatch(a) else None,
                "title": row["title"], "abstract": row["abstract"], "authors": row["authors"],
                "date": row["created"][:10], "saved": row["saved_at"] is not None, "new": row["id"] in new,
                "topic": None if t is None else {"id": t, "name": self.brief(t)["name"]}}

    def paper_list(self, ids, new=()):
        rows = self.store.papers(ids)
        return [self.paper(rows[i], new) for i in ids if i in rows]

    def secondary(self, t):
        """Ids of papers from other topics that also sit close to topic t, closest first."""
        k = self.live.index(t)
        vectors = self.matrix[self.row]
        own = np.searchsorted(self.live, self.of)
        mine = np.einsum("ij,ij->i", vectors, self.C[own])
        score = vectors @ self.C[k]
        near = np.flatnonzero((own != k) & (score >= mine - MARGIN))
        S = vectors[near] @ self.C.T
        S[np.arange(len(near)), own[near]] = -np.inf
        near = near[(S > score[near][:, None] + 1e-9).sum(1) < SECONDARIES]
        near = near[np.argsort(-score[near], kind="stable")]
        return self.ids[self.row][near].tolist()


class App:
    def __init__(self, db_path, embedder):
        self.store = Store(db_path, check_same_thread=False, timeout=30)
        self.search = Search(self.store, embedder)
        self.view = View(self.store, self.search)
        self.lock = threading.Lock()

    # -- reading ---------------------------------------------------------
    def briefing(self, query):
        v, seen = self.view, self.store.meta("seen_rev") or 0
        since = number(query["since"]) if "since" in query else seen
        new = self.store.new_since(since)
        of = dict(zip(v.ids[v.row].tolist(), v.of.tolist()))
        counts = {}
        for p in new:
            if p in of:
                counts[of[p]] = counts.get(of[p], 0) + 1
        changes = [{"kind": kind, "source": v.brief(a), "target": None if b is None else v.brief(b), "papers": n}
                   for _, kind, a, b, n in self.store.events(since)]
        return {"since": since, "latest": self.store.latest_revision(), "papers": len(of),
                "new_total": sum(counts.values()),
                "topics": [{**v.brief(t), "new": n} for t, n in sorted(counts.items(), key=lambda c: (-c[1], c[0]))],
                "changes": changes, "drifted": [v.brief(t) for t in sorted(v.drifted)],
                "followed": [dict(zip(("category", "since", "last_ok", "last_error"), r))
                             for r in self.store.follow_status()]}

    def map(self, query):
        v = self.view
        new = self.store.new_since(self.store.meta("seen_rev") or 0)
        of = dict(zip(v.ids[v.row].tolist(), v.of.tolist()))
        size, fresh = {}, {}
        for p, t in of.items():
            size[t] = size.get(t, 0) + 1
            fresh[t] = fresh.get(t, 0) + (p in new)
        areas = {}
        for t in v.live:
            areas.setdefault(v.area.get(t, 0), []).append(
                {**v.brief(t), "papers": size[t], "new": fresh[t], "drifted": t in v.drifted})
        out = []
        for a, topics in areas.items():
            topics.sort(key=lambda x: (-x["papers"], x["id"]))
            # an area is called after the first phrase of its largest topics
            words = dict.fromkeys(x["phrases"].split(", ")[0] for x in topics if x["phrases"])
            out.append({"title": ", ".join(list(words)[:3]) or "Topics", "topics": topics,
                        "papers": sum(x["papers"] for x in topics)})
        out.sort(key=lambda a: (-a["papers"], a["title"]))
        return {"areas": out, "papers": len(of), "topics": len(v.live)}

    def topic(self, t, query):
        v = self.view
        if t not in v.topics:
            raise Fail(404, "no such topic")
        events = self.store.events()
        if v.topics[t][2] is not None:       # gone: follow merges and dissolves to a live topic
            went = {a: b for _, kind, a, b, _ in events if kind != "split" and b is not None}
            step, seen = t, set()
            while step in went and step not in seen:
                seen.add(step)
                step = went[step]
            successor = v.brief(step) if step != t and step in v.live else None
            raise Fail(410, "this topic no longer exists", topic=v.brief(t), successor=successor)
        offset = number(query.get("offset", "0"))
        new = self.store.new_since(self.store.meta("seen_rev") or 0)
        ids = self.store.topic_paper_ids(t, PER_PAGE, offset)
        total = int((v.of == t).sum())
        secondary = v.secondary(t) if t in v.live else []
        lineage = {
            "split_from": [v.brief(a) for _, k, a, b, _ in events if k == "split" and b == t],
            "split_off": [v.brief(b) for _, k, a, b, _ in events if k == "split" and a == t],
            "absorbed": [v.brief(a) for _, k, a, b, _ in events if k != "split" and b == t]}
        return {"topic": v.brief(t), "drifted": t in v.drifted, "total": total, "offset": offset,
                "per_page": PER_PAGE, "papers": v.paper_list(ids, new), "lineage": lineage,
                "secondary_total": len(secondary), "secondary": v.paper_list(secondary[:PER_PAGE], new)}

    def find(self, query):
        q = query.get("q", "")
        try:
            found = self.search.search(q, RESULTS)
        except ValueError as e:
            if len(q) <= 500:
                raise
            raise Fail(400, str(e)) from None
        return {"query": q, "results": self.view.paper_list([p for p, _ in found])}

    def related(self, paper_id):
        rows = self.store.papers([paper_id])
        if not rows:
            raise Fail(404, "no such paper")
        near = [p for p, _ in self.search.related(paper_id, RESULTS)]
        return {"paper": self.view.paper(rows[paper_id]), "results": self.view.paper_list(near)}

    def get(self, path, query):
        with self.store.snapshot():
            self.view.load()
            if path == "/api/briefing":
                return self.briefing(query)
            if path == "/api/map":
                return self.map(query)
            if path == "/api/search":
                return self.find(query)
            if path == "/api/saved":
                return {"results": self.view.paper_list(self.store.saved_ids())}
            if m := re.fullmatch(r"/api/topic/(\d{1,15})", path):
                return self.topic(int(m[1]), query)
            if m := re.fullmatch(r"/api/paper/(\d{1,15})/related", path):
                return self.related(int(m[1]))
        raise Fail(404, "not found")

    # -- writing ---------------------------------------------------------
    def post(self, path, body):
        before = self.view.stamp()
        try:
            self.write(path, body)
        finally:
            self.view.keep(before)
        return {"ok": True}

    def write(self, path, body):
        if path == "/api/seen":
            revision = body.get("revision")
            if type(revision) is not int or not 0 <= revision < 2 ** 62:
                raise Fail(400, "revision must be a whole number")
            self.store.set_seen(revision)
        elif m := re.fullmatch(r"/api/paper/(\d{1,15})/saved", path):
            if type(body.get("saved")) is not bool:
                raise Fail(400, "saved must be true or false")
            try:
                self.store.set_saved(int(m[1]), body["saved"])
            except LookupError:
                raise Fail(404, "no such paper") from None
        elif m := re.fullmatch(r"/api/topic/(\d{1,15})/name", path):
            name = body.get("name")
            if not isinstance(name, (str, type(None))):
                raise Fail(400, "name must be text or null")
            name = " ".join((name or "").split()) or None          # empty: back to the automatic name
            if name and (len(name) > MAX_NAME or not name.isprintable()):
                raise Fail(400, f"a name has at most {MAX_NAME} printable characters")
            try:
                self.store.rename(int(m[1]), name)
            except ValueError:
                raise Fail(404, "no such live topic") from None
        else:
            raise Fail(404, "not found")


def page_and_policy():
    """The page, and a content policy that lets only its own two inline blocks run."""
    page = PAGE_FILE.read_bytes()
    policy = ["default-src 'none'", "connect-src 'self'", "img-src data:", "base-uri 'none'", "form-action 'none'",
              "frame-ancestors 'none'"]
    for tag, directive in ((b"script", "script-src"), (b"style", "style-src")):
        inner = page.split(b"<" + tag + b">", 1)[1].split(b"</" + tag + b">", 1)[0]
        policy.append(f"{directive} 'sha256-{base64.b64encode(hashlib.sha256(inner).digest()).decode()}'")
    return page, "; ".join(policy)


def server(db_path, embedder, port=8765):
    app = App(db_path, embedder)
    page, policy = page_and_policy()

    class Handler(BaseHTTPRequestHandler):
        timeout = 30
        server_version, sys_version = "radar", ""

        def log_message(self, *args):
            pass

        def send(self, status, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(data))),
                                ("Content-Security-Policy", policy), ("X-Content-Type-Options", "nosniff"),
                                ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
                                ("Cross-Origin-Resource-Policy", "same-origin")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def run(self, work):
            port = self.server.server_address[1]
            hosts = [f"{name}:{port}" for name in ("127.0.0.1", "localhost")]
            try:
                # a website that points its own name at 127.0.0.1 still sends that name as Host
                if self.headers.get_all("Host") is None or self.headers.get_all("Host")[0] not in hosts \
                        or len(self.headers.get_all("Host")) != 1:
                    raise Fail(403, "wrong Host")
                status, body = 200, work(hosts)
            except Fail as e:
                status, body = e.status, e.body
            except Exception:
                traceback.print_exc(file=sys.stderr)
                status, body = 500, {"error": "internal error; see the terminal running serve"}
            if isinstance(body, tuple):
                self.send(status, *body)
            else:
                self.send(status, body)

        def do_GET(self):
            def work(hosts):
                url = urllib.parse.urlsplit(self.path)
                if url.path == "/":
                    return page, "text/html"
                query = dict(urllib.parse.parse_qsl(url.query))
                with app.lock:
                    return app.get(url.path, query)
            self.run(work)

        def do_POST(self):
            def work(hosts):
                # only a same-origin script can send this type without a preflight, which is never granted
                if self.headers.get_content_type() != "application/json":
                    raise Fail(415, "send application/json")
                origin = self.headers.get("Origin")
                if origin is not None and origin not in [f"http://{h}" for h in hosts]:
                    raise Fail(403, "wrong Origin")
                length = number(self.headers.get("Content-Length", ""))
                if length > MAX_BODY:
                    raise Fail(413, "too large")
                try:
                    body = json.loads(self.rfile.read(length))
                except (ValueError, RecursionError):
                    raise Fail(400, "not JSON") from None
                if not isinstance(body, dict):
                    raise Fail(400, "send a JSON object")
                with app.lock:
                    return app.post(urllib.parse.urlsplit(self.path).path, body)
            self.run(work)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    httpd.app = app
    return httpd


def serve(db_path, embedder, port=8765):
    httpd = server(db_path, embedder, port)
    store = httpd.app.store
    # a database from before stage 4, or a sync that stopped early, has no labels yet
    if any(label is None and gone is None for _, label, gone in store.topics().values()):
        try:
            with lock(db_path):
                describe(store)
        except RuntimeError:
            print("a sync is running; topic names appear when it finishes", file=sys.stderr)
    embedder(["warm up"])       # load the model and the vectors now, not on the first request
    httpd.app.view.load()
    print(f"http://127.0.0.1:{httpd.server_address[1]}/  (Ctrl-C stops)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
