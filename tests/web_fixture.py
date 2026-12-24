"""A small database built through the real sync with the offline arXiv, and a server on a free port."""
import http.client
import json
import threading
from contextlib import contextmanager

from radar.store import Store
from radar.sync import sync
from radar.web import server
from tests.fake_arxiv import FakeEmbedder, source, world

HOSTILE = '<img src=x onerror="document.title=\'owned\'">  hostile zebrafish'.replace("  ", " ")


class Embedder(FakeEmbedder):
    """Also takes search queries: the last kwN or any word gives the direction."""

    def __call__(self, texts):
        out = []
        for text in texts:
            word = next((w for w in text.split() if w.startswith("kw") and w[2:].isdigit()), "kw0")
            out.append(super().__call__([word + " " + text])[0])
        return out


def build(path, n=600):
    embedder = Embedder()

    def run(stage):
        store = Store(path, budget=12)
        for category in ("cs.CL", "cs.IR"):
            store.follow(category, "2026-01-01")
        sync(store, path, embedder, get=source(world(stage, n)), size=200)
        store.db.close()

    import radar.arxiv
    delay, radar.arxiv.DELAY = radar.arxiv.DELAY, 0
    run(1)
    store = Store(path)
    store.add_paper("javascript:alert(1)", HOSTILE, "<script>document.title='owned'</script> hostile", "2026-01-06",
                    ["cs.IR"], embedding=embedder(["kw1 hostile"])[0])
    store.place(store.load_map(), store.unplaced())
    gone = store.db.execute("select source_id from topic_event where kind in ('merge','dissolve')"
                            " and target_id in (select id from topic where gone_rev is null)").fetchone()
    store.db.close()

    def sync_more(stage):
        radar.arxiv.DELAY = 0
        try:
            run(stage)
        finally:
            radar.arxiv.DELAY = delay

    radar.arxiv.DELAY = delay
    return {"embedder": embedder, "sync": sync_more, "gone": gone and gone[0]}


@contextmanager
def running(path, data):
    httpd = server(path, data["embedder"], port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.app.store.db.close()


class Client:
    def __init__(self, port):
        self.port = port

    def raw(self, method, url, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request(method, url, body, headers or {})
            r = conn.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            conn.close()

    def get(self, url):
        status, _, body = self.raw("GET", url)
        return status, json.loads(body)

    def post(self, url, value):
        status, _, body = self.raw("POST", url, {"Content-Type": "application/json"}, json.dumps(value).encode())
        return status, json.loads(body)
