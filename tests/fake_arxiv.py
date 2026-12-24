"""An offline arXiv and embedder for tests and gates: deterministic, same XML shape as the real API."""
import hashlib
import random
import urllib.parse
from datetime import datetime, timedelta
from xml.sax.saxutils import escape

import numpy as np

CATS = ["cs.CL", "cs.IR"]
START = datetime(2026, 1, 5)


def paper(i, when, topic, rng):
    cats = [CATS[i % 2]] + ([CATS[1 - i % 2]] if i % 7 == 0 else [])
    return {"id": f"2601.{i:05d}", "v": 1, "title": f"kw{topic} paper {i} v1", "abs": f"about <{topic}> & {rng.random()}",
            "created": when, "updated": when, "cats": cats}


def world(stage, n=600, more=150, seed=1):
    """stage 1: n papers over 20 weeks. stage 2: more papers over 4 more weeks, and revisions of old ones."""
    rng = random.Random(seed)
    step = timedelta(days=140) / n
    papers = [paper(i, START + step * i, rng.randrange(6), rng) for i in range(n)]
    if stage == 2:
        later = START + timedelta(days=141)
        for i in range(n, n + more):     # new subjects, so that topics split and merge
            papers.append(paper(i, later + timedelta(days=28) / more * (i - n), rng.randrange(4, 10), rng))
        for k, i in enumerate(rng.sample(range(n), 60)):
            p = papers[i]
            p.update(v=2, updated=later + timedelta(hours=k * 7))
            if k % 3:                    # two thirds change their text, the rest only the version
                p.update(title=f"kw{rng.randrange(10)} paper {i} v2")
    return papers


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def feed(entries, total):
    body = "".join(
        f"<entry><id>http://arxiv.org/abs/{p['id']}v{p['v']}</id><published>{stamp(p['created'])}</published>"
        f"<updated>{stamp(p['updated'])}</updated><title>{escape(p['title'])}</title>"
        f"<summary>{escape(p['abs'])}</summary><author><name>A. Author</name></author>"
        + "".join(f'<category term="{c}"/>' for c in p["cats"]) + "</entry>" for p in entries)
    return ('<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
            f"<opensearch:totalResults>{total}</opensearch:totalResults>{body}</feed>").encode()


def source(papers):
    """A stand-in for arxiv.http_get."""
    def get(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        category = q["search_query"].split()[0].removeprefix("cat:")
        since = q["search_query"].split("[")[1].split()[0]
        hits = sorted((p for p in papers if category in p["cats"] and f"{p['updated']:%Y%m%d%H%M}" >= since),
                      key=lambda p: (p["updated"], p["id"]))
        start = int(q["start"])
        return feed(hits[start:start + int(q["max_results"])], len(hits))
    return get


class FakeEmbedder:
    id = "fake"

    def __init__(self, tick=lambda: None):
        self.tick = tick

    def __call__(self, texts):
        out = []
        for text in texts:
            self.tick()
            topic = int(text.split()[0].removeprefix("kw"))
            noise = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big"))
            v = np.random.default_rng(topic).standard_normal(16) + 0.7 * noise.standard_normal(16)
            out.append(v / np.linalg.norm(v))
        return np.array(out, np.float32)


def dump(db):
    """Every row of every table that matters, for comparing two databases (times of day left out)."""
    q = {"paper": "select id, arxiv_id, version, title, abstract, created, hex(embedding), topic_id from paper",
         "category": "select * from paper_category",
         "followed": "select category, since, cursor, last_error from followed",
         "meta": "select * from meta", "revision": "select id, kind from revision",
         "placement": "select * from placement", "event": "select * from topic_event",
         "topic": "select id, born_rev, gone_rev, hex(start_centroid) from topic",
         "history": "select topic_id, revision, papers, hex(centroid) from topic_history"}
    return {k: sorted(db.execute(s).fetchall(), key=repr) for k, s in q.items()}
