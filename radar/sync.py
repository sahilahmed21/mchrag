"""The sync protocol (ARCHITECTURE section 6): fetch, embed, place; safe to kill at any point."""
import fcntl
import http.client
import re
from contextlib import contextmanager
from datetime import date, timedelta

from . import arxiv
from .describe import describe

BATCH = 32          # vectors per transaction
OVERLAP = 7         # days fetched again: arXiv announces some papers days after their timestamp


@contextmanager
def lock(db_path):
    with open(f"{db_path}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another sync or unfollow is running") from None
        yield


def locked(db_path):
    """True while another holder has the sync lock."""
    try:
        with lock(db_path):
            return False
    except RuntimeError:
        return True


def since_date(text):
    """'90d' or an ISO date -> ISO date."""
    if match := re.fullmatch(r"(\d{1,5})d", text):
        return (date.today() - timedelta(int(match[1]))).isoformat()
    return date.fromisoformat(text).isoformat()


def fetch(store, get=arxiv.http_get, size=arxiv.PAGE):
    """Returns how many papers need a new vector. Stops at the first category that fails."""
    fresh = 0
    for category, since, cursor in store.followed():
        start = since
        if cursor:
            start = max(since, (date.fromisoformat(cursor[:10]) - timedelta(OVERLAP)).isoformat() + cursor[10:])
        start = re.sub(r"\D", "", start).ljust(12, "0")[:12]
        try:
            for papers in arxiv.pages(category, start, get, size):
                fresh += store.save_page(category, since, papers, max(p.updated for p in papers))
        except (OSError, ValueError, http.client.HTTPException) as e:
            store.fetch_failed(category, f"{type(e).__name__}: {e}")
            raise
        store.fetch_ok(category)
    store.mark_fetched()
    return fresh


def embed(store, embedder):
    done = 0
    while rows := store.to_embed(BATCH):
        vectors = embedder([f"{title}\n{abstract}" for _, title, abstract in rows])
        store.save_vectors(embedder.id, [(r[0], v) for r, v in zip(rows, vectors)])
        done += len(rows)
    return done


def place(store):
    ids = store.unplaced()
    store.place(store.load_map(), ids)
    store.mark_placed()
    return len(ids)


def sync(store, db_path, embedder, get=arxiv.http_get, size=arxiv.PAGE):
    """Returns counts. A fetch that fails is not placed; the next sync fetches the rest and places it."""
    with lock(db_path):
        store.check_model(embedder.id)
        done = {"fetched": 0, "embedded": 0, "placed": 0}

        def finish():
            if store.unplaced_fetch():
                done["embedded"] += embed(store, embedder)
                done["placed"] += place(store)

        finish()
        done["fetched"] = fetch(store, get, size)
        finish()
        describe(store)
    return done
