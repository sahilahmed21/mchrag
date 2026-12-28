"""Work the web page starts but must not wait for: the sync subprocess, the trends computation and the routing tree."""
import copy
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import numpy as np

from .brief import brief
from .store import Store
from .sync import locked
from .tree import Tree

ROOT = Path(__file__).resolve().parent.parent
WAIT = 1.0      # seconds a request waits for new trends before answering "computing"


class Syncer:
    """`python -m radar sync` as a child in its own session, so it outlives the server. The log beside the
    database is the only record of how it ended, so it survives a restart."""

    def __init__(self, db_path, model_dir=None):
        self.db_path, self.log = db_path, Path(f"{db_path}.sync.log")
        model = ["--model-dir", str(Path(model_dir).resolve())] if model_dir else []
        self.command = [sys.executable, "-m", "radar", "--db", str(Path(db_path).resolve()), *model, "sync"]
        self.child = None
        self.lock = threading.RLock()

    def running(self):
        """True for our child, or whoever else holds the file lock."""
        with self.lock:
            if self.child is not None and self.child.poll() is None:
                return True             # probing the lock now could make the child find it taken
            return locked(self.db_path)

    def start(self):
        with self.lock:
            if self.running():
                raise RuntimeError("a sync is already running")
            with open(self.log, "wb") as out:
                self.child = subprocess.Popen(self.command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                              stderr=subprocess.STDOUT, start_new_session=True)

    def last(self):
        """How the last sync started here ended: {ok, message, finished}, or None."""
        try:
            finished = self.log.stat().st_mtime
            with open(self.log, "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 4096))
                lines = f.read().decode("utf-8", "replace").strip().splitlines()
        except FileNotFoundError:
            return None
        line = lines[-1] if lines else "the sync stopped before finishing"
        return {"ok": line.endswith(" placed"), "message": line[:500], "finished": int(finished)}


class Trends:
    """brief() can take a minute, so one thread with its own connection computes it. Until it is done, get()
    returns the previous result."""

    def __init__(self, db_path):
        self.db_path, self.key, self.value, self.thread = db_path, None, None, None

    def get(self, key):
        """(result or None, still computing). The caller serialises calls."""
        if key != self.key and not (self.thread and self.thread.is_alive()):
            self.thread = threading.Thread(target=self._run, args=(key,), daemon=True)
            self.thread.start()
            self.thread.join(WAIT)
        return self.value, key != self.key

    def _run(self, key):
        try:
            store = Store(self.db_path, timeout=30)
            try:
                value = brief(store)
            finally:
                store.db.close()
        except Exception as e:      # shown on the page; tried again when the data changes
            traceback.print_exc(file=sys.stderr)
            value = {"reason": f"Trends could not be computed: {e}", "growing": [], "emerging": []}
        self.value, self.key = value, key


class Index:
    """The routing tree over all papers, kept in step with their vectors by one thread. A tree of older vectors
    answers nothing: it is only what new papers are inserted into. The arrays are compared by identity first:
    Search replaces them, never edits. busy(): a sync is running, so a tree would be outdated before it is done."""

    def __init__(self, busy=lambda: False):
        self.busy = busy
        self.held = None        # (tree, ids, vectors) of the finished tree
        self.seen = None        # (ids, vectors) last dealt with, whether or not that worked
        self.error = None       # why the last build failed
        self.thread = None

    def get(self, ids, vectors):
        """The tree of exactly these vectors, or None while there is none. The caller serialises calls."""
        new = self.seen is None or self.seen[0] is not ids or self.seen[1] is not vectors
        if len(ids) and new and not (self.thread and self.thread.is_alive()):
            if self.held and np.array_equal(ids, self.held[1]) and np.array_equal(vectors, self.held[2]):
                self.held, self.seen, self.error = (self.held[0], ids, vectors), (ids, vectors), None
            elif not self.busy():
                self.thread = threading.Thread(target=self._run, args=(ids, vectors), daemon=True)
                self.thread.start()
        held = self.held
        return held[0] if held and held[1] is ids and held[2] is vectors else None

    def _run(self, ids, vectors):
        try:
            tree = None
            if self.held:
                old, old_ids, old_vectors = self.held
                there = np.isin(ids, old_ids)       # both sorted by id, so the kept rows line up
                if there.sum() == len(old_ids) and np.array_equal(vectors[there], old_vectors):
                    tree = copy.deepcopy(old)       # held stays whole if an insert fails
                    for i, vector in zip(ids[~there].tolist(), vectors[~there]):
                        tree.insert(i, vector)
            if tree is None:
                tree = Tree.build(ids.tolist(), vectors)
            self.held, self.error = (tree, ids, vectors), None
        except Exception as e:      # tried again when the vectors are read again
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc(file=sys.stderr)
        self.seen = ids, vectors
