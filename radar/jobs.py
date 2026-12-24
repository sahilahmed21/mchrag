"""Work the web page starts but must not wait for: the sync subprocess and the trends computation."""
import subprocess
import sys
import threading
import traceback
from pathlib import Path

from .brief import brief
from .store import Store
from .sync import locked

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
