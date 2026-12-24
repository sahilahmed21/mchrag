"""Stage 2 gate: 100 kill -9 interruptions of sync give the same database as a clean run; a second sync
changes nothing. Offline: fake arXiv and fake embedder (tests/fake_arxiv.py)."""
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from radar import arxiv                                    # noqa: E402
from radar.store import Store                              # noqa: E402
from radar.sync import sync                                # noqa: E402
from tests.fake_arxiv import CATS, FakeEmbedder, dump, source, world   # noqa: E402

KILLS, PHASES, SIZE, BUDGET = 100, ("fetch", "embed", "place"), 50, 8


def phase():
    f = sys._getframe()
    while f:
        if f.f_code.co_filename.endswith("radar/sync.py") and f.f_code.co_name in PHASES:
            return f.f_code.co_name
        f = f.f_back


def child(db, stage, kill_phase, kill_at, report):
    """One sync. Every SQL statement, page request and embedded text is a tick; SIGKILL at the kill_at-th
    tick of kill_phase."""
    ticks = Counter()

    def tick(*_):
        now = phase()
        ticks[now] += 1
        if now == kill_phase and ticks[now] == kill_at:
            Path(report).write_text(now)
            os.kill(os.getpid(), signal.SIGKILL)

    arxiv.DELAY = 0
    store = Store(db, BUDGET)
    store.db.set_trace_callback(tick)
    get = source(world(stage))
    sync(store, db, FakeEmbedder(tick), lambda url: (tick(), get(url))[1], SIZE)
    Path(report).write_text(" ".join(str(ticks[p]) for p in PHASES))


def run(db, stage, kill_phase="-", kill_at=0):
    report = f"{db}.report"
    code = subprocess.run([sys.executable, __file__, "child", db, str(stage), kill_phase, str(kill_at), report],
                          env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode
    if code not in (0, -signal.SIGKILL):
        raise SystemExit(f"GATE stage2: FAIL (sync exited {code})")
    return code, Path(report).read_text()


def state(path):
    store = Store(path, BUDGET)
    store.check(complete=True)
    assert store.replay() == store.current(), "history does not replay to the current map"
    rows = dump(store.db)
    store.db.close()
    return rows


def main():
    began = time.time()
    rng = random.Random(2)
    tmp = Path(tempfile.mkdtemp())
    start = {1: str(tmp / "start1.db"), 2: str(tmp / "clean1.db")}
    store = Store(start[1], BUDGET)
    for c in CATS:
        store.follow(c, "2026-01-01")
    store.db.close()

    clean, ticks = {}, {}
    for stage in (1, 2):
        path = str(tmp / f"clean{stage}.db")
        shutil.copy(start[stage], path)
        ticks[stage] = dict(zip(PHASES, map(int, run(path, stage)[1].split())))
        clean[stage] = state(path)
        kinds = Counter(e[1] for e in clean[stage]["event"])
        print(f"clean sync {stage}: {len(clean[stage]['paper'])} papers, {len(clean[stage]['revision'])} revisions, "
              f"events {dict(sorted(kinds.items()))}, ticks {ticks[stage]}")

    landed, trials, bad = Counter(), 0, 0
    while sum(landed.values()) < KILLS:
        stage = 1 + trials % 2
        db = str(tmp / f"trial{trials}.db")
        shutil.copy(start[stage], db)
        target = PHASES[trials // 2 % 3]
        trials += 1
        # one kill in the chosen phase, sometimes further kills while recovering
        while True:
            code, report = run(db, stage, target, rng.randint(1, ticks[stage][target]))
            if code == 0:
                break
            landed[stage, report] += 1
            if sum(landed.values()) >= KILLS or rng.random() > 0.3:
                run(db, stage)
                break
            target = rng.choice(PHASES)
        got = state(db)
        differ = [t for t in got if got[t] != clean[stage][t]]
        if differ:
            bad += 1
            print(f"trial {trials}: sync {stage} differs in {differ}")

    per_phase = {p: landed[1, p] + landed[2, p] for p in PHASES}
    print(f"(a) {sum(landed.values())} kill -9 in {trials} trials, landed in {per_phase} "
          f"(first sync {sum(n for (s, _), n in landed.items() if s == 1)}, "
          f"second sync with revisions {sum(n for (s, _), n in landed.items() if s == 2)}); "
          f"{trials - bad}/{trials} identical to the clean run, all replay")

    changed = []
    for stage in (1, 2):
        path = str(tmp / f"clean{stage}.db") if stage == 2 else str(tmp / "again.db")
        if stage == 1:
            shutil.copy(start[1], path)
            run(path, 1)
        before = state(path)
        run(path, stage)
        after = state(path)
        changed += [f"sync {stage}: {t}" for t in after if after[t] != before[t]]
    print(f"(b) repeated sync after each stage: changed tables {changed or 'none'}")
    shutil.rmtree(tmp)
    ok = not bad and not changed and all(per_phase.values())
    print(f"time {time.time() - began:.0f} s\nGATE stage2: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6])
    else:
        sys.exit(main())
