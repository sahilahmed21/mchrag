"""Topic map (ARCHITECTURE section 4). Pure logic: no I/O, no clock, no randomness beyond a fixed seed.

Behaviour is a function of (vectors, paper->topic, live topics' start centroids, next_id, budget) alone,
so a map reloaded from the database acts exactly like one that never stopped. Centroid sums are fixed-point
integers: adding and removing papers gives the same bits as summing from scratch.
"""
from dataclasses import dataclass, field

import numpy as np

LO = 8          # a topic under this many papers is dissolved
MARGIN = 1.5    # split+merge only if gain > MARGIN * cost
SCALE = 2 ** 30
EPS = 1e-6      # rounding noise is not a gain
MAX_EVENTS = 1000


@dataclass
class Changes:
    moved: dict = field(default_factory=dict)    # paper -> topic, None = left the map
    events: list = field(default_factory=list)   # (kind, source, target, papers, detail)
    born: dict = field(default_factory=dict)     # topic -> start centroid (float32)
    gone: list = field(default_factory=list)     # topic ids; may include ids also in born
    history: list = field(default_factory=list)  # weekly only: (topic, papers, centroid float32)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def kmeans(X, k, iters=20, seed=0):
    """Spherical k-means with k-means++ start. Returns a label per row; labels may skip empty clusters."""
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    far = np.maximum(1 - X @ C[0], 0)
    while len(C) < k and far.sum() > EPS:
        C.append(X[rng.choice(len(X), p=far / far.sum())])
        far = np.minimum(far, np.maximum(1 - X @ C[-1], 0))
    C, lab = np.stack(C), None
    for _ in range(iters):
        new = (X @ C.T).argmax(1)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        S = np.zeros_like(C)
        np.add.at(S, lab, X)
        C = np.where(S.any(1)[:, None], _unit(S), C)
    return lab


def _two(M):
    """2-means of one topic with at least LO rows a side. Returns a mask for the second side."""
    i = int(np.argmin(M @ M.mean(0)))
    P = M[[i, int(np.argmin(M @ M[i]))]]
    for _ in range(8):
        d = M @ (P[0] - P[1])
        k = int(np.clip((d > 0).sum(), LO, len(M) - LO))
        a = np.zeros(len(M), bool)
        a[np.argsort(-d, kind="stable")[k:]] = True
        P = _unit(np.stack([M[~a].sum(0), M[a].sum(0)]))
    return a


class TopicMap:
    def __init__(self, vectors, of, start, budget=150, next_id=1):
        """vectors: paper -> unit vector (callers add new papers here before place).
        of: paper -> topic. start: live topic -> centroid at birth."""
        self.vec, self.of, self.budget, self.next_id = vectors, dict(of), budget, next_id
        self.start = {t: np.asarray(v, np.float32) for t, v in start.items()}
        self.ids = sorted(self.start)
        self.members = {t: set() for t in self.ids}
        for p, t in self.of.items():
            self.members[t].add(p)
        self.sum = {t: self._q(sorted(self.members[t])).sum(0) for t in self.ids}
        self.C = np.stack([_unit(self.sum[t].astype(float)) for t in self.ids]) if self.ids else None
        self._changes, self._before = Changes(), {}

    # -- state -----------------------------------------------------------
    def _X(self, papers):
        return np.stack([self.vec[p] for p in papers]).astype(float)

    def _q(self, papers):
        if not papers:
            return np.zeros((0, 1), np.int64)
        return np.rint(self._X(papers) * SCALE).astype(np.int64)

    def _refresh(self, t):
        self.C[self.ids.index(t)] = _unit(self.sum[t].astype(float))

    def _move(self, papers, t):
        """Move papers to topic t (None = out of the map)."""
        touched = set()
        for p in papers:
            old = self.of.get(p)
            self._before.setdefault(p, old)
            if old == t:
                continue
            q = self._q([p])[0]
            if old is not None:
                self.members[old].discard(p)
                self.sum[old] = self.sum[old] - q
                touched.add(old)
                del self.of[p]
            if t is not None:
                self.members[t].add(p)
                self.sum[t] = self.sum[t] + q
                touched.add(t)
                self.of[p] = t
        for u in touched:
            self._refresh(u)

    def _new(self, papers):
        t, self.next_id = self.next_id, self.next_id + 1
        self.ids.append(t)
        self.members[t] = set()
        self.sum[t] = np.zeros(len(self.vec[papers[0]]), np.int64)
        row = np.zeros((1, len(self.sum[t])))
        self.C = row if self.C is None else np.vstack([self.C, row])
        self._move(papers, t)
        self.start[t] = self._changes.born[t] = self.C[-1].astype(np.float32)
        return t

    def _drop(self, t):
        i = self.ids.index(t)
        del self.ids[i], self.members[t], self.sum[t], self.start[t]
        self.C = np.delete(self.C, i, 0) if self.ids else None
        self._changes.gone.append(t)

    def _done(self):
        ch = self._changes
        ch.moved = {p: self.of.get(p) for p, old in self._before.items() if old != self.of.get(p)}
        self._changes, self._before = Changes(), {}
        return ch

    def _event(self, kind, source, target, papers):
        self._changes.events.append((kind, source, target, papers, None))

    def near(self, p):
        return self.ids[int(np.argmax(self.C @ self.vec[p].astype(float)))]

    def drifted(self):
        """Topics whose centre is now closer to another topic's starting centre than to their own."""
        if not self.ids:
            return []
        start = np.stack([self.start[t] for t in self.ids]).astype(float)
        sim = self.C @ start.T
        return [t for i, t in enumerate(self.ids) if sim[i].max() > sim[i, i] + EPS]

    # -- operations ------------------------------------------------------
    def place(self, paper_ids) -> Changes:
        """Place papers one by one in the given order. An empty map is first built by k-means."""
        new = [p for p in dict.fromkeys(paper_ids) if p not in self.of]
        if new and not self.ids:
            self._cold(sorted(new))
        else:
            for p in new:
                self._move([p], self.near(p))
        return self._done()

    def _cold(self, papers):
        # Fewer than budget*LO papers: n//LO topics (at least 1); weekly() splits up to the budget as papers arrive.
        lab = kmeans(self._X(papers), min(self.budget, max(1, len(papers) // LO)))
        for j in np.unique(lab):
            group = [papers[i] for i in np.flatnonzero(lab == j)]
            self._event("born", None, self._new(group), len(group))

    def remove(self, paper_ids) -> Changes:
        self._move([p for p in paper_ids if p in self.of], None)
        self._clean()
        return self._done()

    def weekly(self) -> Changes:
        """Tidy, rebalance, clean up."""
        if self.ids:
            self._tidy()
            self._rebalance()
            self._clean()
        self._changes.history = [(t, len(self.members[t]), self.C[i].astype(np.float32))
                                 for i, t in enumerate(self.ids)]
        return self._done()

    def _tidy(self):
        papers = sorted(self.of)
        col = {t: i for i, t in enumerate(self.ids)}
        own = np.array([col[self.of[p]] for p in papers])
        sim = np.concatenate([self._X(papers[a:a + 4096]) @ self.C.T for a in range(0, len(papers), 4096)])
        best = sim.argmax(1)
        rows = np.arange(len(papers))
        move = (best != own) & (sim[rows, best] > sim[rows, own] + 1e-7)
        dest = {}
        for i in np.flatnonzero(move):
            dest.setdefault(self.ids[best[i]], []).append(papers[i])
        for t, group in dest.items():
            self._move(group, t)

    def _gain(self, t):
        m = sorted(self.members[t])
        if len(m) < 2 * LO:
            return 0.0, None
        X = self._X(m)
        a = _two(X)
        g = np.linalg.norm(X[a].sum(0)) + np.linalg.norm(X[~a].sum(0)) - np.linalg.norm(X.sum(0))
        return float(g), [p for p, f in zip(m, a) if f]

    def _rebalance(self):
        gains = {t: self._gain(t) for t in self.ids}
        for _ in range(MAX_EVENTS):
            able = [t for t in self.ids if gains[t][1] and gains[t][0] > EPS]
            if not able:
                break
            t = max(able, key=lambda k: gains[k][0])
            g, part = gains[t]
            if len(self.ids) >= self.budget:
                V = np.stack([self.sum[u] for u in self.ids]).astype(float) / SCALE
                L = np.linalg.norm(V, axis=1)
                union = np.sqrt(np.maximum(L[:, None] ** 2 + L[None] ** 2 + 2 * (V @ V.T), 0))
                cost = L[:, None] + L[None] - union
                np.fill_diagonal(cost, np.inf)
                i = self.ids.index(t)
                cost[i] = cost[:, i] = np.inf
                i, j = np.unravel_index(cost.argmin(), cost.shape)
                if g <= MARGIN * cost[i, j] + EPS:
                    break
                a, b = self.ids[i], self.ids[j]
                if len(self.members[b]) > len(self.members[a]):
                    a, b = b, a
                moved = sorted(self.members[b])
                self._move(moved, a)
                self._drop(b)
                self._event("merge", b, a, len(moved))
                del gains[b]
                gains[a] = self._gain(a)
            if len(part) > len(self.members[t]) - len(part):  # the larger part keeps the id
                part = sorted(self.members[t] - set(part))
            u = self._new(part)
            self._event("split", t, u, len(part))
            gains[t], gains[u] = self._gain(t), self._gain(u)

    def _clean(self):
        for t in list(self.ids):
            n = len(self.members[t])
            if n >= LO or (n and len(self.ids) == 1):
                continue
            papers = sorted(self.members[t])
            self._move(papers, None)
            self._drop(t)
            went = []
            for p in papers:
                self._move([p], self.near(p))
                went.append(self.of[p])
            self._event("dissolve", t, max(sorted(set(went)), key=went.count) if went else None, n)
