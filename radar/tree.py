"""The multi-centroid routing tree of MCHRAG (Ren et al., ICMR 2026, arXiv 2612.25238). Pure numpy, no I/O.

Algorithm 1 is build, Algorithm 2 is insert, section 3.3 is route and search. Vectors are unit length, so
cosine distance is 1 - dot. A node is scored by its best prototype.
"""
from dataclasses import dataclass

import numpy as np

KMEANS_ITERS = 4    # Not in the paper: it names no stopping rule for either k-means.
TIE = 1e-5          # scores this close are computed again one node at a time, far above float32 rounding


# Not in the paper: it gives no value for tolerance, nor for any setting listed after it.
@dataclass(frozen=True)
class Settings:
    prototypes: int = 3         # K in the paper
    quantile: float = 0.9       # rho
    tolerance: float = 0.1      # epsilon
    leaf_max: int = 64          # B_max
    leaf_min: int = 8           # B_min
    children_max: int = 16      # C_max
    roots_max: int = 16         # root_max
    beam: int = 16              # W
    gap: float = 0.02           # the beam doubles where best minus W-th score is below this; 0: fixed beam
    margin: float = 0.02        # delta: nodes this close to the best are kept too; 0: off
    gate: bool = True           # the radius gate; off only for the ablation
    planes: int = 0             # m, LSH hyperplanes; 0: one coarse bucket (the paper calls this step optional)
    seed: int = 0


class Node:
    __slots__ = ("leaf", "members", "parent", "prototypes", "radius")

    def __init__(self, leaf, members, parent=None):
        self.leaf, self.members, self.parent = leaf, members, parent    # members: row numbers, or child nodes


def _unit(v):
    return v / np.maximum(np.sqrt((v * v).sum(-1, keepdims=True)), 1e-12)


def _prototypes(vectors, draws):
    """Spherical k-means with k-means++ start; an empty cluster is dropped, so there may be fewer than k.

    draws: one number in [0, 1) per prototype asked for, the same on every call for one seed.
    Not radar.topics.kmeans: a build calls this once per item, and np.add.at and rng.choice are too slow for that.
    """
    chosen = [int(draws[0] * len(vectors))]
    far = np.maximum(1 - vectors @ vectors[chosen[0]], 0)
    while len(chosen) < len(draws):
        total = far.cumsum()
        if total[-1] <= 1e-6:       # duplicates: nothing is left to seed from
            break
        chosen.append(min(total.searchsorted(draws[len(chosen)] * total[-1], "right"), len(vectors) - 1))
        far = np.minimum(far, np.maximum(1 - vectors @ vectors[chosen[-1]], 0))
    # Not in the paper: what to do with an empty cluster; it is dropped.
    centres, labels = vectors[chosen], None
    for _ in range(KMEANS_ITERS):
        new = (vectors @ centres.T).argmax(1)
        if labels is not None and (new == labels).all():
            break
        labels = new
        own = (labels[:, None] == np.arange(len(centres))).astype(np.float32)
        centres = _unit((own.T @ vectors)[own.any(0)])
    return centres


def _representative(node):
    # Not in the paper: a node with several prototypes needs one vector to be placed in, or split within, its layer.
    return _unit(node.prototypes.sum(0))


def _halves(vectors):
    """Spherical 2-means with farthest-point start. A mask for the second side; neither side is empty."""
    i = int(np.argmin(vectors @ vectors.sum(0)))
    pair = vectors[[i, int(np.argmin(vectors @ vectors[i]))]]
    second = vectors @ (pair[1] - pair[0]) > 0
    for _ in range(KMEANS_ITERS):
        if not 0 < second.sum() < len(vectors):
            break
        pair = _unit(np.stack([vectors[~second].sum(0), vectors[second].sum(0)]))
        second = vectors @ (pair[1] - pair[0]) > 0
    if not 0 < second.sum() < len(vectors):
        # Not in the paper: identical vectors cannot be separated by similarity, so they are halved.
        second = np.arange(len(vectors)) >= len(vectors) // 2
    return second


class Tree:
    def __init__(self, settings=Settings()):
        self.settings = settings
        # a generator seeded anew for each node would draw exactly these, and costs more than the k-means
        self._draws = np.random.default_rng(settings.seed).random(settings.prototypes)
        self.compared = 0           # centroids scored on the way down, over all calls; bench/retrieval.py reads it
        self._n = 0
        self._vectors = self._ids = self._planes = None
        self._seen = set()
        self._roots = {}            # coarse bucket -> its root nodes

    @classmethod
    def build(cls, ids, vectors, settings=Settings(), block=128):
        """Algorithm 1. block only sets how many items share one matrix product; the tree does not depend on it."""
        tree = cls(settings)
        buckets = {}
        for i, vector in zip(ids, np.asarray(vectors, np.float32), strict=True):
            row = tree._add(i, vector)
            buckets.setdefault(tree._key(tree._vectors[row]), []).append(row)
        for key, rows in buckets.items():
            nodes = tree._layer(rows, tree._vectors[rows], True, block)
            while len(nodes) > settings.roots_max:
                above = tree._above(nodes, block)
                if above is nodes:
                    break
                nodes = above
            tree._roots[key] = nodes
        return tree

    def insert(self, id, vector):
        """Algorithm 2: join or open a leaf, then update the path to its root."""
        row = self._add(id, vector)
        vector = self._vectors[row]
        key = self._key(vector)
        roots = self._roots.setdefault(key, [])
        if not roots:
            # Not in the paper: inserting where there is no tree yet.
            node = Node(True, [row])
            roots.append(node)
        else:
            leaves = self._descend(roots, vector, self.settings.beam)
            scores = [(n.prototypes @ vector).max() for n in leaves]
            node = leaves[int(np.argmax(scores))]
            if self._joins(node, max(scores)):
                node.members.append(row)
            else:
                # Not in the paper: "attach locally" names no place; the new leaf goes beside the nearest one.
                node = Node(True, [row], node.parent)
                (node.parent.members if node.parent else roots).append(node)
        while node:
            if len(node.members) > self._capacity(node):
                twin = self._split(node)
                (node.parent.members if node.parent else roots).append(twin)
            else:
                self._update(node)
            node = node.parent
        if len(roots) > self.settings.roots_max:
            # Not in the paper: how the root layer grows. One parent layer goes above it.
            self._roots[key] = self._above(roots)

    def route(self, vector, beam=None):
        """The ids in the leaves reached."""
        rows = self._reach(vector, beam)
        return self._ids[rows] if len(rows) else np.empty(0, np.int64)

    def search(self, vector, k, beam=None):
        """([(id, cosine)] best first, how many were scored): exact ranking inside the leaves reached."""
        rows = self._reach(vector, beam)
        if not len(rows):
            return [], 0
        scores = self._vectors[rows] @ np.asarray(vector, np.float32)
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(self._ids[rows[i]]), float(scores[i])) for i in top], len(rows)

    def __len__(self):
        return self._n

    def leaves(self):
        nodes = [n for roots in self._roots.values() for n in roots]
        leaves = []
        while nodes:
            leaves += [n for n in nodes if n.leaf]
            nodes = [c for n in nodes if not n.leaf for c in n.members]
        return leaves

    def check(self):
        """Raises ValueError when an invariant is broken."""
        def need(holds, what):
            if not holds:
                raise ValueError(f"tree invariant broken: {what}")

        found = []
        for key, roots in self._roots.items():
            need(all(n.parent is None for n in roots), "a root has a parent")
            layer = roots
            while layer:
                need(len({n.leaf for n in layer}) == 1, "leaves of one coarse bucket at different depths")
                for node in layer:
                    need(0 < len(node.members) <= self._capacity(node), f"a node holds {len(node.members)}")
                    prototypes, radius = self._statistics(node)
                    need(prototypes.shape == node.prototypes.shape
                         and np.abs(prototypes - node.prototypes).max() <= 1e-6
                         and abs(radius - node.radius) <= 1e-6, "stored statistics are stale")
                    if node.leaf:
                        need(all(self._key(self._vectors[r]) == key for r in node.members), "wrong coarse bucket")
                        found += node.members
                    else:
                        need(all(c.parent is node for c in node.members), "a parent link does not match")
                layer = [c for n in layer if not n.leaf for c in n.members]
        need(sorted(found) == list(range(self._n)), "not every id is in exactly one leaf")

    def _add(self, id, vector):
        if id in self._seen:
            raise ValueError(f"id {id} is already in the tree")
        if self._vectors is None:
            self._vectors = np.empty((64, len(vector)), np.float32)
            self._ids = np.empty(64, np.int64)
            planes = np.random.default_rng(self.settings.seed).standard_normal((self.settings.planes, len(vector)))
            self._planes = planes.astype(np.float32)
        elif self._n == len(self._ids):
            self._vectors = np.concatenate([self._vectors, np.empty_like(self._vectors)])
            self._ids = np.concatenate([self._ids, np.empty_like(self._ids)])
        row = self._n
        self._vectors[row], self._ids[row] = vector, id
        self._seen.add(id)
        self._n += 1
        return row

    def _key(self, vector):
        return (self._planes @ vector >= 0).tobytes()

    def _capacity(self, node):
        return self.settings.leaf_max if node.leaf else self.settings.children_max

    def _statistics(self, node):
        """(prototypes, radius), a function of the members and their order alone."""
        s = self.settings
        vectors = (self._vectors[node.members] if node.leaf
                   else np.concatenate([c.prototypes for c in node.members]))
        # Not in the paper: with at most K vectors they are their own prototypes, at radius 0.
        if len(vectors) <= s.prototypes:    # most leaves under the gate hold one item
            return vectors, 0.0
        prototypes = _prototypes(vectors, self._draws)
        distance = np.sort(np.maximum(1 - (vectors @ prototypes.T).max(1), 0))
        at = s.quantile * (len(distance) - 1)       # np.quantile's rule, without its overhead
        low, high = int(at), min(int(at) + 1, len(distance) - 1)
        return prototypes, float(distance[low] + (at - low) * (distance[high] - distance[low]))

    def _update(self, node):
        node.prototypes, node.radius = self._statistics(node)

    def _joins(self, leaf, score):
        # Not in the paper: Algorithm 1 has no leaf_min; without it a one-item leaf has radius 0 and stays alone.
        s = self.settings
        return not s.gate or len(leaf.members) < s.leaf_min or 1 - score <= (1 + s.tolerance) * leaf.radius

    def _split(self, node):
        """Halve a node in place and return the other half, a sibling."""
        vectors = (self._vectors[node.members] if node.leaf
                   else np.stack([_representative(c) for c in node.members]))
        second = _halves(vectors)
        twin = Node(node.leaf, [m for m, away in zip(node.members, second) if away], node.parent)
        node.members = [m for m, away in zip(node.members, second) if not away]
        for half in (node, twin):
            if not half.leaf:
                for child in half.members:
                    child.parent = half
            self._update(half)
        return twin

    def _above(self, nodes, block=128):
        """The parent layer of nodes, or nodes itself where a parent layer would not be smaller."""
        above = self._layer(nodes, np.stack([_representative(n) for n in nodes]), False, block)
        if len(above) < len(nodes):
            return above
        # Not in the paper: stop when a layer does not shrink, else building need not terminate.
        for n in nodes:
            n.parent = None
        return nodes

    def _layer(self, items, vectors, leaf, block):
        """Algorithm 1, lines 4 to 13: each item in turn joins the nearest node or starts one; a full node splits.

        Items are row numbers (leaf) or nodes. Only leaves are gated.
        """
        # Not in the paper: the gate is for leaves only; it names just assignment and capacity for upper layers,
        # and a gated layer need not shrink.
        k = self.settings.prototypes
        nodes = []
        padded = np.empty((16, k, vectors.shape[1]), np.float32)   # short prototype sets repeat their first

        # Not in the paper: items are scored a block at a time; the tree equals the one built item by item.
        for start in range(0, len(items), block):
            batch = vectors[start:start + block]
            n, b = len(nodes), len(batch)
            scores = np.empty((n + b, b), np.float32)             # node x item of this block; one new node an item
            scores[:n] = (padded[:n].reshape(n * k, vectors.shape[1]) @ batch.T).reshape(n, k, b).max(1)

            def put(i):
                nonlocal padded
                if i == len(padded):
                    padded = np.concatenate([padded, np.empty_like(padded)])
                prototypes = nodes[i].prototypes
                padded[i, :len(prototypes)] = prototypes
                padded[i, len(prototypes):] = prototypes[0]
                if j + 1 < b:
                    scores[i, j + 1:] = (padded[i] @ batch[j + 1:].T).max(0)

            for j, (item, x) in enumerate(zip(items[start:start + block], batch)):
                node = None
                if nodes:
                    column = scores[:len(nodes), j]
                    near = np.flatnonzero(column >= column.max() - TIE)
                    exact = [(padded[i] @ x).max() for i in near]
                    i = int(near[np.argmax(exact)])
                    if not leaf or self._joins(nodes[i], max(exact)):
                        node = nodes[i]
                if node is None:
                    i, node = len(nodes), Node(leaf, [item])
                    nodes.append(node)
                else:
                    node.members.append(item)
                if not leaf:
                    item.parent = node
                if len(node.members) > self._capacity(node):
                    nodes.append(self._split(node))
                    put(i)
                    put(len(nodes) - 1)
                else:
                    self._update(node)
                    put(i)
        return nodes

    def _descend(self, roots, vector, beam):
        """Section 3.3, top down: keep the best nodes of each layer, expand them, end on leaves."""
        s = self.settings
        layer = roots
        while True:
            prototypes = [n.prototypes for n in layer]
            starts = np.cumsum([0] + [len(p) for p in prototypes[:-1]])
            stacked = np.concatenate(prototypes)
            self.compared += len(stacked)
            scores = np.maximum.reduceat(stacked @ vector, starts)
            order = np.argsort(-scores, kind="stable")
            width = beam
            # Not in the paper: it describes both the wider beam and the margin without giving their values.
            if s.gap and len(layer) > beam and scores[order[0]] - scores[order[beam - 1]] < s.gap:
                width = 2 * beam
            keep = np.zeros(len(layer), bool)
            keep[order[:width]] = True
            if s.margin:
                keep |= scores >= scores[order[0]] - s.margin
            kept = [n for n, wanted in zip(layer, keep) if wanted]
            if all(n.leaf for n in kept):
                return kept
            # Coarse buckets differ in depth, so a leaf can wait beside inner nodes when all roots are searched.
            layer = [c for n in kept for c in ([n] if n.leaf else n.members)]

    def _reach(self, vector, beam):
        """Rows in the leaves reached, ascending."""
        if not self._n:
            return []
        vector = np.asarray(vector, np.float32)
        # Not in the paper: a query whose coarse bucket is empty searches every bucket.
        roots = self._roots.get(self._key(vector)) or [n for r in self._roots.values() for n in r]
        leaves = self._descend(roots, vector, self.settings.beam if beam is None else beam)
        return np.sort(np.concatenate([np.array(n.members, np.int64) for n in leaves]))
