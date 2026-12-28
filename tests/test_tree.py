import copy

import numpy as np
import pytest

from radar.tree import Settings, Tree

SMALL = dict(leaf_max=8, leaf_min=3, children_max=4, roots_max=3, beam=4)     # everything splits early


def unit(v):
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def clusters(n, dim=32, k=8, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centres = unit(rng.standard_normal((k, dim)))
    return unit(centres[rng.integers(k, size=n)] + noise * unit(rng.standard_normal((n, dim))))


def grown(x, start, **settings):
    tree = Tree.build(range(start), x[:start], Settings(**settings))
    for i in range(start, len(x)):
        tree.insert(i, x[i])
    return tree


def shape(tree):
    """The tree as nested tuples of leaf ids, per coarse bucket."""
    def walk(node):
        if node.leaf:
            return tuple(int(tree._ids[r]) for r in node.members)
        return tuple(walk(c) for c in node.members)
    return {key: tuple(walk(n) for n in roots) for key, roots in tree._roots.items()}


def leaf_ids(tree):
    return sorted(tuple(sorted(int(tree._ids[r]) for r in leaf.members)) for leaf in tree.leaves())


def depth(tree):
    node, d = next(iter(tree._roots.values()))[0], 1
    while not node.leaf:
        node, d = node.members[0], d + 1
    return d


@pytest.mark.parametrize("extra", [{}, {"gate": False}, {"prototypes": 1}, {"planes": 2}],
                         ids=["default", "no-gate", "one-prototype", "planes"])
def test_invariants_hold_after_build_and_every_insert(extra):
    x = clusters(240, dim=16)
    tree = Tree.build(range(40), x[:40], Settings(**SMALL, **extra))
    tree.check()
    first = len(tree.leaves())
    for i in range(40, len(x)):
        tree.insert(i, x[i])
        tree.check()
    assert len(tree) == 240 and len(tree.leaves()) > first      # leaves split
    if not extra.get("planes"):
        assert depth(tree) >= 3                                 # inner nodes and roots split
    if extra.get("planes"):
        assert len(tree._roots) > 1


def test_tree_grown_from_nothing():
    x = clusters(80)
    tree = Tree(Settings(**SMALL))
    assert tree.search(x[0], 3) == ([], 0) and not len(tree.route(x[0]))
    for i in range(len(x)):
        tree.insert(i, x[i])
    tree.check()
    with pytest.raises(ValueError):
        tree.insert(5, x[0])


@pytest.mark.parametrize("start", [400, 100], ids=["built", "grown"])
def test_full_beam_is_exact(start):
    x = clusters(400)
    ids = np.arange(400) * 7 + 3
    tree = Tree.build(ids[:start], x[:start], Settings(**SMALL))
    for i in range(start, 400):
        tree.insert(int(ids[i]), x[i])
    for q in clusters(20, seed=1):
        found, scored = tree.search(q, 10, beam=10 ** 6)
        assert scored == 400
        assert [i for i, _ in found] == ids[np.argsort(-(x @ q), kind="stable")[:10]].tolist()


@pytest.mark.parametrize("gate", [True, False])
def test_block_size_does_not_change_the_tree(gate):
    x = clusters(400)
    x[200:240] = x[:40]                 # exact duplicates: tied scores must break the same way
    # 0/1 coordinates give many cosines that are equal but for float32 rounding, which differs with the block size
    ties = [unit(np.random.default_rng(seed).integers(0, 2, (200, 384)).astype(float)) for seed in (0, 1)]
    settings = Settings(**SMALL, gate=gate)
    for vectors in [x, *ties]:
        one = Tree.build(range(len(vectors)), vectors, settings, block=1)
        many = Tree.build(range(len(vectors)), vectors, settings, block=64)
        assert shape(one) == shape(many)


def test_radius_gate():
    rng = np.random.default_rng(0)
    axis = np.eye(16, dtype=np.float32)
    tree = Tree(Settings(leaf_min=8))
    for i in range(4):                  # orthogonal, yet a leaf below leaf_min takes anything
        tree.insert(i, axis[i])
    assert len(tree.leaves()) == 1
    tree = Tree(Settings(leaf_min=20))
    for i in range(20):                 # the last axis stays unused
        tree.insert(i, unit(axis[0] + 0.3 * np.append(unit(rng.standard_normal(15)), 0).astype(np.float32)))
    leaf, = tree.leaves()
    assert len(leaf.prototypes) == 3 and 0 < leaf.radius < 0.5            # from here on the radius decides
    for times, leaves in ((1.05, 1), (1.2, 2)):     # the default tolerance reaches 1.1 radii
        cosine = 1 - times * leaf.radius            # to the nearest prototype, turned towards the unused axis
        probed = copy.deepcopy(tree)
        probed.insert(20, unit(cosine * leaf.prototypes[0] + np.sqrt(1 - cosine ** 2) * axis[15]))
        assert len(probed.leaves()) == leaves
    tree.insert(20, leaf.prototypes[0])                             # near: joins
    assert len(tree.leaves()) == 1
    tree.insert(21, axis[5])                                        # far: new leaf
    assert leaf_ids(tree) == [tuple(range(21)), (21,)]
    tree.check()


def test_identical_vectors():
    x = np.tile(clusters(1), (200, 1))
    tree = Tree.build(range(200), x, Settings(**SMALL))
    tree.check()
    tree.insert(200, x[0])
    tree.check()
    assert tree.search(x[0], 10, beam=10 ** 6)[1] == 201


def test_narrow_beam_finds_well_separated_clusters():
    x = clusters(1000, dim=64, k=20, noise=0.1)     # within a cluster cosine ~0.99, between clusters ~0
    tree = Tree.build(range(1000), x)
    hits = 0
    for q in x[::20]:
        found, scored = tree.search(q, 10, beam=2)
        hits += len({i for i, _ in found} & set(np.argsort(-(x @ q))[:10].tolist()))
        assert scored < 1000
    assert hits >= 0.95 * 500


def test_every_centroid_scored_on_the_way_down_is_counted():
    x = clusters(300)
    tree = Tree.build(range(300), x, Settings(**SMALL))
    assert tree.compared == 0
    nodes = [n for roots in tree._roots.values() for n in roots]
    for node in nodes:
        nodes += [] if node.leaf else node.members
    tree.route(x[0], 10_000)
    assert tree.compared == sum(len(n.prototypes) for n in nodes)
    all_of_them = tree.compared
    tree.route(x[0], 1)
    assert 0 < tree.compared - all_of_them < all_of_them


def test_beam_doubles_where_scores_are_close():
    axis = np.eye(4, dtype=np.float32)
    tree = Tree.build(range(4), axis, Settings(leaf_min=1, margin=0))     # four leaves, all roots
    assert len(tree.route(unit(np.array([0.71, 0.70, 0.1, 0])), 2)) == 4  # best two differ by less than gap
    assert len(tree.route(unit(np.array([0.9, 0.4, 0.1, 0])), 2)) == 2


def test_empty_coarse_bucket_searches_every_root():
    x = clusters(1)
    tree = Tree.build([9], x, Settings(planes=4))
    assert tree.route(-x[0]).tolist() == [9]


def test_copy_is_independent():
    x = clusters(300)
    tree = grown(x[:200], 100, **SMALL)
    before = shape(tree)
    other = copy.deepcopy(tree)
    for i in range(200, 300):
        other.insert(i, x[i])
    assert shape(tree) == before and len(tree) == 200 and len(other) == 300
    tree.check()
    other.check()


def test_same_input_same_tree():
    x = clusters(400)
    assert shape(grown(x, 200, planes=1, **SMALL)) == shape(grown(x, 200, planes=1, **SMALL))


def test_check_catches_a_lost_member():
    tree = Tree.build(range(100), clusters(100), Settings(**SMALL))
    max(tree.leaves(), key=lambda n: len(n.members)).members.pop()
    with pytest.raises(ValueError):
        tree.check()
