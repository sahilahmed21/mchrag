import numpy as np
from radar.topics import TopicMap


def unit(v):
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def blobs(n, centres, d=16, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    c = unit(rng.normal(size=(centres, d)))
    lab = rng.integers(centres, size=n)
    return {i + 1: unit(c[lab[i]] + noise * rng.normal(size=d)) for i in range(n)}


def empty(vec, budget=10):
    return TopicMap(vec, {}, {}, budget=budget)


def sizes(tm):
    return sorted(len(m) for m in tm.members.values())


def test_cold_start_uses_budget():
    tm = empty(blobs(400, 10))
    ch = tm.place(range(1, 401))
    assert len(tm.members) == 10 and len(ch.born) == 10 and set(ch.moved) == set(range(1, 401))
    assert {e[0] for e in ch.events} == {"born"}


def test_cold_start_with_few_papers():
    for n, k in ((1, 1), (7, 1), (16, 2), (79, 9)):
        tm = empty(blobs(n, 4))
        tm.place(range(1, n + 1))
        assert 1 <= len(tm.members) <= k and len(tm.of) == n


def test_place_joins_nearest_and_repeats_are_ignored():
    vec = blobs(400, 10)
    tm = empty(vec)
    tm.place(range(1, 400))
    want = tm.near(400)
    assert tm.place([400, 400]).moved == {400: want}
    assert not tm.place([400]).moved


def test_under_budget_splits_until_full():
    tm = empty(blobs(400, 10))
    tm.place(range(1, 9))  # one topic
    tm.place(range(9, 401))
    assert len(tm.members) == 1
    ch = tm.weekly()
    assert len(tm.members) == 10
    assert all(e[0] in ("split", "merge", "dissolve") for e in ch.events)
    assert min(sizes(tm)) >= 8


def test_split_keeps_id_on_larger_part():
    tm = empty(blobs(200, 2), budget=2)
    tm.place(range(1, 9))
    tm.place(range(9, 201))
    ch = tm.weekly()
    split = [e for e in ch.events if e[0] == "split"][0]
    assert split[1] in tm.members and split[2] in ch.born
    assert split[3] <= 100


def test_merge_keeps_larger_topic_id():
    # three tight groups, but two topics hold the same direction: merge them, split the mixed one
    a, b, c = (unit(np.eye(8)[i]) for i in range(3))
    vec, of = {}, {}
    for i in range(1, 31):
        vec[i], of[i] = a, 1
    for i in range(31, 41):
        vec[i], of[i] = a, 2
    for i in range(41, 81):
        vec[i], of[i] = (b if i <= 60 else c), 3
    tm = TopicMap(vec, of, {1: a, 2: a, 3: unit(b + c)}, budget=3, next_id=4)
    tm._tidy = lambda: None  # tidy alone would empty topic 2 first
    ch = tm.weekly()
    assert ("merge", 2, 1, 10, None) in ch.events and ch.gone == [2]
    assert [e[1] for e in ch.events if e[0] == "split"] == [3]


def test_small_topic_dissolves_on_remove():
    tm = empty(blobs(400, 10))
    tm.place(range(1, 401))
    t = tm.ids[0]
    drop = sorted(tm.members[t])[:-3]
    keep = sorted(tm.members[t])[-3:]
    ch = tm.remove(drop)
    assert t not in tm.members and t in ch.gone
    ev = [e for e in ch.events if e[0] == "dissolve"][0]
    assert ev[1] == t and ev[2] in tm.members and ev[3] == 3
    assert all(ch.moved[p] in tm.members for p in keep)
    assert all(ch.moved[p] is None for p in drop)


def test_removing_everything_empties_the_map():
    tm = empty(blobs(100, 4))
    tm.place(range(1, 101))
    tm.remove(range(1, 101))
    assert not tm.members and not tm.of and not tm.ids
    tm.place(range(1, 101))  # cold start again, with new ids
    assert min(tm.ids) > 10


def test_sums_do_not_depend_on_history():
    vec = blobs(300, 8)
    tm = empty(vec)
    tm.place(range(1, 201))
    for p in range(201, 301):
        tm.place([p])
    tm.remove(range(1, 60))
    fresh = TopicMap(vec, dict(tm.of), dict(tm.start), budget=10, next_id=tm.next_id)
    assert fresh.ids == tm.ids and np.array_equal(fresh.C, tm.C)


def test_drift():
    a, b = unit(np.eye(4)[0]), unit(np.eye(4)[1])
    vec = {i: (a if i <= 10 else b) for i in range(1, 21)}
    of = {i: (1 if i <= 10 else 2) for i in vec}
    assert TopicMap(vec, of, {1: a, 2: b}).drifted() == []
    assert TopicMap(vec, of, {1: b, 2: a}).drifted() == [1, 2]
