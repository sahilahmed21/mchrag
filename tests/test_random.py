from gates.stage1 import random_ops


def test_random_operations(tmp_path):
    counts = random_ops(tmp_path / "r.db", 400, seed=1)
    assert all(counts.values()), counts
