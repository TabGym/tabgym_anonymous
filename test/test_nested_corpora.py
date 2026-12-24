"""Nested corpora: every smaller corpus must be a subset of every larger one.

The corpus-breadth study attributes performance differences to corpus size. That
only holds if the subsets are nested. Independently sampled corpora would confound
size with composition, so a smaller corpus could win by drawing easier tables.
"""


from tabgym.data.t4.derive_nested_corpora import interleave, stable_rank, usable_tables


def _table(index: int, task: str) -> dict:
    return {"path": f"/t4/{task}/{index}.parquet", "task_type": task,
            "target": "y", "row_count": 100, "feature_count": 5}


def test_ordering_is_deterministic_across_runs():
    tables = [_table(i, "classification") for i in range(50)]
    first = sorted(tables, key=lambda t: stable_rank(t["path"], 7))
    second = sorted(reversed(tables), key=lambda t: stable_rank(t["path"], 7))
    assert [t["path"] for t in first] == [t["path"] for t in second]


def test_different_seeds_give_different_orders():
    tables = [_table(i, "classification") for i in range(50)]
    a = [t["path"] for t in sorted(tables, key=lambda t: stable_rank(t["path"], 1))]
    b = [t["path"] for t in sorted(tables, key=lambda t: stable_rank(t["path"], 2))]
    assert a != b


def test_every_prefix_stays_task_balanced():
    ordered = interleave(
        [_table(i, "classification") for i in range(100)],
        [_table(i, "regression") for i in range(100)],
    )
    for size in (2, 10, 50, 200):
        prefix = ordered[:size]
        n_cls = sum(1 for t in prefix if t["task_type"] == "classification")
        # Interleaving keeps any prefix within one table of an even split.
        assert abs(n_cls - (len(prefix) - n_cls)) <= 1, f"unbalanced at {size}"


def test_prefixes_are_strictly_nested():
    ordered = interleave(
        [_table(i, "classification") for i in range(60)],
        [_table(i, "regression") for i in range(60)],
    )
    sizes = [4, 8, 20, 60]
    previous: set = set()
    for size in sizes:
        paths = {t["path"] for t in ordered[:size]}
        assert previous <= paths
        assert len(paths) == size
        previous = paths


def test_uneven_task_counts_still_nest(tmp_path):
    # More regression than classification is the realistic T4 case.
    ordered = interleave(
        [_table(i, "classification") for i in range(10)],
        [_table(i, "regression") for i in range(40)],
    )
    assert len(ordered) == 50
    previous: set = set()
    for size in (5, 15, 50):
        paths = {t["path"] for t in ordered[:size]}
        assert previous <= paths
        previous = paths


def test_blank_targets_do_not_consume_scale_slots():
    valid = [_table(i, "classification") for i in range(4)]
    malformed = dict(_table(99, "classification"), target="   ")
    usable, rejected = usable_tables([valid[0], malformed, *valid[1:]])

    assert usable == valid
    assert rejected == [malformed]
    assert len(usable[:4]) == 4
