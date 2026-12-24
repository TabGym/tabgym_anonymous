"""Support-subset bagging: chunking a long episode and averaging its chunk rows."""

from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.support_bagging import average_rows, chunk_episode


def _episode(n: int) -> SourceEpisode:
    return SourceEpisode.build(
        split_manifest_id="split-x", table_id="t", source_family_id="f", task_type="classification",
        support_row_ids=[f"r{i}" for i in range(n)], query_row_id="q", feature_ids=["a", "b"],
        episode_seed=1, query_target="1", target_protocol_id="p", class_choices=["0", "1"],
        label_to_symbol=[("0", "B"), ("1", "A")], support_targets=[str(i % 2) for i in range(n)],
    )


def test_chunks_are_disjoint_prefix_slices_of_the_realized_rows():
    parent = _episode(128)
    chunks = chunk_episode(parent, realized=110, chunk=32)
    assert [len(c.support_row_ids) for c in chunks] == [32, 32, 32]
    assert [c.support_row_ids[0] for c in chunks] == ["r0", "r32", "r64"]
    assert all(c.support_targets == tuple(str(int(r[1:]) % 2) for r in c.support_row_ids) for c in chunks)
    assert len({c.episode_id for c in chunks} | {parent.episode_id}) == 4
    assert all(c.label_to_symbol == parent.label_to_symbol and c.query_row_id == "q" for c in chunks)


def test_short_parent_is_one_chunk():
    parent = _episode(20)
    (only,) = chunk_episode(parent, realized=20, chunk=32)
    assert only.episode_id == parent.episode_id


def test_average_rows_means_probabilities_and_takes_the_argmax():
    rows = [
        {"episode_id": "c1", "table_id": "t", "support_row_ids": ["r0"], "label_to_symbol": {"0": "B", "1": "A"},
         "probabilities_by_label": {"0": 0.9, "1": 0.1}, "option_mass": 0.8, "gold_label": "1"},
        {"episode_id": "c2", "table_id": "t", "support_row_ids": ["r1"], "label_to_symbol": {"0": "B", "1": "A"},
         "probabilities_by_label": {"0": 0.2, "1": 0.8}, "option_mass": 1.0, "gold_label": "1"},
        {"episode_id": "c3", "table_id": "t", "support_row_ids": ["r2"], "label_to_symbol": {"0": "B", "1": "A"},
         "probabilities_by_label": {"0": 0.1, "1": 0.9}, "option_mass": 0.9, "gold_label": "1"},
    ]
    merged = average_rows("parent", rows)
    assert merged["episode_id"] == "parent"
    assert merged["bag_size"] == 3 and merged["support_size"] == 3
    assert abs(merged["probabilities_by_label"]["1"] - 0.6) < 1e-9
    assert merged["predicted_label"] == "1" and merged["prediction"] == "A"
    assert merged["probabilities"] == {"B": merged["probabilities_by_label"]["0"], "A": merged["probabilities_by_label"]["1"]}
    assert abs(merged["option_mass"] - 0.9) < 1e-9


def test_stratified_chunks_hold_the_class_proportions():
    parent = SourceEpisode.build(
        split_manifest_id="split-x", table_id="t", source_family_id="f", task_type="classification",
        support_row_ids=[f"r{i}" for i in range(128)], query_row_id="q", feature_ids=["a"],
        episode_seed=1, query_target="1", target_protocol_id="p", class_choices=["0", "1"],
        label_to_symbol=[("0", "B"), ("1", "A")],
        # 96 rows of class 0 first, then 32 of class 1: sequential chunks would be pure.
        support_targets=["0"] * 96 + ["1"] * 32,
    )
    chunks = chunk_episode(parent, realized=128, chunk=32, stratified=True)
    assert [c.support_targets.count("1") for c in chunks] == [8, 8, 8, 8]
    used = [rid for c in chunks for rid in c.support_row_ids]
    assert len(used) == len(set(used)) == 128
    for c in chunks:
        positions = [int(r[1:]) for r in c.support_row_ids]
        assert positions == sorted(positions)
    sequential = chunk_episode(parent, realized=128, chunk=32)
    assert [c.support_targets.count("1") for c in sequential] == [0, 0, 0, 32]


def test_stratified_remainder_is_dropped_from_every_class():
    parent = _episode(128)
    chunks = chunk_episode(parent, realized=110, chunk=32, stratified=True)
    assert [len(c.support_row_ids) for c in chunks] == [32, 32, 32]
    assert all(abs(c.support_targets.count("1") - 16) <= 1 for c in chunks)


def test_geometric_combine_normalizes_the_mean_log_probability():
    rows = [
        {"episode_id": "c1", "table_id": "t", "support_row_ids": ["r0"], "label_to_symbol": {"0": "B", "1": "A"},
         "probabilities_by_label": {"0": 0.9, "1": 0.1}, "gold_label": "1"},
        {"episode_id": "c2", "table_id": "t", "support_row_ids": ["r1"], "label_to_symbol": {"0": "B", "1": "A"},
         "probabilities_by_label": {"0": 0.1, "1": 0.9}, "gold_label": "1"},
    ]
    merged = average_rows("parent", rows, combine="geometric")
    assert abs(merged["probabilities_by_label"]["0"] - 0.5) < 1e-9
    assert abs(sum(merged["probabilities_by_label"].values()) - 1.0) < 1e-9


def test_shard_tables_balances_chunk_counts_and_covers_every_table():
    from types import SimpleNamespace

    from tabgym.benchmark.support_bagging import shard_tables

    sizes = {"a": 50, "b": 30, "c": 20, "d": 20, "e": 10}
    examples = [SimpleNamespace(source_episode=SimpleNamespace(table_id=t)) for t, n in sizes.items() for _ in range(n)]
    shards = shard_tables(examples, 2)
    assert set().union(*shards) == set(sizes) and not shards[0] & shards[1]
    assert sorted(sum(sizes[t] for t in s) for s in shards) == [60, 70]
    assert shard_tables(examples, 2) == shards


def test_chunks_to_score_drops_parents_below_min_chunks():
    from tabgym.benchmark.support_bagging import chunks_to_score

    bag = {"chunk_to_parent": {"a1": "a", "a2": "a", "b1": "b", "c1": "c", "c2": "c", "c3": "c"}}
    assert chunks_to_score(bag, 2) == {"a1", "a2", "c1", "c2", "c3"}
    assert chunks_to_score(bag, 1) == set(bag["chunk_to_parent"])


def test_union_episode_holds_the_rows_of_the_first_chunks_in_parent_order():
    from tabgym.benchmark.support_bagging import union_episode

    parent = _episode(128)
    pieces = chunk_episode(parent, realized=128, chunk=32, stratified=True)
    merged = union_episode(parent, pieces[:2])
    assert set(merged.support_row_ids) == set(pieces[0].support_row_ids) | set(pieces[1].support_row_ids)
    assert len(merged.support_row_ids) == 64
    assert [int(r[1:]) for r in merged.support_row_ids] == sorted(int(r[1:]) for r in merged.support_row_ids)
    assert merged.support_targets == tuple(str(int(r[1:]) % 2) for r in merged.support_row_ids)
