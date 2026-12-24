"""The per-query block of nearest labeled rows (RenderingConfig.nearest_support_rows)."""

import pandas as pd

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.benchmark.vllm_scoring import NEAREST_MARKER, QUERY_MARKER, split_query
from tabgym.prompting.render import RenderingConfig, nearest_support_order, render_training_example
from tabgym.core.targets import TaskType


def _table_and_episode(query="r5"):
    row_ids = tuple(f"r{i}" for i in range(7))
    features = pd.DataFrame({"age": [10, 50, 20, 90, 49, 51, 15], "city": ["a", "b", "a", "c", "b", "b", "a"]},
                            index=list(row_ids))
    target = pd.Series(["no", "yes", "no", "yes", "yes", "yes", "no"], index=list(row_ids))
    table = NormalizedTable(table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
                            features=features, target=target, row_ids=row_ids, target_name="churn")
    support = row_ids[:5]
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        support_row_ids=support, query_row_id=query, feature_ids=("age", "city"), episode_seed=1,
        query_target=str(target[query]), target_protocol_id="p", class_choices=("no", "yes"),
        label_to_symbol=(("no", "A"), ("yes", "B")), support_targets=tuple(str(target[r]) for r in support),
    )
    return table, episode


def test_default_keeps_the_contract_id():
    assert RenderingConfig().contract_id == RenderingConfig(nearest_support_rows=0).contract_id
    assert RenderingConfig().contract_id != RenderingConfig(nearest_support_rows=2).contract_id


def test_order_puts_the_nearest_rows_first():
    table, episode = _table_and_episode()
    order = nearest_support_order(table, episode.support_row_ids, episode.query_row_id, ("age", "city"))
    # Query r5 is (51, b): r1 (50, b) and r4 (49, b) are nearest; r0 (10, a) is farthest
    # in units of the support standard deviation of age (about 28), with its city mismatch.
    assert [episode.support_row_ids[i] for i in order[:2]] == ["r1", "r4"]
    assert episode.support_row_ids[order[-1]] == "r0"


def test_block_repeats_the_nearest_rows_before_the_query():
    table, episode = _table_and_episode()
    plain = render_training_example(table, episode, RenderingConfig()).prompt
    prompt = render_training_example(table, episode, RenderingConfig(nearest_support_rows=2)).prompt
    head, marker, tail = split_query(prompt)
    assert marker == NEAREST_MARKER
    assert head == plain.rpartition(QUERY_MARKER)[0]
    block = tail.split(QUERY_MARKER)[0]
    assert block.count("[Labeled example") == 2 and "[Labeled example 2]" in block


def test_two_queries_of_one_support_set_share_the_head():
    table, first = _table_and_episode("r5")
    _, other = _table_and_episode("r6")
    config = RenderingConfig(nearest_support_rows=2)
    a = render_training_example(table, first, config).prompt
    b = render_training_example(table, other, config).prompt
    assert split_query(a)[0] == split_query(b)[0]
    assert split_query(a)[2] != split_query(b)[2]


def test_a_prompt_without_the_block_splits_as_before():
    text = "T\n\nLabeled examples:\n\nx" + QUERY_MARKER + "\nq"
    assert split_query(text) == text.rpartition(QUERY_MARKER)
