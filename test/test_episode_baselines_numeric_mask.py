"""The baselines' side of the numbers-masked arm.

A tabular baseline reads the feature frame, not the prompt, so it cannot be put
in the masked arm by re-rendering. It is masked at the data level instead, cell
for cell by the same rule the renderer uses, so the LLM and the baselines lose
exactly the same values on exactly the same episodes.
"""

import pandas as pd

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.benchmark.episode_baselines import (
    MASKED_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION,
    encode_support_query,
    mask_numeric_features,
    preprocessing_version,
)
from tabgym.prompting.render import NUMERIC_MASK_TOKEN, RenderingConfig, render_training_example
from tabgym.core.targets import TaskType
from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS

ROW_IDS = tuple(f"r{i}" for i in range(4))


def _table():
    features = pd.DataFrame(
        {
            "age": [31, 47, 22, 55],
            "income": [1250.5, 3000.0, None, 99.25],
            "city": ["rome", "oslo", "rome", "oslo"],
            "review": ["great 10/10", "bad", "ok 3 stars", "fine"],
            "active": [True, False, True, False],
        },
        index=list(ROW_IDS),
    )
    target = pd.Series(["no", "yes", "no", "yes"], index=list(ROW_IDS))
    return NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=ROW_IDS, target_name="churn",
        task_description="Predict customer churn from the account record.",
    )


def _episode(table):
    return SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=ROW_IDS[:3],
        query_row_id=ROW_IDS[3], feature_ids=tuple(table.features.columns),
        episode_seed=1, query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=("no", "yes", "no"),
    )


def test_masking_clears_numeric_cells_and_keeps_everything_else():
    masked = mask_numeric_features(_table())
    assert masked.features["age"].isna().all()
    assert masked.features["income"].isna().all()
    assert list(masked.features["city"]) == ["rome", "oslo", "rome", "oslo"]
    assert list(masked.features["review"][:2]) == ["great 10/10", "bad"]
    assert list(masked.features["active"]) == [True, False, True, False]


def test_masking_leaves_the_target_and_the_frame_shape_alone():
    table = _table()
    masked = mask_numeric_features(table)
    assert list(masked.features.columns) == list(table.features.columns)
    assert list(masked.features.index) == list(table.features.index)
    assert masked.target.equals(table.target)
    assert masked.table_id == table.table_id and masked.target_name == table.target_name
    # The source table is not mutated: the plain arm may be scored in the same process.
    assert table.features["age"].tolist() == [31, 47, 22, 55]


def test_masked_cells_are_exactly_the_cells_the_renderer_masks():
    """The equivalence the whole arm rests on, checked cell for cell."""

    table = _table()
    episode = _episode(table)
    rendered = render_training_example(
        table, episode, RenderingConfig(mask_numeric_values=True)
    ).prompt
    masked = mask_numeric_features(table)

    import re
    cell = re.compile(r'^- "([^"]+)": (.*)$', re.M)
    rendered_masked: set[tuple[str, int]] = set()
    row_index = -1
    for line in rendered.splitlines():
        if line.startswith(("[Labeled example", "[Query row]", "[Row]")):
            row_index += 1
        match = cell.match(line)
        if match and match.group(2) == NUMERIC_MASK_TOKEN:
            rendered_masked.add((match.group(1), row_index))

    prompt_rows = [*episode.support_row_ids, episode.query_row_id]
    frame_masked = {
        (column, index)
        for index, row_id in enumerate(prompt_rows)
        for column in table.features.columns
        # A cell the renderer already prints as <MISSING> is masked in neither.
        if pd.isna(masked.features.loc[row_id, column])
        and not pd.isna(table.features.loc[row_id, column])
    }
    assert rendered_masked == frame_masked
    assert rendered_masked, "the fixture must contain numeric cells"


def test_a_fully_numeric_column_carries_no_information_after_encoding():
    table = _table()
    episode = _episode(table)
    support, _ = encode_support_query(
        mask_numeric_features(table).features, episode.feature_ids,
        episode.support_row_ids, episode.query_row_id,
    )
    age, income = support.columns[0], support.columns[1]
    assert support[age].nunique() == 1 and support[income].nunique() == 1
    # The text and boolean columns still vary, so only the numbers were lost.
    assert support[support.columns[2]].nunique() > 1


def test_the_masked_run_declares_its_own_preprocessing_contract():
    assert preprocessing_version(False) == PREPROCESSING_VERSION
    assert preprocessing_version(True) == MASKED_PREPROCESSING_VERSION
    assert PREPROCESSING_VERSION != MASKED_PREPROCESSING_VERSION


def test_a_plain_artifact_cannot_be_reused_for_a_masked_run(tmp_path):
    """The two arms differ only in the features, so the contract must separate
    them: a plain artifact reused for a masked cell would silently report the
    unmasked score as the arm's."""

    import json
    from tabgym.benchmark.episode_baselines import completed_output_reason

    table = _table()
    episodes = [_episode(table)]
    payload = {
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "split_manifest_id": "s", "preprocessing_version": PREPROCESSING_VERSION,
        "episode_count": 1, "predictions": [{"episode_id": episodes[0].episode_id}],
    }
    path = tmp_path / "plain.json"
    path.write_text(json.dumps(payload))
    assert completed_output_reason(
        path, model="xgb", episodes=episodes, split_manifest_id="s",
        preprocessing=MASKED_PREPROCESSING_VERSION,
    ) is None


def test_a_masked_artifact_is_filed_under_the_arm_whatever_path_it_came_from(tmp_path):
    """The arm's episodes are byte-identical to the plain arm's, so a cell may be
    scored against either directory. The contract, not the path, decides."""

    import json
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    def payload(preprocessing, episode_dir):
        return {
            "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
            "preprocessing_version": preprocessing, "episode_dir": episode_dir,
            "episode_count": 1, "succeeded": 1, "degenerate_tables": [],
            "predictions": [{
                "episode_id": "e0", "table_id": "mt-x-f0", "source_family_id": "mt-x",
                "task_type": "classification", "predicted": "a", "gold": "a",
                "probabilities": {"a": 0.9, "b": 0.1},
            }],
        }

    plain_path = tmp_path / "multabench-k4-xgb.json"
    plain_path.write_text(json.dumps(payload(PREPROCESSING_VERSION, "/x/multabench-core/k4/source")))
    masked_path = tmp_path / "multabench-k4-xgb-masked.json"
    masked_path.write_text(json.dumps(
        payload(MASKED_PREPROCESSING_VERSION, "/x/multabench-core/k4/source")))

    frame = load_episode_baselines([plain_path, masked_path])
    assert set(frame["benchmark"]) == {"multabench", "multabench-no-numbers"}


def test_an_arm_is_titled_and_scored_on_its_suite_protocol():
    from figures.plot_elo_vs_k import benchmark_title
    from tabgym.benchmark.protocols import protocol_metric

    assert benchmark_title("multabench") == "MulTaBench"
    assert benchmark_title("multabench-no-numbers") == "MulTaBench (numbers masked)"
    # The arm re-scores the same tasks, so it must read its suite's metric.
    assert protocol_metric("multabench-no-numbers", "binary") == protocol_metric("multabench", "binary")


def test_the_arm_is_rated_only_on_masked_evaluations():
    """The arm's rating is a comparison among models that all lost the numbers.

    A row scored with the numbers intact must not enter it, or the arm's Elo
    would be a mixture of two evaluation conditions.
    """

    from tabgym.leaderboard.rating_table import protocol_scores

    rows = []
    for benchmark, value in (("multabench", 0.90), ("multabench-no-numbers", 0.60)):
        for model in ("xgb", "llm"):
            rows.append({
                "benchmark": benchmark, "task_type": "classification", "class_kind": "binary",
                "model": model, "dataset": "mt-x", "dataset_group": "mt-x", "fold": 0,
                "shot": 4, "seed": None, "metric": "roc_auc", "value": value,
                "source": "test",
            })
    frame = pd.DataFrame(rows)

    masked = protocol_scores(frame, benchmark="multabench-no-numbers", shots=[4], scope="classification")
    assert set(masked["value"]) == {0.60}
    plain = protocol_scores(frame, benchmark="multabench", shots=[4], scope="classification")
    assert set(plain["value"]) == {0.90}
