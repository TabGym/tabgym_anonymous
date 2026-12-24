"""The baselines' side of the text-masked arm.

A tabular baseline reads the feature frame, not the prompt, so it is masked at
the data level, cell for cell by the same rule the renderer uses, so the LLM and
the baselines lose exactly the same values on exactly the same episodes.
"""

import pandas as pd

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.benchmark.episode_baselines import (
    MASKED_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION,
    TEXT_MASKED_PREPROCESSING_VERSION,
    encode_support_query,
    mask_text_features,
    preprocessing_version,
)
from tabgym.prompting.render import TEXT_MASK_TOKEN, RenderingConfig, render_training_example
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


def test_masking_clears_string_cells_and_keeps_everything_else():
    masked = mask_text_features(_table())
    assert masked.features["city"].isna().all()
    assert masked.features["review"].isna().all()
    assert list(masked.features["age"]) == [31, 47, 22, 55]
    assert list(masked.features["income"][:2]) == [1250.5, 3000.0]
    assert list(masked.features["active"]) == [True, False, True, False]


def test_masking_leaves_the_target_and_the_frame_shape_alone():
    table = _table()
    masked = mask_text_features(table)
    assert list(masked.features.columns) == list(table.features.columns)
    assert list(masked.features.index) == list(table.features.index)
    assert masked.target.equals(table.target)
    assert masked.table_id == table.table_id and masked.target_name == table.target_name
    # The source table is not mutated: the plain arm may be scored in the same process.
    assert table.features["city"].tolist() == ["rome", "oslo", "rome", "oslo"]


def test_masked_cells_are_exactly_the_cells_the_renderer_masks():
    """The equivalence the whole arm rests on, checked cell for cell."""
    table = _table()
    episode = _episode(table)
    rendered = render_training_example(
        table, episode, RenderingConfig(mask_text_values=True)
    ).prompt
    masked = mask_text_features(table)

    import re
    cell = re.compile(r'^- "([^"]+)": (.*)$', re.M)
    rendered_masked: set[tuple[str, int]] = set()
    row_index = -1
    for line in rendered.splitlines():
        if line.startswith(("[Labeled example", "[Query row]", "[Row]")):
            row_index += 1
        match = cell.match(line)
        if match and match.group(2) == TEXT_MASK_TOKEN:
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
    assert rendered_masked, "the fixture must contain text cells"


def test_a_wholly_textual_column_carries_no_information_after_encoding():
    table = _table()
    episode = _episode(table)
    support, _ = encode_support_query(
        mask_text_features(table).features, episode.feature_ids,
        episode.support_row_ids, episode.query_row_id,
    )
    city, review = support.columns[2], support.columns[3]
    assert support[city].nunique() == 1 and support[review].nunique() == 1
    # The numeric columns still vary, so only the strings were lost.
    assert support[support.columns[0]].nunique() > 1


def test_the_masked_run_declares_its_own_preprocessing_contract():
    assert preprocessing_version(False, False) == PREPROCESSING_VERSION
    assert preprocessing_version(False, True) == TEXT_MASKED_PREPROCESSING_VERSION
    assert preprocessing_version(True, False) == MASKED_PREPROCESSING_VERSION
    assert len({PREPROCESSING_VERSION, MASKED_PREPROCESSING_VERSION,
                TEXT_MASKED_PREPROCESSING_VERSION}) == 3
    # One arm at a time: masking both channels leaves only the booleans, and no
    # declared arm asks for that.
    import pytest
    with pytest.raises(ValueError):
        preprocessing_version(True, True)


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
    masked_path = tmp_path / "multabench-k4-xgb-text.json"
    masked_path.write_text(json.dumps(
        payload(TEXT_MASKED_PREPROCESSING_VERSION, "/x/multabench-core/k4/source")))

    frame = load_episode_baselines([plain_path, masked_path])
    assert set(frame["benchmark"]) == {"multabench", "multabench-no-text"}


def test_an_arm_is_titled_and_scored_on_its_suite_protocol():
    from figures.plot_elo_vs_k import benchmark_title
    from tabgym.benchmark.protocols import protocol_metric

    assert benchmark_title("multabench-no-text") == "MulTaBench (text masked)"
    assert protocol_metric("multabench-no-text", "binary") == protocol_metric("multabench", "binary")
