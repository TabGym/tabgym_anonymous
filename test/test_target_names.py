"""Target-name arm: the task line names the upstream target, and nothing else changes."""

import json

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.data.target_names import (
    MAP_PATH, build_target_names, load_target_names, rerender, swap_target_name, target_name_map_id,
)
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import iter_rendered_examples, materialize_rendered_examples

FAMILY = "ba-healthcare_insurance_expenses"
MAP_ID = json.loads(MAP_PATH.read_text())["map_id"]


def _table_and_episode(n_support=6):
    row_ids = tuple(f"r{i}" for i in range(n_support + 1))
    features = pd.DataFrame({"age": [20 + 3 * i for i in range(len(row_ids))],
                             "note": [f"row {i} " * 20 for i in range(len(row_ids))]}, index=list(row_ids))
    target = pd.Series([1000.0 + 250 * i for i in range(len(row_ids))], index=list(row_ids))
    table = NormalizedTable(
        table_id=f"{FAMILY}-s0", source_family_id=FAMILY, task_type=TaskType.REGRESSION,
        features=features, target=target, row_ids=row_ids, target_name="target",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id=table.table_id, source_family_id=FAMILY,
        task_type=TaskType.REGRESSION, support_row_ids=row_ids[:-1],
        query_row_id=row_ids[-1], feature_ids=("age", "note"), episode_seed=1,
        query_target=str(target.iloc[-1]), target_protocol_id="p",
        support_targets=tuple(str(v) for v in target.iloc[:-1]),
        regression_scale=500.0, regression_fallback=1750.0,
    )
    return table, episode


def test_the_vendored_map_is_current_and_covers_every_suite_family():
    names = build_target_names()
    assert json.loads(MAP_PATH.read_text()) == {"map_id": target_name_map_id(names), "names": names}
    assert names[FAMILY] == "charges"
    assert names["ba-fitness_club"] == "attended"
    assert names["mt-fake-job-posting"] == "fraudulent"
    assert names["st-aca-federal-upper-limits-wide"] == "ACA FUL"


def test_a_wrong_map_id_is_refused():
    with pytest.raises(ValueError, match="content id"):
        load_target_names("target-names-0000000000")


def test_the_field_at_its_default_leaves_the_contract_unchanged():
    assert RenderingConfig().contract_id == RenderingConfig(target_name_map_id="").contract_id
    assert RenderingConfig(target_name_map_id=MAP_ID).contract_id != RenderingConfig().contract_id
    with pytest.raises(ValueError, match="target axis"):
        RenderingConfig(target_name_map_id=MAP_ID, anonymize_axes="target").validate()


def test_only_the_task_line_changes_and_the_budget_is_fitted_on_the_stored_name():
    table, episode = _table_and_episode()

    # Charges the real name more, so a budget fitted on the shown prompt would keep fewer rows.
    def tokens(text):
        return len(text.split()) + 1000 * text.count('"charges"')

    plain = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=150, budget_tokenizer_name="x"), token_counter=tokens)
    arm = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=150, budget_tokenizer_name="x", target_name_map_id=MAP_ID),
        token_counter=tokens)
    assert 0 < plain.realized_support_count < len(episode.support_row_ids)
    assert arm.realized_support_count == plain.realized_support_count
    assert 'Task: predict "charges" for the query row.' in arm.prompt
    assert arm.prompt == swap_target_name(plain.prompt, FAMILY, build_target_names())
    assert arm.prompt_token_count == tokens(arm.prompt)
    assert arm.direct_completion == plain.direct_completion


def test_rerender_writes_what_the_renderer_writes(tmp_path):
    table, episode = _table_and_episode()
    plain_config, arm_config = RenderingConfig(), RenderingConfig(target_name_map_id=MAP_ID)
    plain_dir = tmp_path / "plain"
    materialize_rendered_examples(
        [render_training_example(table, episode, plain_config)], plain_dir,
        source_episode_manifest_id="episodes-x", rendering_contract_id=plain_config.contract_id,
    )
    config = tmp_path / "arm.json"
    config.write_text(json.dumps({
        "split_manifest_path": str(tmp_path / "split.json"), "split": "evaluation",
        "source_output_dir": str(tmp_path / "arm" / "source"),
        "rendered_output_dir": str(tmp_path / "arm" / "rendered"),
        "evaluation_sampling": {"queries_per_class": 1, "regression_queries_per_table": 1,
                                "support_size": 6, "global_seed": 1,
                                "sampling_version": "disjoint-query-support-v2"},
        "rendering": {"target_name_map_id": MAP_ID},
    }))
    rerender(plain_dir, config)
    (written,) = iter_rendered_examples(tmp_path / "arm" / "rendered")
    assert written.to_dict() == render_training_example(table, episode, arm_config).to_dict()


def test_the_strable_map_names_the_upstream_transform():
    from tabgym.data.target_names import STRABLE_MAP_PATH, build_strable_target_names

    names = build_strable_target_names()
    assert json.loads(STRABLE_MAP_PATH.read_text()) == {"map_id": target_name_map_id(names), "names": names}
    assert names["st-financial-management"] == "asinh(State Share)"
    assert names["st-hospitals"] == "log(BEDS)"
    assert names["st-fts-funding"] == "sign(amountUSD) * log(1 + |amountUSD|)"
    # Upstream did not transform these: a raw regression target and a classification target.
    assert names["st-terms-cc-plans"] == "APR"
    assert names["st-lending-club-loan"] == "loan_status"
    assert sum(name != raw for name, raw in zip(names.values(), (build_target_names()[f] for f in names))) == 61
    assert load_target_names(target_name_map_id(names)) == names


def test_the_shared_map_gives_no_strable_name():
    names = load_target_names(MAP_ID)
    assert not any(family.startswith("st-") for family in names)
    assert names[FAMILY] == "charges"
    with pytest.raises(ValueError, match="target_names_strable.json"):
        swap_target_name('Task: predict "target" for the query row.', "st-hospitals", names)


def test_the_image_map_names_each_family_of_the_image_board():
    from tabgym.data.target_names import IMAGE_MAP_PATH, build_image_target_names

    names = build_image_target_names()
    payload = json.loads(IMAGE_MAP_PATH.read_text())
    assert payload == {"map_id": target_name_map_id(names), "names": names}
    assert len(names) == 20
    # A regression table is on the board only as its 4-bin table.
    assert names["mt-mango-mass-img-q4"] == "Mass(kg)" and "mt-mango-mass-img" not in names
    assert names["mt-petfinder-img"] == "AGE_BIN"
    assert load_target_names(payload["map_id"]) == names
    # The shared map keeps its content id, so the renders of the text suites keep their contract.
    assert MAP_ID == "target-names-f51ad9a7648c8ff73be1"
