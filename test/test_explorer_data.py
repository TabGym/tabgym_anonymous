"""The explorer's loaders must normalize every source to one tidy schema."""

import json
import math
import warnings

import pandas as pd
import pytest

from tools.audit_final_matrix import (
    BASE_MODEL,
    FOUNDATIONS,
    GBDTS,
    LLMTABBENCH_SEEDS,
    SHOTS,
    audit_frame,
    beyondarena_required_table_ids,
    selected_labels,
    validate_sft_handoff,
)
from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS
from tabgym.benchmark.episode_baselines import (
    PREPROCESSING_VERSION,
    TABICL_EXECUTION_VERSION,
    TABICL_REGRESSION_NA_MESSAGE,
    TABICL_REGRESSION_EXECUTION_FIELD,
    TABICL_REGRESSION_EXECUTION_VERSION,
    TABFM_EXECUTION_VERSION,
    TABPFNV3_EXECUTION_VERSION,
    TABPFNV35_EXECUTION_VERSION,
)
from tabgym.core.ids import stable_id
from tabgym.leaderboard.explorer_data import (
    TIDY_COLUMNS,
    _table_log_loss,
    _table_roc_auc,
    combine,
    coverage_completeness,
    load_coverage_contract,
    load_tabgym_aggregations,
    load_episode_baselines,
    load_llmtabbench_baselines,
)


def test_tabicl_loader_emits_regression_only_from_regressor_rows(tmp_path):
    path = tmp_path / "tabicl.json"
    payload = {
        "model": "icl",
        "tabicl_execution_version": "obsolete",
        "episode_dir": "/tmp/beyondarena-core/k8/source",
        "predictions": [{
            "table_id": "c", "task_type": "classification", "gold": "0",
            "episode_id": "classification-1",
            "prediction": "0", "correct": True,
            "probabilities": {"0": 0.8, "1": 0.2},
            "support_classes": ["0", "1"],
        }],
    }
    path.write_text(json.dumps(payload))
    assert load_episode_baselines([path]).empty

    payload["tabicl_execution_version"] = TABICL_EXECUTION_VERSION
    payload.update({"episode_count": 2, "succeeded": 1})
    payload["predictions"][0]["tabicl_execution_version"] = TABICL_EXECUTION_VERSION
    payload["predictions"].append({
        "table_id": "r", "task_type": "regression", "gold": 2.0,
        "episode_id": "regression-1",
        "error": f"ValueError: {TABICL_REGRESSION_NA_MESSAGE}",
        "tabicl_execution_version": TABICL_EXECUTION_VERSION,
    })
    path.write_text(json.dumps(payload))
    frame = load_episode_baselines([path])
    assert not frame.empty
    assert set(frame["task_type"]) == {"classification"}

    # A cell with TabICLRegressor rows reports the regression table too.
    payload["succeeded"] = 2
    payload["predictions"][1] = {
        "table_id": "r", "task_type": "regression", "gold": 2.0, "prediction": 1.5,
        "regression_scale": 1.0, "episode_id": "regression-1",
        "tabicl_execution_version": TABICL_EXECUTION_VERSION,
        TABICL_REGRESSION_EXECUTION_FIELD: TABICL_REGRESSION_EXECUTION_VERSION,
    }
    path.write_text(json.dumps(payload))
    frame = load_episode_baselines([path])
    assert set(frame["task_type"]) == {"classification", "regression"}

    # A scored regression row without the regressor contract voids the cell.
    del payload["predictions"][1][TABICL_REGRESSION_EXECUTION_FIELD]
    path.write_text(json.dumps(payload))
    assert load_episode_baselines([path]).empty


def test_episode_loader_rejects_truncated_or_error_bearing_baseline(tmp_path):
    path = tmp_path / "xgb.json"
    prediction = {
        "episode_id": "e1", "table_id": "c", "task_type": "classification",
        "gold": "0", "prediction": "0", "correct": True,
        "probabilities": {"0": 0.8, "1": 0.2},
        "support_classes": ["0", "1"],
    }
    payload = {
        "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1], "episode_dir": "/tmp/beyondarena-core/k8/source",
        "episode_count": 1, "succeeded": 1, "predictions": [prediction],
    }
    path.write_text(json.dumps(payload))
    assert not load_episode_baselines([path]).empty

    payload["episode_count"] = 2
    path.write_text(json.dumps(payload))
    assert load_episode_baselines([path]).empty

    payload.update({"episode_count": 1, "succeeded": 0})
    payload["predictions"][0]["error"] = "failed"
    path.write_text(json.dumps(payload))
    assert load_episode_baselines([path]).empty


@pytest.mark.parametrize(
    ("model", "field", "version"),
    [
        ("tabpfnv3", "tabpfnv3_execution_version", TABPFNV3_EXECUTION_VERSION),
        ("tabpfnv3p5", "tabpfnv35_execution_version", TABPFNV35_EXECUTION_VERSION),
    ],
)
def test_new_foundation_loader_requires_pinned_execution_contract(
    tmp_path, model, field, version,
):
    path = tmp_path / f"{model}.json"
    payload = {
        "model": model,
        "episode_dir": "/tmp/beyondarena-core/k8/source",
        "episode_count": 1,
        "succeeded": 1,
        "predictions": [{
            "episode_id": "e1", "table_id": "c",
            "task_type": "classification", "gold": "0",
            "prediction": "0", "correct": True,
            "probabilities": {"0": 0.8, "1": 0.2},
            "support_classes": ["0", "1"],
        }],
    }
    path.write_text(json.dumps(payload))
    assert load_episode_baselines([path]).empty

    payload[field] = version
    path.write_text(json.dumps(payload))
    assert not load_episode_baselines([path]).empty


def test_multiclass_log_loss_penalizes_an_unoffered_gold_class():
    score = _table_log_loss([{
        "gold": "missing", "probabilities": {"seen-a": 0.6, "seen-b": 0.4},
    }])
    assert score == pytest.approx(-math.log(1e-12))


def test_llmtabbench_results_become_tidy_rows(tmp_path):
    payload = {
        "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "results": [
            {"dataset": "adult", "shot": 8, "seed": 864, "roc_auc": 0.71,
             "raw_roc_auc": 0.71, "f1": 0.6},
            {"dataset": "adult", "shot": 8, "seed": 460, "error": "boom"},
        ],
    }
    path = tmp_path / "xgb.json"
    path.write_text(json.dumps(payload))
    frame = load_llmtabbench_baselines([path])
    assert list(frame.columns) == TIDY_COLUMNS
    # Three metrics from the one good record; the errored cell is dropped.
    assert len(frame) == 3
    assert set(frame["metric"]) == {"roc_auc", "raw_roc_auc", "f1"}
    assert frame["benchmark"].unique().tolist() == ["llmtabbench"]
    assert frame["class_kind"].unique().tolist() == ["binary"]
    assert frame["shot"].unique().tolist() == [8]


def test_missing_and_malformed_files_are_skipped(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    frame = load_llmtabbench_baselines([bad, tmp_path / "absent.json"])
    assert frame.empty
    assert list(frame.columns) == TIDY_COLUMNS


def test_coverage_is_per_model_shot_and_task_type():
    rows = []
    for shot, task_type, count in ((4, "classification", 3), (4, "regression", 2),
                                   (8, "classification", 3), (8, "regression", 1)):
        rows.extend({"model": "m", "shot": shot, "task_type": task_type,
                     "dataset": f"{task_type}-{index}"} for index in range(count))
    frame = pd.DataFrame(rows)
    coverage = {
        "evaluable_task_count": 5,
        "evaluable_task_type_counts": {"classification": 3, "regression": 2},
    }

    complete = coverage_completeness(frame, coverage)

    assert len(complete) == 4
    states = {
        (int(row.shot), row.task_type): (row.observed, row.evaluable, row.complete)
        for row in complete.itertuples()
    }
    assert states[(4, "classification")] == (3, 3, True)
    assert states[(4, "regression")] == (2, 2, True)
    assert states[(8, "classification")] == (3, 3, True)
    assert states[(8, "regression")] == (1, 2, False)


def test_aggregation_rows(tmp_path):
    payload = {
        "checkpoint_id": "training-abc",
        "benchmark": "tabgym-internal",
        "tables": [{"table_id": "T1", "metrics": {"balanced_accuracy": 0.8, "note": "x"}}],
    }
    path = tmp_path / "aggregation.json"
    path.write_text(json.dumps(payload))
    frame = load_tabgym_aggregations([path])
    # Non-numeric metric values are ignored rather than crashing the loader.
    assert len(frame) == 1
    assert frame.iloc[0]["metric"] == "balanced_accuracy"
    assert frame.iloc[0]["model"] == "training-abc"


def test_annealed_checkpoint_cells_get_their_own_table_count(tmp_path):
    # The WSD-S ledger once gave annealed-checkpoint cells the final adapter's label.
    label = "olmo3-7b-instruct-kmix128-nested-wsds-256000-tables-6c4be926"
    for step in (16000, None):
        cell = tmp_path / (f"k8-step{step}" if step else "k8")
        (cell / "aggregation").mkdir(parents=True)
        (cell / "evaluation.json").write_text(json.dumps({"config": {
            "checkpoint_step": step,
            "training_config_path": "/elsewhere/tabgym/configs/post_training/olmo3_7b_instruct_kmix128_nested_wsds.json",
        }}))
        (cell / "aggregation" / "aggregation.json").write_text(json.dumps({
            "model_label": label, "benchmark": "strable-real-target-budget64k", "support_size": 8,
            "table_metrics": [{"table_id": "t", "task_type": "classification", "metrics": {"roc_auc": 0.7}}],
        }))
    frame = load_tabgym_aggregations(sorted(tmp_path.rglob("aggregation.json")))
    assert set(frame["model"]) == {label, label.replace("-256000-tables-", "-16000-tables-")}


def test_real_aggregation_shape_preserves_reporting_metadata(tmp_path):
    payload = {
        "config": {
            "benchmark": "beyondarena", "model_label": "t4-sft-4k",
            "support_size": 16,
        },
        "table_metrics": [
            {
                "table_id": "binary-task", "task_type": "classification",
                "classification_kind": None, "protocol_metric": "roc_auc",
                "condition": {}, "metrics": {"protocol_roc_auc": 0.72},
            },
            {
                "table_id": "regression-task", "task_type": "regression",
                "classification_kind": None,
                "protocol_metric": "root_mean_squared_error", "condition": {},
                "metrics": {"normalized_rmse": 0.4},
            },
        ],
    }
    path = tmp_path / "aggregation.json"
    path.write_text(json.dumps(payload))
    frame = load_tabgym_aggregations([path])
    assert set(frame["benchmark"]) == {"beyondarena"}
    assert set(frame["model"]) == {"t4-sft-4k"}
    assert set(frame["shot"]) == {16}
    assert dict(zip(frame["dataset"], frame["class_kind"], strict=True)) == {
        "binary-task": "binary", "regression-task": "regression",
    }


def test_native_aggregation_uses_upstream_dataset_comparison_key(tmp_path):
    payload = {
        "config": {
            "benchmark": "llmtabbench", "model_label": "qwen-init",
        },
        "table_metrics": [{
            "table_id": "llmtabbench:adult",
            "task_type": "classification",
            "classification_kind": None,
            "protocol_metric": "roc_auc",
            "condition": {"shot": 4, "seed": 142},
            "metrics": {"roc_auc": 0.72},
        }],
    }
    path = tmp_path / "aggregation.json"
    path.write_text(json.dumps(payload))
    frame = load_tabgym_aggregations([path])
    assert frame.iloc[0]["dataset"] == "adult"


def test_combine_preserves_schema_and_is_empty_safe():
    empty = combine()
    assert list(empty.columns) == TIDY_COLUMNS and empty.empty
    frame = pd.DataFrame(
        [{c: None for c in TIDY_COLUMNS}]
    )
    frame.loc[0, ["benchmark", "model", "dataset", "metric", "value", "source"]] = [
        "tabarena", "xgb", "d", "roc_auc", 0.5, "wandb",
    ]
    second = frame.copy()
    second["shot"] = 4
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        combined = combine(frame, second, empty)
    assert len(combined) == 2
    assert list(combined.columns) == TIDY_COLUMNS
    assert combined["shot"].isna().sum() == 1


def test_coverage_contract_uses_first_valid_file(tmp_path):
    malformed = tmp_path / "bad.json"
    malformed.write_text("not-json")
    valid = tmp_path / "coverage.json"
    valid.write_text(json.dumps({"beyondarena": {"evaluable_task_count": 457}}))
    assert load_coverage_contract([malformed, valid])["beyondarena"][
        "evaluable_task_count"
    ] == 457


def _complete_final_matrix_frame(scale_labels):
    rows = []
    beyond_models = [*GBDTS, *FOUNDATIONS, BASE_MODEL, *scale_labels]
    for model in beyond_models:
        for shot in SHOTS:
            rows.append({
                "benchmark": "beyondarena", "model": model, "shot": shot,
                "task_type": "classification", "class_kind": "binary",
                "metric": "roc_auc", "dataset": "c", "value": 1.0,
            })
            rows.append({
                "benchmark": "beyondarena", "model": model, "shot": shot,
                "task_type": "classification", "class_kind": "binary",
                "metric": "num_queries", "dataset": "c", "value": 10.0,
            })
            rows.append({
                "benchmark": "beyondarena", "model": model, "shot": shot,
                "task_type": "regression", "metric": "normalized_rmse",
                "dataset": "r", "value": 1.0,
            })
            rows.append({
                "benchmark": "beyondarena", "model": model, "shot": shot,
                "task_type": "regression", "metric": "num_queries",
                "dataset": "r", "value": 10.0,
            })
    for model in beyond_models:
        for shot in SHOTS:
            for seed in LLMTABBENCH_SEEDS:
                rows.append({
                    "benchmark": "llmtabbench", "model": model, "shot": shot,
                    "task_type": "classification", "metric": "roc_auc",
                    "dataset": "l", "seed": seed, "value": 1.0,
                })
                rows.append({
                    "benchmark": "llmtabbench", "model": model, "shot": shot,
                    "task_type": "classification", "metric": "num_queries",
                    "dataset": "l", "seed": seed, "value": 100.0,
                })
    return pd.DataFrame(rows)


def test_final_matrix_audit_is_task_specific_and_detects_one_missing_cell():
    scale_labels = [f"scale-{size}" for size in (2000, 4000, 8000, 16000, 32000)]
    frame = _complete_final_matrix_frame(scale_labels)
    coverage = {
        "beyondarena": {
            "evaluable_task_type_counts": {"classification": 1, "regression": 1},
        },
        "llmtabbench": {"evaluable_dataset_count": 1},
    }
    complete = audit_frame(frame, scale_labels=scale_labels, coverage=coverage)
    # One cell per model per shot on each of the two benchmarks, counted from
    # the model list rather than written down, so adding a baseline to
    # FOUNDATIONS changes the matrix instead of failing this test.
    models = len(GBDTS) + len(FOUNDATIONS) + 1 + len(scale_labels)
    assert len(complete) == models * len(SHOTS) * 2
    assert complete["complete"].all()
    assert not complete["status"].eq("not_applicable").any()

    baseline_only = audit_frame(frame, scale_labels=[], coverage=coverage)
    assert len(baseline_only) == (models - len(scale_labels)) * len(SHOTS) * 2
    assert baseline_only["complete"].all()

    missing = frame[~(
        frame["benchmark"].eq("beyondarena")
        & frame["model"].eq("scale-32000")
        & frame["shot"].eq(32)
        & frame["task_type"].eq("regression")
    )]
    audited = audit_frame(missing, scale_labels=scale_labels, coverage=coverage)
    gap = audited[~audited["complete"]]
    assert gap[["model", "shot", "task_type"]].to_dict("records") == [{
        "model": "scale-32000", "shot": 32, "task_type": "regression",
    }]


def test_final_matrix_rejects_wrong_query_denominator_with_all_tables_present():
    scale_labels = [f"scale-{size}" for size in (2000, 4000, 8000, 16000, 32000)]
    frame = _complete_final_matrix_frame(scale_labels)
    coverage = {
        "beyondarena": {
            "evaluable_task_type_counts": {"classification": 1, "regression": 1},
        },
        "llmtabbench": {"evaluable_dataset_count": 1},
    }
    wrong = (
        frame["benchmark"].eq("beyondarena")
        & frame["model"].eq("scale-32000")
        & frame["shot"].eq(32)
        & frame["task_type"].eq("regression")
        & frame["metric"].eq("num_queries")
    )
    frame.loc[wrong, "value"] = 9.0
    audited = audit_frame(frame, scale_labels=scale_labels, coverage=coverage)
    gap = audited[~audited["complete"]]
    assert gap[[
        "model", "shot", "task_type", "observed", "expected",
        "observed_query_cells", "expected_query_cells",
    ]].to_dict("records") == [{
        "model": "scale-32000", "shot": 32, "task_type": "regression",
        "observed": 1, "expected": 1,
        "observed_query_cells": 0, "expected_query_cells": 1,
    }]


def test_final_matrix_requires_exact_beyondarena_table_identities():
    scale_labels = [f"scale-{size}" for size in (2000, 4000, 8000, 16000, 32000)]
    frame = _complete_final_matrix_frame(scale_labels)
    coverage = {
        "beyondarena": {
            "evaluable_task_type_counts": {"classification": 1, "regression": 1},
            "unsupported": {"too-long": 1},
        },
        "llmtabbench": {"evaluable_dataset_count": 1},
    }
    manifest = {
        "suite": "beyondarena",
        "tables": [
            {"table_id": "c", "dataset": "classification", "task_type": "classification"},
            {"table_id": "r", "dataset": "regression", "task_type": "regression"},
            {"table_id": "ignored", "dataset": "too-long", "task_type": "classification"},
        ],
    }
    required = beyondarena_required_table_ids(manifest, coverage)
    complete = audit_frame(
        frame, scale_labels=scale_labels, coverage=coverage,
        beyondarena_table_ids=required,
    )
    assert complete["complete"].all()

    substituted = (
        frame["benchmark"].eq("beyondarena")
        & frame["model"].eq(BASE_MODEL)
        & frame["shot"].eq(4)
        & frame["task_type"].eq("classification")
    )
    frame.loc[substituted, "dataset"] = "unrelated-extra"
    audited = audit_frame(
        frame, scale_labels=scale_labels, coverage=coverage,
        beyondarena_table_ids=required,
    )
    gap = audited[~audited["complete"]]
    assert gap[["benchmark", "model", "shot", "missing_datasets"]].to_dict(
        "records"
    ) == [{
        "benchmark": "beyondarena", "model": BASE_MODEL, "shot": 4,
        "missing_datasets": "c",
    }]


def test_selected_scale_contract_requires_all_five_unique_rungs():
    submission = {
        "scales": [
            {"size": size, "model_label": f"scale-{size}"}
            for size in (2000, 4000, 8000, 16000, 32000)
        ],
    }
    assert len(selected_labels(submission)) == 5


def test_final_gate_requires_handoff_to_match_32k_lineage():
    scales = [{
        "size": size, "model_label": f"scale-{size}",
        "training_job_id": f"training-{size}", "final_model_path": f"/models/{size}",
    } for size in (2000, 4000, 8000, 16000, 32000)]
    submission = {"scales": scales}
    handoff = {
        "format_version": "sft-to-grpo-handoff-v1", "status": "verified",
        "submission": {"path": "submission.json", "sha256": "abc"},
        "scales": scales,
        "grpo_parent": {
            "size": 32000, "training_job_id": "training-32000",
            "final_model_path": "/models/32000",
        },
    }
    handoff["handoff_id"] = stable_id("sft-handoff", {
        "submission": handoff["submission"], "scales": scales,
        "grpo_parent": handoff["grpo_parent"],
    })
    validate_sft_handoff(submission, handoff, submission_sha256="abc")
    with pytest.raises(ValueError, match="different submission bytes"):
        validate_sft_handoff(submission, handoff, submission_sha256="other")
    handoff["grpo_parent"]["training_job_id"] = "training-other"
    with pytest.raises(ValueError, match="handoff identity mismatch"):
        validate_sft_handoff(submission, handoff)
    handoff["handoff_id"] = stable_id("sft-handoff", {
        "submission": handoff["submission"], "scales": scales,
        "grpo_parent": handoff["grpo_parent"],
    })
    with pytest.raises(ValueError, match="exact 32k GRPO parent"):
        validate_sft_handoff(submission, handoff)


def test_dataset_group_strips_the_beyondarena_split_suffix():
    from tabgym.leaderboard.explorer_data import dataset_group_for

    assert dataset_group_for("ba-heart_disease_cleveland-s13") == "ba-heart_disease_cleveland"
    assert dataset_group_for("ba-5g_energy_consumption-s0") == "ba-5g_energy_consumption"
    assert dataset_group_for("adult") == "adult"
    assert dataset_group_for("llmtabbench:steel-s1") == "llmtabbench:steel-s1"


def test_and_episode_rows_carry_the_dataset_group(tmp_path):
    aggregation = tmp_path / "aggregation.json"
    aggregation.write_text(json.dumps({
        "benchmark": "beyondarena", "model_label": "m", "support_size": 4,
        "table_metrics": [
            {"table_id": "ba-x-s1", "source_family_id": "ba-x", "task_type": "classification",
             "protocol_metric": "roc_auc", "condition": {"shot": 4},
             "metrics": {"roc_auc": 0.7}},
            {"table_id": "ba-y-s0", "task_type": "regression",
             "protocol_metric": "root_mean_squared_error", "condition": {"shot": 4},
             "metrics": {"normalized_rmse": 0.4}},
        ],
    }))
    frame = load_tabgym_aggregations([aggregation])
    assert frame.set_index("dataset")["dataset_group"].to_dict() == {"ba-x-s1": "ba-x", "ba-y-s0": "ba-y"}

    episodes = tmp_path / "beyondarena-k4-xgb.json"
    episodes.write_text(json.dumps({
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "preprocessing_version": PREPROCESSING_VERSION,
        "episode_dir": "/tmp/beyondarena-core/k4/source", "episode_count": 2, "succeeded": 2,
        "tables_scored": 1, "predictions": [
            {"episode_id": "e1", "table_id": "ba-z-s2", "task_type": "classification",
             "gold": "a", "prediction": "a", "correct": True, "probabilities": {"a": 0.8, "b": 0.2}},
            {"episode_id": "e2", "table_id": "ba-z-s2", "task_type": "classification",
             "gold": "b", "prediction": "b", "correct": True, "probabilities": {"a": 0.3, "b": 0.7}},
        ],
    }))
    baseline_frame = load_episode_baselines([episodes])
    assert set(baseline_frame["dataset_group"]) == {"ba-z"}


def test_strable_class_kinds_and_protocol_rows_reach_the_rating(tmp_path):
    """Every STRABLE problem kind reaches the rating fit on its own metric.

    STRABLE scores binary on ROC AUC, multiclass on log loss and regression on
    normalized RMSE, so a multiclass table filed as binary drops out of the Elo
    while tabular baselines keep their rows.
    """

    from tabgym.leaderboard.rating_table import protocol_scores

    aggregation = tmp_path / "strable.json"
    aggregation.write_text(json.dumps({
        "benchmark": "strable", "model_label": "m", "support_size": 8,
        "table_metrics": [
            {"table_id": "st-a-f0", "source_family_id": "st-a", "task_type": "classification",
             "protocol_metric": "roc_auc", "condition": {"shot": 8},
             "metrics": {"roc_auc": 0.71, "per_class_recall": {"no": 0.6, "yes": 0.8},
                         "protocol_roc_auc": 0.71}},
            {"table_id": "st-b-f0", "source_family_id": "st-b", "task_type": "classification",
             "protocol_metric": "log_loss", "condition": {"shot": 8},
             "metrics": {"macro_ovr_roc_auc": 0.64, "log_loss": 0.9, "protocol_log_loss": 0.9,
                         "per_class_recall": {"x": 0.4, "y": 0.5, "z": 0.6}}},
            {"table_id": "st-c-f0", "source_family_id": "st-c", "task_type": "regression",
             "protocol_metric": "root_mean_squared_error", "condition": {"shot": 8},
             "metrics": {"r2": 0.33, "normalized_rmse": 0.8, "protocol_root_mean_squared_error": 0.8}},
        ],
    }))
    frame = load_tabgym_aggregations([aggregation])
    kinds = frame.drop_duplicates("dataset").set_index("dataset")["class_kind"].to_dict()
    assert kinds == {"st-a-f0": "binary", "st-b-f0": "multiclass", "st-c-f0": "regression"}

    multiclass = frame[frame["dataset"].eq("st-b-f0")].set_index("metric")["value"]
    # The macro one-vs-rest value stays under its own name and is aliased onto
    # the plain metric the protocol names.
    assert multiclass["macro_ovr_roc_auc"] == 0.64
    assert multiclass["roc_auc"] == 0.64

    scores = protocol_scores(frame, benchmark="strable", shots=[8], scope="all")
    assert sorted(scores["dataset"]) == ["st-a-f0", "st-b-f0", "st-c-f0"]
    assert sorted(scores["metric"].unique()) == ["log_loss", "normalized_rmse", "roc_auc"]


def test_beyondarena_multiclass_stays_on_log_loss(tmp_path):
    from tabgym.leaderboard.rating_table import protocol_scores

    aggregation = tmp_path / "beyondarena.json"
    aggregation.write_text(json.dumps({
        "benchmark": "beyondarena", "model_label": "m", "support_size": 4,
        "table_metrics": [
            {"table_id": "ba-m-s0", "source_family_id": "ba-m", "task_type": "classification",
             "protocol_metric": "log_loss", "condition": {"shot": 4},
             "metrics": {"macro_ovr_roc_auc": 0.6, "log_loss": 1.2,
                         "per_class_recall": {"x": 0.4, "y": 0.5, "z": 0.6}}},
        ],
    }))
    frame = load_tabgym_aggregations([aggregation])
    assert set(frame["class_kind"]) == {"multiclass"}
    scores = protocol_scores(frame, benchmark="beyondarena", shots=[4], scope="all")
    assert list(scores["metric"]) == ["log_loss"]


def _multiclass_records(probability_classes, golds):
    """One table's query episodes, each confident in its own gold class.

    A gold class outside ``probability_classes`` gets no mass at all, which is
    what a support-only baseline does with a class its support never contained.
    """

    records = []
    for gold in golds:
        mass = {c: 0.01 for c in probability_classes}
        if gold in mass:
            mass[gold] = 1.0
        records.append({
            "table_id": "t", "task_type": "classification", "gold": gold,
            "probabilities": mass, "support_classes": list(probability_classes),
        })
    return records


def test_roc_auc_scores_a_gold_class_the_support_never_offered():
    # A support-only baseline at k=4 can only emit the classes its four rows
    # contain, while the queries carry the table's whole label space. Scoring
    # that as a miss is the point; dropping the table silently removed the
    # small-k cells where the handicap is largest.
    records = _multiclass_records(
        ("a", "b", "c"), ["a", "b", "c", "d", "a", "b", "c", "d"],
    )
    score = _table_roc_auc(records)
    assert score is not None
    # Three of the four classes asked about are named perfectly; the fourth
    # carries no mass and contributes an uninformative 0.5, so the macro
    # average lands below the 1.0 the same predictions earn without it.
    assert score == pytest.approx((1.0 + 1.0 + 1.0 + 0.5) / 4)
    named_only = _table_roc_auc(
        _multiclass_records(("a", "b", "c"), ["a", "b", "c", "a", "b", "c"])
    )
    assert named_only == pytest.approx(1.0)


def test_roc_auc_ignores_a_predicted_class_no_query_asks_about():
    # The reverse direction is undefined rather than wrong: a one-vs-rest
    # sub-score for a class absent from the gold values has no positives.
    scored = _table_roc_auc(_multiclass_records(("a", "b", "c"), ["a", "b", "a", "b"]))
    plain = _table_roc_auc(_multiclass_records(("a", "b"), ["a", "b", "a", "b"]))
    assert scored == plain


def test_fold_precision_twins_fills_only_the_missing_k():
    import pandas as pd
    from tools.export_model_explorer import fold_precision_twins

    bf16, fp8 = "qwen3.5-122b-a10b-chat-untrained", "qwen3.5-122b-a10b-fp8-chat-untrained"
    frame = pd.DataFrame({
        "model": [bf16, fp8, fp8, "other"],
        "benchmark": ["strable-real-target-budget64k"] * 4,
        "shot": [32, 32, 64, 64],
        "task_type": [None, None, None, "classification"],
        "dataset": ["a", "a", "a", "a"],
    })
    folded = fold_precision_twins(frame)
    assert fp8 not in set(folded["model"])
    assert sorted(folded.loc[folded["model"].eq(bf16), "shot"]) == [32, 64]
    assert len(folded) == 3


def _aggregation_files(root, count=12):
    """Aggregation files of several models, with a core and a full MulTaBench result of one model."""

    paths = []
    for index in range(count):
        cell = root / f"run{index % 4}" / f"k{4 * (1 + index % 2)}-{index}" / "aggregation"
        cell.mkdir(parents=True)
        benchmark = ("multabench-full-budget64k", "multabench-budget64k", "strable")[index % 3]
        payload = {
            "model_label": f"model-{index % 2}", "benchmark": benchmark,
            "support_size": None if index == 5 else 4 * (1 + index % 2),
            "table_metrics": [
                {"table_id": f"mt-table{table}-f0", "task_type": "classification",
                 "metrics": {"roc_auc": 0.5 + 0.01 * index + 0.001 * table, "log_loss": 0.4, "note": "x"}}
                for table in range(3)
            ] + [{"table_id": "mt-prices-q4-f0", "task_type": "classification", "metrics": {"log_loss": 1.0 + index}}],
        }
        path = cell / "aggregation.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
    return sorted(paths)


def test_cached_aggregation_load_equals_the_direct_read(tmp_path, monkeypatch):
    import pandas as pd

    from tabgym.leaderboard import explorer_data

    paths = _aggregation_files(tmp_path / "results")
    monkeypatch.setenv("LOAD_RESULTS_CACHE", "0")
    direct = load_tabgym_aggregations(paths)
    assert direct["benchmark"].nunique() > 2 and len(direct)
    # The core result of a model covers the native tables of its full result.
    rows = [row for path in paths for row in explorer_data._aggregation_file_rows(path)]
    assert any(row["_full"] for row in rows) and len(direct) < len(rows)
    monkeypatch.setenv("LOAD_RESULTS_CACHE", "1")
    monkeypatch.setenv("LOAD_RESULTS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(explorer_data, "AGGREGATION_CACHE_MIN_FILES", 1)
    monkeypatch.setattr(explorer_data, "AGGREGATION_BUCKETS", 5)
    for _ in range(2):  # the second load reads every group from the cache
        pd.testing.assert_frame_equal(load_tabgym_aggregations(paths), direct, check_exact=True)
    assert list((tmp_path / "cache" / "aggregation-frames").glob("*.parquet"))

    # A changed file and a new file reach the frame.
    payload = json.loads(paths[0].read_text())
    payload["table_metrics"][0]["metrics"]["roc_auc"] = 0.123456
    paths[0].write_text(json.dumps(payload) + " ")
    added = tmp_path / "results" / "run9" / "k4" / "aggregation" / "aggregation.json"
    added.parent.mkdir(parents=True)
    added.write_text(json.dumps({**payload, "model_label": "model-new"}))
    paths = sorted([*paths, added])
    cached = load_tabgym_aggregations(paths)
    monkeypatch.setenv("LOAD_RESULTS_CACHE", "0")
    pd.testing.assert_frame_equal(cached, load_tabgym_aggregations(paths), check_exact=True)
    assert 0.123456 in set(cached["value"]) and "model-new" in set(cached["model"])
