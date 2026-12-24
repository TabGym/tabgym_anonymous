"""The run index: every run in one place, with what it ran on and what it cost."""

from __future__ import annotations

import json
from pathlib import Path

from tabgym.leaderboard.run_index import scan_runs, total_gpu_hours


def _run(root: Path, name: str, **overrides):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "job_id": "training-abc",
        "status": "complete",
        "stage": "direct_sft",
        "train_manifest_id": "episodes-1",
        "config": {
            "base_model_name_or_path": "Qwen/Qwen3.5-9B",
            "sft": {"runtime": {"metric_for_best_model": "eval_classification_roc_auc"}},
        },
        "compute": {
            "host": "box-a", "accelerator": "NVIDIA RTX PRO 6000", "device_count": 1,
        },
        "resources": {
            "gpu_hours": 2.5, "wall_clock_hours": 2.5,
            "started_at": "2026-09-01T00:00:00+00:00",
            "completed_at": "2026-09-01T02:30:00+00:00",
        },
        "task_metrics": {"eval_classification_roc_auc": 0.812},
    }
    meta.update(overrides)
    (directory / "stage_meta.json").write_text(json.dumps(meta))
    return directory


def test_index_reports_the_card_and_the_gpu_time(tmp_path):
    _run(tmp_path, "qwen35-9b-cls/run-a")
    (row,) = scan_runs(tmp_path)
    assert row["run"] == "qwen35-9b-cls/run-a"
    assert row["host"] == "box-a"
    assert row["accelerator"] == "NVIDIA RTX PRO 6000"
    assert row["gpu_hours"] == 2.5
    assert row["metric"] == "eval_classification_roc_auc"
    assert row["value"] == 0.812


def test_run_directory_is_reported_portably(tmp_path, monkeypatch):
    from tabgym.core.paths import ARTIFACT_ROOT_ENV, ARTIFACT_ROOT_TOKEN

    monkeypatch.setenv(ARTIFACT_ROOT_ENV, str(tmp_path))
    _run(tmp_path, "recipe/run-a")
    (row,) = scan_runs(tmp_path)
    # Portable so an index built on Cluster and one built here concatenate.
    assert row["run_dir"] == f"{ARTIFACT_ROOT_TOKEN}/recipe/run-a"


def test_gpu_hours_total_over_runs(tmp_path):
    _run(tmp_path, "a")
    _run(tmp_path, "b", resources={"gpu_hours": 0.5})
    assert total_gpu_hours(scan_runs(tmp_path)) == 3.0


def test_a_run_without_resource_accounting_contributes_nothing(tmp_path):
    """An invented number in a compute total is worse than a partial one."""

    _run(tmp_path, "old-run", resources={})
    (row,) = scan_runs(tmp_path)
    assert row["gpu_hours"] is None
    assert total_gpu_hours([row]) == 0.0


def test_metric_comes_from_the_run_s_own_selection_metric(tmp_path):
    _run(
        tmp_path, "regression-run",
        config={"sft": {"runtime": {"metric_for_best_model": "eval_regression_rmse"}}},
        task_metrics={"eval_regression_rmse": 1.25, "eval_classification_roc_auc": 0.9},
    )
    (row,) = scan_runs(tmp_path)
    assert (row["metric"], row["value"]) == ("eval_regression_rmse", 1.25)


def test_missing_artifact_root_yields_no_rows(tmp_path):
    assert scan_runs(tmp_path / "absent") == []


def test_unreadable_stage_meta_is_reported_not_raised(tmp_path):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "stage_meta.json").write_text("{not json")
    (row,) = scan_runs(tmp_path)
    assert row["status"] == "unreadable"
