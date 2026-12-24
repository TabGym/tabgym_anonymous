"""Binary and multiclass AUC are different quantities and must be separable.

Macro one-vs-rest AUC on a 3-class table runs systematically higher than binary
AUC -- on TabArena at k=64, TabPFN scores 0.929 across three multiclass tables
against 0.715 across twenty binary ones. Averaging them produces a headline
number that is a mean over two metrics, pulled up by whichever tables happen to
have more classes.

The column filters rather than relabels. Collapsing multiclass tables to binary
would invent a positive class and report on tasks the benchmarks do not define,
which is precisely the mismatch that had to be undone for tae and steel.
"""

import json

import pytest

from tabgym.leaderboard.explorer_data import CLASS_KINDS, TIDY_COLUMNS, load_episode_baselines
from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS


def _payload(path, table_classes):
    predictions = []
    for table, labels in table_classes.items():
        for i, gold in enumerate(labels * 2):
            probs = {l: (0.8 if l == gold else 0.2 / max(len(labels) - 1, 1)) for l in labels}
            predictions.append({
                "episode_id": f"{table}-{i}", "table_id": table,
                "task_type": "classification", "prediction": gold, "gold": gold,
                "correct": True, "probabilities": probs, "support_classes": labels,
            })
    path.write_text(json.dumps({
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "episode_dir": "/x/tabarena-benchmark/k32/source",
        "episode_count": len(predictions), "succeeded": len(predictions),
        "predictions": predictions,
    }))
    return path


def test_the_column_exists_in_the_schema():
    assert "class_kind" in TIDY_COLUMNS
    assert set(CLASS_KINDS) == {"binary", "multiclass", "regression", "unknown"}


def test_binary_and_multiclass_tables_are_labelled(tmp_path):
    frame = load_episode_baselines([_payload(tmp_path / "r.json", {
        "two": ["no", "yes"],
        "three": ["a", "b", "c"],
    })])
    kinds = frame.groupby("dataset")["class_kind"].first().to_dict()
    assert kinds["two"] == "binary"
    assert kinds["three"] == "multiclass"


def test_filtering_to_binary_excludes_multiclass_tables(tmp_path):
    frame = load_episode_baselines([_payload(tmp_path / "r.json", {
        "two": ["no", "yes"], "three": ["a", "b", "c"],
    })])
    binary = frame[frame["class_kind"] == "binary"]
    assert set(binary["dataset"]) == {"two"}


def test_regression_rows_are_marked_rather_than_left_blank(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "episode_dir": "/x/tabarena-benchmark/k32/source",
        "episode_count": 2, "succeeded": 2,
        "predictions": [
            {"episode_id": f"e{i}", "table_id": "reg", "task_type": "regression",
             "prediction": float(i), "gold": float(i) + 1.0, "regression_scale": 2.0}
            for i in range(2)
        ],
    }))
    frame = load_episode_baselines([path])
    assert set(frame["class_kind"]) == {"regression"}
    values = frame.set_index("metric")["value"].to_dict()
    assert values["mae"] == pytest.approx(1.0)
    assert values["rmse"] == pytest.approx(1.0)
    assert values["normalized_mae"] == pytest.approx(0.5)
    assert values["normalized_rmse"] == pytest.approx(0.5)


def test_no_row_leaves_the_kind_null(tmp_path):
    # A null would silently drop rows from every filter that uses the column.
    frame = load_episode_baselines([_payload(tmp_path / "r.json", {
        "two": ["no", "yes"], "four": ["a", "b", "c", "d"],
    })])
    assert frame["class_kind"].notna().all()
    assert set(frame["class_kind"]) <= set(CLASS_KINDS)
