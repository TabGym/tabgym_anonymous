"""T4 parquet tables must load as NormalizedTable objects.

T4 has no registry entry, so the curated loader cannot be used. These cover the
three things raw web tables break: the target is named in a manifest rather than
marked in the file, binned tables must reuse the exact quantile edges frozen at
selection time, and column names are frequently blank or duplicated.
"""

import json

import numpy as np
import pandas as pd
import pytest

from tabgym.data.t4.target_selection import (
    ModelBasedTargetSelector,
    TargetConfig,
    _summarize_column,
)
from tabgym.data.t4.tables import load_t4_table, t4_table_loader
from tabgym.core.targets import TaskType


def _write(tmp_path, frame, name="t.parquet"):
    frame.to_parquet(tmp_path / name)
    return name


def test_classification_table_loads(tmp_path):
    frame = pd.DataFrame({"a": range(20), "b": list("xy") * 10,
                          "label": ["p", "q"] * 10})
    entry = {"path": _write(tmp_path, frame), "target": "label",
             "task_type": "classification", "table_id": "t4-1"}
    table = load_t4_table(entry, tmp_path)
    assert table.task_type == TaskType.CLASSIFICATION
    assert table.target_name == "label"
    assert "label" not in table.features.columns
    assert len(table.row_ids) == 20


def test_regression_target_is_numeric(tmp_path):
    frame = pd.DataFrame({"a": range(20), "y": [float(i) * 1.5 for i in range(20)]})
    entry = {"path": _write(tmp_path, frame), "target": "y",
             "task_type": "regression", "table_id": "t4-2"}
    table = load_t4_table(entry, tmp_path)
    assert table.task_type == TaskType.REGRESSION
    assert table.target.dtype.kind == "f"


def test_binned_regression_uses_the_frozen_edges(tmp_path):
    # Edges frozen at selection time must be reapplied exactly; recomputing them
    # from the loaded rows would let class boundaries drift.
    frame = pd.DataFrame({"a": range(40), "y": [float(i) for i in range(40)]})
    entry = {"path": _write(tmp_path, frame), "target": "y",
             "task_type": "classification", "table_id": "t4-3",
             "bin_edges": [9.5, 19.5, 29.5]}
    table = load_t4_table(entry, tmp_path)
    assert table.task_type == TaskType.CLASSIFICATION
    assert sorted(table.target.unique()) == ["q1", "q2", "q3", "q4"]
    # Ten rows per quartile given the edges above.
    assert table.target.value_counts().tolist() == [10, 10, 10, 10]


def test_blank_column_names_are_repaired(tmp_path):
    # Parquet forbids duplicate column names, so the duplicate branch of
    # _clean_columns cannot be reached from a real file; blank and whitespace
    # names can and do occur in scraped tables.
    frame = pd.DataFrame([[1, 2, 3, "a"], [4, 5, 6, "b"]] * 5)
    frame.columns = ["", "  ", "ok", "label"]
    entry = {"path": _write(tmp_path, frame), "target": "label",
             "task_type": "classification", "table_id": "t4-4"}
    table = load_t4_table(entry, tmp_path)
    names = list(table.features.columns)
    assert len(names) == len(set(names)), "feature names must be unique"
    assert all(n.strip() for n in names), "feature names must be non-empty"


def test_missing_target_rows_are_dropped(tmp_path):
    frame = pd.DataFrame({"a": range(10), "y": [1.0, None] * 5})
    entry = {"path": _write(tmp_path, frame), "target": "y",
             "task_type": "regression", "table_id": "t4-5"}
    table = load_t4_table(entry, tmp_path)
    assert len(table.row_ids) == 5


def test_blank_classification_targets_are_dropped(tmp_path):
    frame = pd.DataFrame({
        "a": range(8),
        "label": ["yes", "", "no", "   ", "yes", "no", "yes", "no"],
    })
    entry = {"path": _write(tmp_path, frame), "target": "label",
             "task_type": "classification", "table_id": "t4-blank-labels"}
    table = load_t4_table(entry, tmp_path)
    assert len(table.row_ids) == 6
    assert set(table.target) == {"yes", "no"}


def test_loader_skips_broken_tables_without_failing_the_split(tmp_path):
    good = pd.DataFrame({"a": range(20), "y": [float(i) for i in range(20)]})
    good.to_parquet(tmp_path / "good.parquet")
    corpus = {"tables": [
        {"path": "good.parquet", "target": "y", "task_type": "regression",
         "table_id": "ok"},
        {"path": "absent.parquet", "target": "y", "task_type": "regression",
         "table_id": "broken"},
    ]}
    (tmp_path / "manifest.json").write_text(json.dumps(corpus))

    class Record:
        def __init__(self, table_id): self.table_id, self.split = table_id, "train"

    class Manifest:
        records = [Record("ok"), Record("broken")]

    load = t4_table_loader(tmp_path / "manifest.json")
    tables = load(Manifest(), split="train")
    assert [t.table_id for t in tables] == ["ok"]


def test_loader_raises_when_nothing_loads(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"tables": []}))

    class Manifest:
        records = []

    load = t4_table_loader(tmp_path / "manifest.json")
    with pytest.raises(ValueError, match="no T4 tables"):
        load(Manifest(), split="train")


def test_target_summary_matches_the_frozen_scorer_feature_contract():
    selector = ModelBasedTargetSelector(config=TargetConfig())
    expected = selector._clf.get_booster().feature_names

    for series in (
        pd.Series([1.0, 2.0, 2.0, np.nan], name="numeric_value"),
        pd.Series([True, False, True, True], name="is_valid"),
        pd.Series(["a", "bb", "a", None], name="category_name", dtype="object"),
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-03", None]), name="date"),
    ):
        summary = _summarize_column(series)
        assert len(summary) == 46
        assert set(summary.index) == set(expected)
        if pd.api.types.is_bool_dtype(series):
            assert not np.isnan(summary["num_std"])
            assert np.isnan(summary["bool_bool_mean"])
        score = selector._score_column(series)
        assert np.isfinite(score)
        assert 0.0 <= score <= 1.0
