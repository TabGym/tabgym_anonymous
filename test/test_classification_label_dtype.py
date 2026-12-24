"""Classification labels must be strings before they reach episode sampling.

Two routes stringify a label and they agree only for str inputs:

    class_choices  -> table.target.astype(str).unique()   # pandas formatting
    query_target   -> str(table.target.loc[row_id])       # Python formatting

For a datetime64 target those differ -- '2021-06-28' versus
'2021-06-28 00:00:00' -- so an episode's own query label looked absent from the
declared class list and materialization of a 3900-table corpus died with:

    ValueError: classification query target is not a declared class

The builder that constructs tables from raw frames coerced labels with
astype(str), but load_t4_table constructs NormalizedTable directly and bypassed
it. These pin both the coercion and the guard.
"""

import pandas as pd
import pytest

from tabgym.data.tables import NormalizedTable
from tabgym.data.t4.tables import load_t4_table
from tabgym.core.targets import TaskType


def _table(target_values):
    row_ids = tuple(f"r{i}" for i in range(len(target_values)))
    features = pd.DataFrame(
        {"f": list(range(len(target_values)))}, index=list(row_ids)
    )
    return NormalizedTable(
        table_id="t", source_family_id="t", task_type=TaskType.CLASSIFICATION,
        features=features, target=pd.Series(target_values, index=list(row_ids)),
        row_ids=row_ids, target_name="y",
    )


def test_datetime_labels_are_rejected_at_construction():
    table = _table(pd.to_datetime(["2021-06-28", "2021-07-01"] * 2))
    with pytest.raises(ValueError, match="must be strings"):
        table.validate()


def test_numeric_labels_are_rejected_at_construction():
    with pytest.raises(ValueError, match="must be strings"):
        _table([1, 2, 1, 2]).validate()


def test_string_labels_validate():
    _table(["a", "b", "a", "b"]).validate()


def test_the_two_stringification_routes_disagree_for_datetimes():
    # The premise of the bug: this is why coercion is required, not optional.
    series = pd.to_datetime(pd.Series(["2021-06-28", "2021-07-01"]))
    assert set(series.astype(str)) == {"2021-06-28", "2021-07-01"}
    assert str(series.loc[0]) == "2021-06-28 00:00:00"
    assert str(series.loc[0]) not in set(series.astype(str))


def test_t4_loader_coerces_a_datetime_target_to_strings(tmp_path):
    frame = pd.DataFrame({
        "feature_a": list(range(6)),
        "y": pd.to_datetime(["2021-06-28", "2021-07-01", "2021-07-05"] * 2),
    })
    frame.to_parquet(tmp_path / "t.parquet")
    table = load_t4_table(
        {"path": "t.parquet", "target": "y", "task_type": "classification",
         "table_id": "t4-dt"},
        tmp_path,
    )
    table.validate()
    # Every label a query could draw is present in the declared class list.
    assert {str(table.target.loc[r]) for r in table.row_ids} <= set(table.class_choices)
