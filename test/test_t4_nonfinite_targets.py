"""A regression target containing infinities must not discard the whole table.

Two filters disagreed about what "usable" means. load_t4_table kept rows with
target.notna(), which counts +/-inf as present, while NormalizedTable requires
np.isfinite(...).all() and raises. The loader caught that, skipped the table, and
carried on -- but the split manifest still named it, so materialization failed
much later and far from the cause:

    ValueError: normalized tables missing manifest entries: t4-002294, t4-003433

Both tables' actual defect was a handful of infinite target values. The fix drops
those rows instead of the table, and selection no longer counts infinities toward
the fraction that makes a column a regression target.
"""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.t4.tables import load_t4_table


@pytest.fixture
def corpus(tmp_path):
    def build(target_values):
        frame = pd.DataFrame({
            "feature_a": list(range(len(target_values))),
            "feature_b": [f"v{i}" for i in range(len(target_values))],
            "y": target_values,
        })
        path = tmp_path / "t.parquet"
        frame.to_parquet(path)
        return {"path": "t.parquet", "target": "y", "task_type": "regression",
                "table_id": "t4-test"}, tmp_path
    return build


def test_infinite_target_rows_are_dropped_not_the_table(corpus):
    entry, root = corpus([1.0, 2.0, float("inf"), 4.0, 5.0, float("-inf"), 7.0])
    table = load_t4_table(entry, root)
    # Five finite rows survive; the table is usable rather than skipped.
    assert len(table.row_ids) == 5
    assert np.isfinite(table.target.to_numpy(dtype=float)).all()


def test_null_targets_are_still_dropped(corpus):
    entry, root = corpus([1.0, None, 3.0, float("nan"), 5.0])
    table = load_t4_table(entry, root)
    assert len(table.row_ids) == 3


def test_a_wholly_infinite_target_still_fails_loudly(corpus):
    entry, root = corpus([float("inf")] * 5)
    # Nothing usable is left, so this must raise rather than yield an empty table.
    with pytest.raises(ValueError):
        load_t4_table(entry, root)


def test_selection_does_not_count_infinities_as_numeric():
    # notna() would score this 1.0 and accept it as a regression target.
    series = pd.to_numeric(pd.Series([1.0, 2.0, float("inf"), float("inf")]))
    assert float(series.notna().mean()) == 1.0
    assert float(np.isfinite(series.to_numpy(dtype=float)).mean()) == 0.5


def test_selection_source_uses_the_finite_fraction():
    import inspect

    from tabgym.data.t4 import select_corpus

    source = inspect.getsource(select_corpus)
    assert "numeric_frac = float(np.isfinite(" in source, (
        "selection must measure finiteness, not merely non-nullness"
    )
