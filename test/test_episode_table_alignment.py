"""The baseline scorer loads a table under the row filters its episodes were built with."""

import types

import pandas as pd

from tabgym.data.t4.tables import load_packaged_table
from tabgym.benchmark.episode_baselines import episodes_match_table


def _episode(query, support, labels):
    return types.SimpleNamespace(
        query_row_id=query, support_row_ids=tuple(support), query_target=labels[query],
        support_targets=tuple(labels[r] for r in support),
        task_type=types.SimpleNamespace(value="classification"),
    )


def test_blank_labels_renumber_rows_and_the_check_notices(tmp_path):
    frame = pd.DataFrame({"x": range(5), "y": ["a", " ", "b", "a", "b"]})
    frame.to_parquet(tmp_path / "t.parquet")
    entry = {"path": "t.parquet", "target": "y", "task_type": "classification", "table_id": "t"}
    kept, _ = load_packaged_table(entry, tmp_path, keep_blank_labels=True)
    dropped, _ = load_packaged_table(entry, tmp_path)
    assert len(kept.row_ids) == 5 and len(dropped.row_ids) == 4
    # An episode built while blank labels were a class, drawing r1 (" ") and r4.
    old = _episode("r4", ["r0", "r1", "r2"], dict(zip(kept.row_ids, kept.target)))
    assert episodes_match_table(kept, [old])
    assert not episodes_match_table(dropped, [old])
    # One built after: under the filter r3 is x=4.
    new = _episode("r3", ["r0", "r1"], dict(zip(dropped.row_ids, dropped.target)))
    assert episodes_match_table(dropped, [new]) and not episodes_match_table(kept, [new])
