import numpy as np
import pandas as pd

from tabgym.data.t4 import row_dedup


def _write(tmp_path, name, frame):
    path = tmp_path / f"{name}.parquet"
    frame.to_parquet(path)
    return str(path)


def test_renamed_reordered_subset_is_a_copy(tmp_path):
    base = pd.DataFrame({"age": range(100), "sex": ["m", "f"] * 50, "score": np.arange(100) * 1.5})
    copy = base.iloc[:60][["score", "age", "sex"]].rename(columns={"age": "Age", "sex": "Gender"})
    other = pd.DataFrame({"x": range(1000, 1100), "y": ["a"] * 100})
    paths = [_write(tmp_path, n, f) for n, f in (("base", base), ("copy", copy), ("other", other))]
    groups = row_dedup.copy_groups(row_dedup.hash_tables(paths, workers=1))
    assert groups[0] == groups[1] != groups[2]


def test_cap_keeps_fixed_tables_and_one_table_per_target():
    groups = np.array([0, 0, 0, 0, 1])
    targets = ["gender", "Gender ", "pick", "age", "gender"]
    # Table 0 is already in a corpus. Table 1 repeats its target, table 2 is a
    # new task on the same rows, table 3 exceeds the cap of 2.
    assert row_dedup.cap_copies(groups, targets, fixed=1, cap=2) == [0, 2, 4]


def test_unreadable_table_is_its_own_group(tmp_path):
    good = _write(tmp_path, "good", pd.DataFrame({"a": range(10)}))
    groups = row_dedup.copy_groups(row_dedup.hash_tables([good, str(tmp_path / "missing.parquet")], workers=1))
    assert groups[0] != groups[1]
