"""Streaming a table's fingerprint must give the same answer as loading it.

BeyondArena ships tables up to 3.5 GB and an OOM kill arrives as SIGKILL, so
fingerprints are computed by streaming row groups. That is only safe if the
hashes are bit-identical to the whole-frame path: a signature that differs by
construction would never match a T4 copy, and contamination detection would fail
silently while appearing to run.
"""

import numpy as np
import pandas as pd

from tabgym.data.t4.eval_fingerprints import (
    MIN_DISTINCT_VALUES,
    column_signatures,
    schema_signature,
    streaming_signatures,
)


def _write(tmp_path, frame, row_group_size=500):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=row_group_size)
    return path


def _frame(n=5000, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "wide": [f"v{i:06d}" for i in rng.permutation(n)],
        "numeric": rng.randn(n),
        "narrow": rng.choice(["yes", "no"], size=n),
        "with_nulls": [None if i % 7 == 0 else f"x{i % 900}" for i in range(n)],
    })


def test_streaming_matches_whole_frame(tmp_path):
    frame = _frame()
    path = _write(tmp_path, frame)
    schema, columns = streaming_signatures(path)
    assert schema == schema_signature(frame.columns)
    assert sorted(c["hash"] for c in columns) == sorted(
        c["hash"] for c in column_signatures(frame)
    )


def test_values_spread_across_row_groups_still_hash_the_same(tmp_path):
    """The smallest values must be found wherever they land in the file.

    Tracking only what a prefix of row groups contained would produce a
    plausible-looking hash that matches nothing.
    """

    frame = _frame(seed=3)
    coarse = _write(tmp_path / "a", frame, row_group_size=5000)
    fine = _write(tmp_path / "b", frame, row_group_size=97)
    assert streaming_signatures(coarse) == streaming_signatures(fine)


def test_low_cardinality_columns_are_still_dropped(tmp_path):
    """The noise floor survives streaming; boolean flags hash alike everywhere."""

    frame = _frame()
    _, columns = streaming_signatures(_write(tmp_path, frame))
    assert all(c["n_distinct"] >= MIN_DISTINCT_VALUES for c in columns)
    assert len(columns) < len(frame.columns)


def test_nulls_are_excluded_like_the_whole_frame_path(tmp_path):
    frame = pd.DataFrame({"c": [None if i % 3 == 0 else f"v{i}" for i in range(300)]})
    _, columns = streaming_signatures(_write(tmp_path, frame))
    assert [c["hash"] for c in columns] == [c["hash"] for c in column_signatures(frame)]


def test_streaming_sketches_match_the_whole_frame_sketches(tmp_path):
    """The sketch is the row-subset-resistant signal; it must survive streaming.

    A sketch computed differently by the two paths would compare as unrelated to
    itself, so contamination filtering would quietly stop working on exactly the
    multi-gigabyte tables that need the streaming path.
    """

    from tabgym.data.t4.content_overlap import column_sketch

    frame = _frame(seed=5)
    _, columns = streaming_signatures(_write(tmp_path, frame))
    streamed = {tuple(c["sketch"]) for c in columns if c["sketch"]}
    direct = set()
    for name in frame.columns:
        sketch = column_sketch(frame[name].dropna().astype(str).tolist())
        if sketch:
            direct.add(tuple(sketch))
    assert streamed == direct


def test_streaming_withholds_generic_integer_columns(tmp_path):
    """A contiguous integer range matches anything and must not be evidence."""

    frame = pd.DataFrame({
        "row_id": range(3000),
        "value": [f"v{i}" for i in range(3000)],
    })
    _, columns = streaming_signatures(_write(tmp_path, frame))
    sketched = [c for c in columns if c["sketch"]]
    assert len(sketched) == 1, "only the non-generic column may carry a sketch"


def test_streaming_sketch_is_row_group_invariant(tmp_path):
    frame = _frame(seed=6)
    coarse = _write(tmp_path / "a", frame, row_group_size=5000)
    fine = _write(tmp_path / "b", frame, row_group_size=53)
    assert streaming_signatures(coarse) == streaming_signatures(fine)
