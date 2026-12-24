"""Decontamination must be measured against evasions, not asserted.

The previous signal compared one lexicographic sample per column for exact
equality. It caught an identical copy and nothing else: dropping rows moved the
hash, and renaming columns moved the schema hash, so a copy that did both was
invisible while the pipeline reported that content filtering was on.

These are the scenarios a scraped copy actually arrives in. Each one states
whether it must be caught, and the false-positive cases state that they must not
be -- over-blocking costs training data, so the threshold cannot simply be
lowered until everything matches.
"""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.t4.content_overlap import (
    OverlapIndex,
    column_sketch,
    is_generic_integer_column,
    sketch_jaccard,
)


def _frame(rows=2000, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "row_id": np.arange(rows),
        "customer": [f"cust-{rng.randint(0, 10 ** 9)}-{i}" for i in range(rows)],
        "amount": rng.randn(rows).round(6),
        "city": [f"city-{i % 400}" for i in range(rows)],
        "flag": rng.choice(["yes", "no"], size=rows),
    })


def _sketches(frame):
    out = []
    for column in frame.columns:
        sketch = column_sketch(frame[column].dropna().tolist())
        if sketch:
            out.append(sketch)
    return out


def _index(frame, table_id="eval:target"):
    index = OverlapIndex()
    index.add_table(table_id, schema="schema-of-eval", sketches=_sketches(frame))
    return index


def _caught(index, frame, schema=None):
    return index.blocking_table(schema, _sketches(frame)) is not None


# ---------------------------------------------------------------- must catch

def test_an_exact_copy_is_caught():
    frame = _frame()
    assert _caught(_index(frame), frame)


def test_a_row_permuted_copy_is_caught():
    frame = _frame()
    shuffled = frame.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert _caught(_index(frame), shuffled)


def test_a_column_permuted_copy_is_caught():
    frame = _frame()
    assert _caught(_index(frame), frame[list(reversed(frame.columns))])


def test_a_renamed_copy_is_caught_without_any_schema_evidence():
    frame = _frame()
    renamed = frame.rename(columns={c: f"col_{i}" for i, c in enumerate(frame.columns)})
    assert _caught(_index(frame), renamed), "content must stand alone when names are gone"


@pytest.mark.parametrize("fraction", [0.8, 0.5])
def test_a_row_subset_copy_is_caught(fraction):
    """The case the old signal scored at zero."""

    frame = _frame()
    subset = frame.sample(frac=fraction, random_state=2)
    assert _caught(_index(frame), subset), f"{fraction:.0%} row subset evaded detection"


def test_a_column_subset_copy_is_caught():
    frame = _frame()
    assert _caught(_index(frame), frame[["customer", "amount"]])


def test_the_hard_case_row_subset_plus_renamed_columns_is_caught():
    """Both old signals failed together here, silently."""

    frame = _frame()
    evaded = frame.sample(frac=0.5, random_state=3).rename(
        columns={c: f"x{i}" for i, c in enumerate(frame.columns)}
    )
    assert _caught(_index(frame), evaded)


# ----------------------------------------------------------- must NOT catch

def test_an_unrelated_table_sharing_a_generic_id_column_is_not_blocked():
    frame = _frame()
    unrelated = pd.DataFrame({
        "row_id": np.arange(2000),
        "measurement": np.random.RandomState(9).randn(2000).round(6),
        "label": [f"class-{i % 300}" for i in range(2000)],
    })
    assert not _caught(_index(frame), unrelated)


def test_an_unrelated_survey_table_is_not_blocked():
    rng = np.random.RandomState(11)
    unrelated = pd.DataFrame({
        "q1": rng.choice(["agree", "disagree", "neutral"], size=1500),
        "q2": rng.choice(list("abcdefghij"), size=1500),
        "age": rng.randint(18, 90, size=1500),
        "comment": [f"free text {i}" for i in range(1500)],
    })
    assert not _caught(_index(_frame()), unrelated)


def test_one_coincidental_column_is_not_enough():
    """A single shared column must not condemn an otherwise unrelated table."""

    frame = _frame()
    borrowed = pd.DataFrame({
        "city": frame["city"],
        "other": [f"unrelated-{i}" for i in range(len(frame))],
    })
    index = _index(frame)
    hits = index.match_columns(_sketches(borrowed))
    assert hits.get("eval:target", 0) < index.min_columns
    assert not _caught(index, borrowed)


# ------------------------------------------------------------------ pieces

def test_generic_integer_columns_are_refused_as_evidence():
    assert is_generic_integer_column(list(range(500)))
    assert is_generic_integer_column([str(y) for y in range(1950, 2030)])
    assert not is_generic_integer_column([f"cust-{i}" for i in range(500)])
    assert column_sketch(list(range(500))) is None


def test_low_cardinality_columns_are_refused_as_evidence():
    assert column_sketch(["yes", "no"] * 500) is None


def test_jaccard_tracks_the_kept_fraction():
    whole = [f"v{i}" for i in range(4000)]
    half = whole[:2000]
    estimate = sketch_jaccard(column_sketch(whole), column_sketch(half))
    assert 0.3 < estimate < 0.7, f"expected roughly 0.5, got {estimate}"


def test_disjoint_value_sets_score_zero():
    a = column_sketch([f"a{i}" for i in range(1000)])
    b = column_sketch([f"b{i}" for i in range(1000)])
    assert sketch_jaccard(a, b) == 0.0
