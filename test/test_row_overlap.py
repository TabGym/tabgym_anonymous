"""Tests of the row-level filter of evaluation-table copies (tabgym/data/t4/row_overlap.py)."""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.t4.row_overlap import RowOverlapIndex, column_hashes


def _insurance(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(18, 90, n), "sex": rng.choice(["male", "female"], n),
        "bmi": np.round(rng.normal(30, 5, n), 3), "children": rng.integers(0, 5, n),
        "region": rng.choice(["southeast", "northwest", "northeast", "southwest"], n),
        "charges": np.round(rng.lognormal(9, 1, n), 4)})


def _survey(n=300, seed=1, prefix=""):
    rng = np.random.default_rng(seed)
    columns = {f"{prefix}{c}": rng.choice(["Yes", "No"], n) for c in "abcdefghijklmn"}
    return pd.DataFrame(columns | {f"{prefix}age": rng.integers(20, 70, n),
                                   f"{prefix}class": rng.choice(["Positive", "Negative"], n)})


@pytest.fixture(scope="module")
def index():
    return RowOverlapIndex.build({"e:insurance": _insurance(), "e:survey": _survey()})


def test_canonical_values_match_across_formats():
    hashes, _ = column_hashes(pd.Series(["9.58", 9.579999923706055, " Hello  World ", "hello world",
                                         "NA", None, 3, 3.0, "3"], dtype=object))
    assert hashes[0] == hashes[1]
    assert hashes[2] == hashes[3]
    assert hashes[4] == hashes[5] == 0
    assert hashes[6] == hashes[7] == hashes[8]


@pytest.mark.parametrize("change", [
    lambda c: c.set_axis(list("abcdef"), axis=1),                                # renamed columns
    lambda c: c.astype({"bmi": "float32", "charges": "float32"}),                # other precision
    lambda c: c.astype(str),                                                     # text export
    lambda c: c.drop(columns="charges"),                                         # target left out
])
def test_copy_is_blocked(index, change):
    copy = change(_insurance().sample(80, random_state=1))
    findings = index.check(copy)
    assert findings and findings[0].table_id == "e:insurance" and findings[0].blocks


def test_low_cardinality_copy_is_blocked(index):
    same_names = _survey().sample(60, random_state=2)
    renamed = _survey().sample(60, random_state=3).set_axis([f"q{i}" for i in range(16)], axis=1)
    for copy in (same_names, renamed):
        findings = index.check(copy)
        assert findings and findings[0].table_id == "e:survey" and findings[0].blocks


def test_small_copy_inside_a_large_table_is_blocked(index):
    rng = np.random.default_rng(4)
    copy = _insurance().sample(80, random_state=1).set_axis(list("abcdef"), axis=1)
    filler = pd.DataFrame({k: rng.normal(size=3000) * 1e4 for k in "abcdef"})
    findings = index.check(pd.concat([copy, filler]))
    assert findings and findings[0].blocks


def test_unrelated_tables_are_not_blocked(index):
    same_schema = _insurance(n=200, seed=9)
    survey = _survey(n=5000, seed=10, prefix="x")
    noise = pd.DataFrame({"u": np.random.default_rng(5).normal(size=500)})
    for frame in (same_schema, survey, noise):
        assert not any(f.blocks for f in index.check(frame))


def test_one_repeated_tuple_is_not_a_copy():
    rng = np.random.default_rng(6)
    evaluation = pd.DataFrame({"a3": rng.normal(5, 3, 700).round(2), "a8": rng.normal(2, 1, 700).round(2),
                               "a11": rng.integers(0, 60, 700), "a14": rng.integers(0, 2000, 700)})
    evaluation.iloc[:40] = 0
    index = RowOverlapIndex.build({"e:approval": evaluation})
    zeros = pd.DataFrame({"a3": [0.0] * 900, "a8": 0.0, "a11": 0, "a14": 0, "image": [f"{i}.png" for i in range(900)]})
    assert not any(f.blocks for f in index.check(zeros))


def test_three_short_shared_words_are_not_a_copy():
    rng = np.random.default_rng(7)
    words = ["Valpolicella", "Corvina", "Rondinella", "Sangiovese", "Nebbiolo", "Barbera"]
    evaluation = pd.DataFrame({"region": rng.choice(words[:3], 400), "grape1": rng.choice(words[1:4], 400),
                               "grape2": rng.choice(words[2:], 400), "price": rng.normal(30, 9, 400).round(4)})
    index = RowOverlapIndex.build({"e:wine": evaluation})
    other = evaluation[["region", "grape1", "grape2"]].sample(100, random_state=1).assign(rating=rng.normal(3, 1, 100))
    assert not any(f.rare_rows for f in index.check(other))


def test_calibrated_check_flags_copies_and_not_their_shuffled_rows(index):
    from tabgym.data.t4.row_overlap import calibrated_check, shuffled

    copy = _insurance().sample(120, random_state=1).set_axis(list("abcdef"), axis=1)
    flagged = calibrated_check(index, copy)
    assert flagged and flagged[0]["evaluation"] == "e:insurance" and flagged[0]["kind"] == "copy"
    assert not calibrated_check(index, shuffled(copy, 3))


def test_calibrated_check_flags_a_low_cardinality_copy_with_the_same_names(index):
    from tabgym.data.t4.row_overlap import calibrated_check

    flagged = calibrated_check(index, _survey().sample(100, random_state=2))
    assert flagged and flagged[0]["evaluation"] == "e:survey"
