"""T4 decontamination must catch scraped copies of test-set tables.

T4 is web-scraped, so a copy of a benchmark table arrives under an arbitrary
filename with no registry identifier. Name-based exclusion cannot see it. These
tests plant known copies and assert they are caught, and assert that registry
tables which are NOT in the test set are deliberately left alone.

See docs/tabgym_main_thread.md: T4 feeds SFT, the registry feeds GRPO, and only
TabArena and LLMTabBench are filtered out of T4.
"""

import json

import pandas as pd

from tabgym.data.t4.eval_fingerprints import column_signatures, schema_signature
from tabgym.data.t4.select_corpus import (
    test_set_signatures as load_test_set_signatures,
)


def _hashes(frame):
    """Column signatures are dicts carrying cardinality; compare on the hash."""

    return [sig["hash"] if isinstance(sig, dict) else sig
            for sig in column_signatures(frame)]


def _fingerprint_payload(tmp_path):
    # Columns must clear MIN_DISTINCT_VALUES to act as content fingerprints:
    # low-cardinality columns hash identically across unrelated tables.
    secret = pd.DataFrame({
        "age": list(range(100)),
        "income": [f"band_{i}" for i in range(100)],
        "label": [i % 2 for i in range(100)],
    })
    allowed = pd.DataFrame({
        "height": [i * 3 for i in range(100)],
        "weight": [f"w_{i}" for i in range(100)],
        "target": [i % 3 for i in range(100)],
    })
    payload = {
        "format_version": "eval-fingerprints-v1",
        "tables": [
            {
                "table_id": "BIN_TEST_SET_TABLE", "source": "registry",
                "is_test_set": True, "row_count": 100,
                "schema": schema_signature(secret.columns),
                "columns": column_signatures(secret),
            },
            {
                "table_id": "REG_GRPO_ONLY_TABLE", "source": "registry",
                "is_test_set": False, "row_count": 100,
                "schema": schema_signature(allowed.columns),
                "columns": column_signatures(allowed),
            },
        ],
    }
    path = tmp_path / "fp.json"
    path.write_text(json.dumps(payload))
    return path, secret, allowed


def test_only_test_set_tables_become_filters(tmp_path):
    path, _, _ = _fingerprint_payload(tmp_path)
    schema, columns = load_test_set_signatures(str(path))
    assert set(schema.values()) == {"BIN_TEST_SET_TABLE"}
    assert set(columns.values()) == {"BIN_TEST_SET_TABLE"}
    # The GRPO-only registry table must NOT filter T4: overlap there is allowed.
    assert "REG_GRPO_ONLY_TABLE" not in set(schema.values()) | set(columns.values())


def test_exact_copy_of_a_test_table_is_caught(tmp_path):
    path, secret, _ = _fingerprint_payload(tmp_path)
    schema, _ = load_test_set_signatures(str(path))
    assert schema_signature(secret.columns) in schema


def test_renamed_columns_still_caught_by_content(tmp_path):
    path, secret, _ = _fingerprint_payload(tmp_path)
    schema, columns = load_test_set_signatures(str(path))
    # A scraper renames the headers but keeps the data.
    renamed = secret.rename(columns={"age": "a", "income": "b", "label": "c"})
    assert schema_signature(renamed.columns) not in schema, "schema should differ"
    assert any(sig in columns for sig in _hashes(renamed)), (
        "content signatures must still catch the copy"
    )


def test_row_subset_still_caught(tmp_path):
    path, secret, _ = _fingerprint_payload(tmp_path)
    schema, columns = load_test_set_signatures(str(path))
    # A partial scrape keeps the schema, so the schema signal catches it.
    assert schema_signature(secret.head(40).columns) in schema


def test_unrelated_table_is_not_flagged(tmp_path):
    path, _, _ = _fingerprint_payload(tmp_path)
    schema, columns = load_test_set_signatures(str(path))
    unrelated = pd.DataFrame({
        "temperature": [float(i) * 1.7 for i in range(100)],
        "city": [f"city_{i}" for i in range(100)],
    })
    assert schema_signature(unrelated.columns) not in schema
    assert not any(sig in columns for sig in _hashes(unrelated))


def test_low_cardinality_columns_do_not_become_fingerprints():
    """Yes/No and small category columns must not act as contamination filters.

    They hash identically across unrelated tables. On a first pass one survey's
    low-cardinality columns blocked 81 unrelated T4 tables, discarding good
    training data and making the filter untrustworthy where it mattered.
    """

    flags = pd.DataFrame({
        "consent": ["Yes" if i % 2 else "No" for i in range(200)],
        "gender": [["m", "f", "other"][i % 3] for i in range(200)],
    })
    assert column_signatures(flags) == []

    distinctive = pd.DataFrame({"serial": [f"SN-{i:05d}" for i in range(200)]})
    assert len(column_signatures(distinctive)) == 1
