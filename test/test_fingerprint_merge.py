"""Evaluation suites are fingerprinted by separate passes and must combine.

The registry tables and LLMTabBench come from one pass, BeyondArena's 142
datasets from another. If the selector could only read one artifact, adding a
suite would mean regenerating the others -- which costs a re-download of every
registered evaluation table -- and the likely shortcut would be to run with
whichever single file was newest, silently dropping a suite's protection.
"""

import json

# Aliased: pytest would otherwise collect the imported function as a test.
from tabgym.data.t4.select_corpus import test_set_signatures as load_signatures


def _artifact(path, table_id, schema, hashes, is_test_set=True):
    path.write_text(json.dumps({
        "format_version": "eval-fingerprints-v1",
        "tables": [{
            "table_id": table_id, "is_test_set": is_test_set, "schema": schema,
            "columns": [{"hash": h, "n_distinct": 100} for h in hashes],
        }],
    }))
    return str(path)


def test_several_artifacts_merge(tmp_path):
    a = _artifact(tmp_path / "a.json", "registry:x", "schema-a", ["h1", "h2"])
    b = _artifact(tmp_path / "b.json", "beyondarena:y", "schema-b", ["h3"])
    schema, columns = load_signatures(f"{a},{b}")
    assert schema == {"schema-a": "registry:x", "schema-b": "beyondarena:y"}
    assert set(columns) == {"h1", "h2", "h3"}


def test_a_single_artifact_still_works(tmp_path):
    a = _artifact(tmp_path / "a.json", "registry:x", "schema-a", ["h1"])
    schema, columns = load_signatures(a)
    assert schema == {"schema-a": "registry:x"} and set(columns) == {"h1"}


def test_non_test_set_tables_are_not_banned(tmp_path):
    a = _artifact(tmp_path / "a.json", "registry:x", "schema-a", ["h1"], is_test_set=False)
    assert load_signatures(a) == ({}, {})


def test_empty_path_bans_nothing(tmp_path):
    assert load_signatures("") == ({}, {})
    assert load_signatures(" , ") == ({}, {})


def test_bare_hash_signatures_still_load(tmp_path):
    """The older artifact format predates the cardinality field."""

    path = tmp_path / "old.json"
    path.write_text(json.dumps({"tables": [
        {"table_id": "t", "is_test_set": True, "schema": "s", "columns": ["h1", "h2"]},
    ]}))
    _, columns = load_signatures(str(path))
    assert set(columns) == {"h1", "h2"}
