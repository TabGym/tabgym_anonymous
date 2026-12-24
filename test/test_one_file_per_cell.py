"""A cell present in several result roots is read once, from its current-contract copy."""

import json
import os
import time

from tools.audit_final_matrix import one_file_per_cell
from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS, PRE_EMBEDDING_EXECUTION_VERSIONS


def _write(path, model, version, age):
    field = EXECUTION_CONTRACTS[model][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, field: version, "predictions": []}))
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def test_current_contract_wins_then_newest(tmp_path):
    field, current = EXECUTION_CONTRACTS["tabpfnv3p5"]
    old = PRE_EMBEDDING_EXECUTION_VERSIONS["tabpfnv3p5"]
    a = tmp_path / "results" / "episode-baselines" / "multabench-k4-tabpfnv3p5.json"
    b = tmp_path / "artifacts" / "episode-baselines" / "multabench-k4-tabpfnv3p5.json"
    _write(a, "tabpfnv3p5", old, age=0)          # newer, stale contract
    _write(b, "tabpfnv3p5", current, age=3600)   # older file, current contract
    assert one_file_per_cell([a, b]) == [b]
    _write(a, "tabpfnv3p5", current, age=0)
    assert one_file_per_cell([a, b]) == [a]      # both current: the newest
    c = tmp_path / "results" / "episode-llm" / "multabench-k4-tabpfnv3p5.json"
    _write(c, "tabpfnv3p5", old, age=0)
    assert one_file_per_cell([a, b, c]) == [a, c]  # another directory is another cell


def test_contract_after_a_long_prediction_list_is_read(tmp_path):
    # A real payload has sorted keys: the execution-version field follows a
    # predictions list far longer than any fixed head of the file.
    field, current = EXECUTION_CONTRACTS["xgb"]
    rows = [{"episode_id": f"episode-{i}", "model": "xgb", "probabilities": {"a": 0.5, "b": 0.5}}
            for i in range(2000)]
    a = tmp_path / "results" / "episode-baselines" / "beyondarena-k4-xgb.json"
    b = tmp_path / "artifacts" / "episode-baselines" / "beyondarena-k4-xgb.json"
    for path, version, age in ((a, None, 0), (b, current, 3600)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": "xgb", "predictions": rows, field: version}, sort_keys=True))
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
    assert one_file_per_cell([a, b]) == [b]
