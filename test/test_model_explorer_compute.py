"""The compute block of the explorer export: tokens, GPU hours and prompt tokens per model."""

import json

import pandas as pd
import pytest

from tools import export_model_explorer as explorer
from tools.export_model_explorer import compute_rows

RUN = "tables-256k-kmix128-nested-wsds-llama32-1b-instruct"
RUNG = "llama32-1b-instruct-kmix128-nested-wsds-16000-tables-4c06b12f"
END = "llama32-1b-instruct-kmix128-nested-wsds-256000-tables-4c06b12f"
BASE = "llama3.2-1b-instruct-chat-untrained"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    runs = tmp_path / "results" / "aggregations" / "scale-end-v1" / "runs"
    write(runs / RUN / "stage_meta.json", {"resources": {"gpu_hours": 20.0}})
    audits = tmp_path / "audits"
    write(audits / f"train-{RUN}.json", {"sum": 1000, "cumulative": {"16000": 100, "256000": 1000}})
    write(audits / "prompts-llama.json", [
        {"corpus": f"/x/{suite}-real-target-budget64k/k4/rendered", "sum": total}
        for suite, total in (("beyondarena-core", 10), ("strable-core", 20), ("multabench-core", 30),
                             ("multabench-full", 40))
    ])
    parameters = tmp_path / "model-parameters.json"
    write(parameters, {"meta-llama/Llama-3.2-1B-Instruct": {"text": 1_000_000_000}})
    monkeypatch.setattr(explorer, "COMPUTE_RUNS", {RUNG: (RUN, 16000), END: (RUN, 256000)})
    monkeypatch.setattr(explorer, "COMPUTE_RUNS_ROOT", runs)
    return audits, parameters


def frame_of(*rows):
    return pd.DataFrame(list(rows), columns=["model", "benchmark"])


def test_rung_tokens_and_hours_are_prefix_sums(tree):
    audits, parameters = tree
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    rung = rows[RUNG]
    assert rung["trainedTokens"] == 100 and rung["gpuHours"] == 2.0
    assert rung["promptTokens"]["4"] == 60 and rung["multabenchRender"] == "core"
    assert rung["base"] == BASE
    assert rung["parameters"] == 1_000_000_000 and rung["family"] == "llama" and rung["run"] == RUN
    end = rows[END]
    assert end["trainedTokens"] == 1000 and end["gpuHours"] == 20.0


def test_multabench_full_render_is_used_when_the_model_scored_on_it(tree):
    audits, parameters = tree
    frame = frame_of((RUNG, "multabench-full-real-target-budget64k"), (END, "beyondarena-budget64k"))
    rows = {r["id"]: r for r in compute_rows(frame, {}, audits, parameters)}
    assert rows[RUNG]["promptTokens"]["4"] == 70 and rows[RUNG]["multabenchRender"] == "full"
    assert rows[END]["promptTokens"]["4"] == 60 and rows[END]["multabenchRender"] == "core"


def test_base_row_has_zero_training_cost(tree):
    audits, parameters = tree
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    base = rows[BASE]
    assert base["trainedTokens"] == 0 and base["base"] is None
    assert base["gpuHours"] is None and base["run"] is None
    assert base["parameters"] == 1_000_000_000 and base["promptTokens"]["4"] == 60


def test_missing_audit_skips_the_model(tree, capsys):
    audits, parameters = tree
    (audits / f"train-{RUN}.json").unlink()
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert RUNG not in rows and END not in rows
    assert f"compute: no audit for {RUNG}" in capsys.readouterr().out


@pytest.mark.parametrize("meta", [
    {"resources": {"gpu_hours": 5.2}, "resumed_from": "/runs/tables-256k-kmix128-nested-wsds-other/checkpoint-16000"},
    {"resources": {"gpu_hours": 5.2}, "config": {"branch_checkpoint": "/runs/other/checkpoint-16000"}},
])
def test_branch_run_has_no_gpu_hours(tree, meta):
    audits, parameters = tree
    write(explorer.COMPUTE_RUNS_ROOT / RUN / "stage_meta.json", meta)
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert rows[RUNG]["gpuHours"] is None and rows[END]["gpuHours"] is None
    assert rows[RUNG]["trainedTokens"] == 100


def test_resume_inside_the_run_keeps_gpu_hours(tree):
    audits, parameters = tree
    write(explorer.COMPUTE_RUNS_ROOT / RUN / "stage_meta.json",
          {"resources": {"gpu_hours": 20.0}, "resumed_from": f"/runs/{RUN}/checkpoint-800"})
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert rows[RUNG]["gpuHours"] == 2.0


def test_missing_rung_in_the_audit_skips_the_model(tree, capsys):
    audits, parameters = tree
    write(audits / f"train-{RUN}.json", {"sum": 1000, "cumulative": {"256000": 1000}})
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert RUNG not in rows and rows[END]["trainedTokens"] == 1000
    assert f"compute: no audit for {RUNG}" in capsys.readouterr().out


def test_zero_sum_audit_skips_the_model(tree, capsys):
    audits, parameters = tree
    write(audits / f"train-{RUN}.json", {"sum": 0, "cumulative": {"16000": 0, "256000": 0}})
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert RUNG not in rows and END not in rows
    assert f"compute: no audit for {END}" in capsys.readouterr().out


def test_five_digit_render_fills_a_missing_plain_render(tree):
    audits, parameters = tree
    entries = json.loads((audits / "prompts-llama.json").read_text())
    entries += [{"corpus": f"/x/{suite}-real-target-budget64k/k128{tail}/rendered", "sum": total}
                for suite, tail, total in (("beyondarena-core", "", 1), ("strable-core", "", 2),
                                           ("multabench-core", "-5digit-qwen35", 3),
                                           ("beyondarena-core", "-5digit-qwen35", 100))]
    write(audits / "prompts-llama.json", entries)
    rows = {r["id"]: r for r in compute_rows(frame_of(), {}, audits, parameters)}
    assert rows[RUNG]["promptTokens"]["128"] == 6 and rows[RUNG]["promptTokens"]["4"] == 60
