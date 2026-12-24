from dataclasses import replace
import json

import pytest

from tabgym.benchmark.base_job import aggregate_native_matched
from tabgym.benchmark.predictions import materialize_prediction_rows, iter_prediction_rows
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.post_training.materialize import materialize_rendered_examples
from test.test_answer_only_loss import _episode


def artifacts(tmp_path):
    table, source = _episode()
    examples = []
    for i, gold in enumerate(("no", "yes", "no")):
        episode = replace(source, query_row_id=f"q{i}", query_target=gold, episode_seed=i)
        base = render_training_example(table, source, RenderingConfig())
        examples.append(replace(base, source_episode=episode, direct_completion=" " + dict(source.label_to_symbol)[gold]))
    parent = tmp_path / "parent"
    manifest = materialize_rendered_examples(examples, parent, source_episode_manifest_id="sources", rendering_contract_id=examples[0].rendering_contract_id)
    rows = [{"episode_id": e.source_episode.episode_id, "table_id": "t", "query_row_id": e.source_episode.query_row_id,
             "gold_label": e.source_episode.query_target} for e in examples]
    candidate = tmp_path / "candidate"
    materialize_prediction_rows(rows, candidate, evaluation_id="eval", training_job_id="model", eval_manifest_id=manifest.manifest_id)
    baseline = tmp_path / "baseline"; baseline.mkdir()
    materialize_prediction_rows(rows[:2], baseline / "predictions", evaluation_id="native", training_job_id="tabula", eval_manifest_id="native-parent")
    coverage = {"parent_manifest_id": manifest.manifest_id,
                "included_episode_ids": [e.source_episode.episode_id for e in examples[:2]],
                "excluded_episode_ids": [examples[2].source_episode.episode_id]}
    (baseline / "coverage.json").write_text(json.dumps(coverage))
    return parent, candidate, baseline, rows


def test_matched_aggregation_uses_only_shared_queries(monkeypatch, tmp_path):
    parent, candidate, baseline, rows = artifacts(tmp_path)
    monkeypatch.setattr("tabgym.benchmark.base_job.run_aggregation_job", lambda cfg: cfg)
    out = tmp_path / "matched"
    cfg = aggregate_native_matched(baseline, candidate, parent, out,
        benchmark="beyondarena", support_size=32, model_label="candidate")
    matched = list(iter_prediction_rows(out / "predictions"))
    assert matched == rows[:2]
    assert cfg.model_label == "candidate-tabula-matched"
    audit = json.load(open(out / "pairing.json"))
    assert audit["episode_count"] == 2
    assert audit["excluded_episode_count"] == 1


def test_matched_aggregation_refuses_another_parent(monkeypatch, tmp_path):
    parent, candidate, baseline, rows = artifacts(tmp_path)
    coverage = json.load(open(baseline / "coverage.json")); coverage["parent_manifest_id"] = "another-parent"
    (baseline / "coverage.json").write_text(json.dumps(coverage))
    with pytest.raises(ValueError, match="different parent"):
        aggregate_native_matched(baseline, candidate, parent, tmp_path / "out",
            benchmark="beyondarena", support_size=32, model_label="candidate")
