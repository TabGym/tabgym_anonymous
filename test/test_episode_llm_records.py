"""Untrained-LLM episode results must be comparable to the tabular baselines.

Both are scored on identical episodes, so they can share the explorer's loader --
but only if the LLM rows use the same namespace the loader assumes.

The trap: predict_rendered_examples keys class probabilities by answer *symbol*
(A/B/C), and the episode builder permutes symbols per episode. A per-table ROC
AUC pools every episode of a table, so symbol-keyed probabilities would average
"A" across episodes where A means different classes -- producing a number that
looks fine and means nothing.
"""

import json
from types import SimpleNamespace

import pytest

from tabgym.benchmark.episode_llm import (
    load_partial_records,
    select_examples,
    to_episode_baseline_record,
)


def _classification_row(**overrides):
    row = {
        "episode_id": "e1", "table_id": "t1", "task_type": "classification",
        "support_size": 32,
        "class_choices": ["benign", "malignant"],
        "gold_label": "malignant", "predicted_label": "malignant",
        # Symbols are permuted for this episode: B is 'benign', A is 'malignant'.
        "gold": "A", "prediction": "A",
        "probabilities": {"A": 0.7, "B": 0.3},
        "probabilities_by_label": {"malignant": 0.7, "benign": 0.3},
        "option_mass": 0.83,
    }
    row.update(overrides)
    return row


def test_probabilities_use_labels_not_permuted_symbols():
    record = to_episode_baseline_record(_classification_row(), "qwen-base")
    assert record["probabilities"] == {"malignant": 0.7, "benign": 0.3}
    assert set(record["probabilities"]) == {"benign", "malignant"}


def test_gold_shares_the_namespace_of_the_probability_keys():
    # _table_roc_auc looks the gold value up among the probability keys; a gold
    # symbol against label-keyed probabilities silently yields a 0.0 score.
    record = to_episode_baseline_record(_classification_row(), "qwen-base")
    assert record["gold"] in record["probabilities"]


def test_correct_is_computed_in_the_label_namespace():
    record = to_episode_baseline_record(
        _classification_row(predicted_label="benign", prediction="B"), "qwen-base"
    )
    assert record["correct"] is False
    record = to_episode_baseline_record(_classification_row(), "qwen-base")
    assert record["correct"] is True


def test_regression_uses_the_fallback_adjusted_prediction():
    row = {
        "episode_id": "e2", "table_id": "t2", "task_type": "regression",
        "support_size": 32, "gold": 10.0,
        "prediction": None,             # model emitted something unparseable
        "effective_prediction": 7.5,    # frozen support-median fallback
        "parsed": False, "regression_scale": 2.0,
    }
    record = to_episode_baseline_record(row, "qwen-base")
    # An unparseable answer must score as a bad prediction, not vanish.
    assert record["prediction"] == 7.5
    assert record["parsed"] is False
    assert record["regression_scale"] == 2.0


def test_model_label_is_carried_onto_every_record():
    record = to_episode_baseline_record(_classification_row(), "qwen-instruct")
    assert record["model"] == "qwen-instruct"


def test_records_are_shaped_like_the_tabular_baseline_records():
    # The explorer's loader reads these keys off both sources indifferently.
    record = to_episode_baseline_record(_classification_row(), "qwen-base")
    assert {"episode_id", "table_id", "task_type", "model", "support_size",
            "prediction", "gold", "correct", "probabilities"} <= set(record)


def test_option_mass_is_carried_onto_the_record():
    # Without this the field is silently absent and every aggregate reads nan,
    # which is exactly what happened on the first corrected sweep.
    record = to_episode_baseline_record(_classification_row(), "qwen-base")
    assert record["option_mass"] == 0.83


def test_option_mass_absent_from_the_source_row_becomes_none_not_missing():
    row = _classification_row()
    del row["option_mass"]
    assert to_episode_baseline_record(row, "qwen-base")["option_mass"] is None


def test_partial_llm_rows_must_match_frozen_prefix_and_model(tmp_path):
    examples = [
        SimpleNamespace(source_episode=SimpleNamespace(episode_id="e1")),
        SimpleNamespace(source_episode=SimpleNamespace(episode_id="e2")),
    ]
    path = tmp_path / "partial.jsonl"
    path.write_text(json.dumps({"episode_id": "e1", "model": "qwen-base"}) + "\n")
    assert len(load_partial_records(path, examples, "qwen-base")) == 1

    path.write_text(json.dumps({"episode_id": "e2", "model": "qwen-base"}) + "\n")
    with pytest.raises(ValueError, match="not a frozen-corpus prefix"):
        load_partial_records(path, examples, "qwen-base")


def test_smoke_filter_selects_task_before_taking_prefix():
    examples = [
        SimpleNamespace(source_episode=SimpleNamespace(task_type="regression")),
        SimpleNamespace(source_episode=SimpleNamespace(task_type="classification")),
        SimpleNamespace(source_episode=SimpleNamespace(task_type="classification")),
    ]
    selected = select_examples(examples, task_type="classification", limit=1)
    assert len(selected) == 1
    assert selected[0].source_episode.task_type == "classification"


def test_completed_output_recognizes_only_a_full_final_artifact(tmp_path):
    import json

    from tabgym.benchmark.episode_llm import completed_output

    out = tmp_path / "cell.json"
    assert not completed_output(out, expected=3)
    out.write_text("not json")
    assert not completed_output(out, expected=3)
    out.write_text(json.dumps({"format_version": "episode-baselines-v1", "episode_count": 2}))
    assert not completed_output(out, expected=3)
    out.write_text(json.dumps({"format_version": "episode-baselines-v1", "episode_count": 3}))
    assert completed_output(out, expected=3)


# ------------------------------------------------------------------ diffusion LMs

DLM_MODEL = "inclusionAI/LLaDA2.0-mini"


def _dlm_examples(task_types=("classification", "classification")):
    from tabgym.data.source_episodes import SourceEpisode
    from tabgym.core.targets import TaskType
    from tabgym.post_training.records import RenderedTrainingExample

    examples = []
    for index, task_type in enumerate(task_types):
        if task_type == "classification":
            episode = SourceEpisode.build(
                split_manifest_id="split", table_id=f"table-{index}",
                source_family_id=f"table-{index}", task_type=TaskType.CLASSIFICATION,
                support_row_ids=["s"], query_row_id=f"q{index}", feature_ids=["x"],
                episode_seed=index, query_target="yes", target_protocol_id="class-v1",
                class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")],
            )
            completion = "Answer: B"
        else:
            episode = SourceEpisode.build(
                split_manifest_id="split", table_id=f"table-{index}",
                source_family_id=f"table-{index}", task_type=TaskType.REGRESSION,
                support_row_ids=["s"], query_row_id=f"q{index}", feature_ids=["x"],
                episode_seed=index, query_target=1.5, target_protocol_id="reg-v1",
                regression_scale=1.0, regression_fallback=1.0,
            )
            completion = "Answer: 1.5"
        examples.append(RenderedTrainingExample(episode, "rendering-1", f"p{index}\nAnswer:", completion))
    return examples


def _main_with(monkeypatch, tmp_path, examples, *extra):
    import sys

    import tabgym.post_training.materialize as materialize
    from tabgym.benchmark import diffusion_scoring, episode_llm

    manifest = SimpleNamespace(manifest_id="rendered-1", source_episode_manifest_id="episodes-1")
    monkeypatch.setattr(materialize, "load_rendered_manifest", lambda path: manifest)
    monkeypatch.setattr(materialize, "iter_rendered_examples", lambda path, manifest: iter(examples))

    def refuse_load(*args, **kwargs):
        raise AssertionError("the model must not load")

    monkeypatch.setattr(diffusion_scoring, "load_diffusion_model", refuse_load)
    monkeypatch.setattr(sys, "argv", [
        "episode_llm", "--rendered", str(tmp_path / "rendered"), "--model", DLM_MODEL,
        "--revision", "rev-1", "--out", str(tmp_path / "out.json"),
        "--wandb-mode", "disabled", *extra,
    ])
    return episode_llm.main()


def test_diffusion_run_is_refused_because_scoring_is_vllm_only(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="vLLM only"):
        _main_with(monkeypatch, tmp_path, _dlm_examples(), "--label", "llada2-mini")


def _score_dlm(monkeypatch, tmp_path, *, attention=None, label="llada2-mini"):
    import numpy as np
    import torch
    import transformers

    from tabgym.benchmark import budget_reuse, diffusion_scoring
    from tabgym.benchmark.episode_llm import score
    from tabgym.core.inference import CandidateScoringResult
    from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT

    calls = {}

    def refuse_reuse(*args, **kwargs):
        raise AssertionError("a diffusion cell takes no budget reuse")

    def fake_tokenizer(name, **kwargs):
        calls["tokenizer"] = kwargs
        return SimpleNamespace(chat_template=None)

    def fake_scorer(model, tokenizer, prompts, choice_values, device, family, formatter, attention=None):
        calls.setdefault("attention", []).append(attention)
        return [
            CandidateScoringResult(np.array([0.25, 0.75]), 3, 2, 1, 0.0, 0.9)
            for _ in prompts
        ]

    monkeypatch.setattr(budget_reuse, "reusable_episode_records", refuse_reuse)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)
    monkeypatch.setattr(diffusion_scoring, "load_diffusion_model",
                        lambda name, revision, dtype: torch.nn.Linear(1, 1))
    monkeypatch.setattr(diffusion_scoring, "score_masked_answer_batch", fake_scorer)
    args = SimpleNamespace(
        rendered=str(tmp_path / "rendered"), model=DLM_MODEL, revision="rev-1", label=label,
        prompt_format="plain", system_prompt=DEFAULT_SYSTEM_PROMPT, image_root=None,
        adapter=None, batch_size=2, dtype="bfloat16", attn_implementation="sdpa",
        attention=attention, wandb_mode="disabled", task_type=None, merge_adapter=False,
    )
    manifest = SimpleNamespace(manifest_id="rendered-1", source_episode_manifest_id="episodes-1")
    out = tmp_path / "out.json"
    claim = SimpleNamespace(refresh=lambda: None)
    assert score(args, manifest, _dlm_examples(), out, claim) == 0
    return json.loads(out.read_text()), calls


def test_diffusion_payload_carries_scorer_and_attention(monkeypatch, tmp_path):
    payload, calls = _score_dlm(monkeypatch, tmp_path)
    assert payload["scorer"] == "episode_llm-diffusion-v1"
    assert payload["attention"] == "block-causal"
    assert "budget_reuse" not in payload
    assert payload["episode_count"] == 2
    assert calls["tokenizer"]["trust_remote_code"] is True
    assert calls["attention"] == [None]
    record = payload["predictions"][0]
    assert record["probabilities"] == {"no": 0.25, "yes": 0.75}
    assert record["prediction"] == "yes"


def test_diffusion_attention_override_reaches_the_scorer(monkeypatch, tmp_path):
    payload, calls = _score_dlm(
        monkeypatch, tmp_path, attention="bidirectional", label="llada2-mini-bidirectional",
    )
    assert payload["attention"] == "bidirectional"
    assert calls["attention"] == ["bidirectional"]


def test_a_taken_claim_pulls_the_cluster_partial(monkeypatch, tmp_path):
    from pathlib import Path

    from tabgym.benchmark import episode_llm

    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    calls = []

    def run(command, **kwargs):
        calls.append([str(part) for part in command])
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(episode_llm.subprocess, "run", run)
    out = tmp_path / "episode-llm" / "x.json"
    assert episode_llm.CellClaim(out).take()
    actions = [call[3] if call[1:3] == ["-m", "tabgym.core.cell_guard"] else Path(call[0]).name for call in calls]
    assert actions == ["check", "claim", "pull_cluster_partial.sh"]
    assert calls[-1][1] == str(out)

    calls.clear()
    assert episode_llm.CellClaim(tmp_path.parent / "outside.json").take()
    assert calls == []


def test_a_claim_without_the_check_still_claims(monkeypatch, tmp_path):
    """--force and --rescore-errors score a finished output again: no check, but a claim."""

    from tabgym.benchmark import cell_claim

    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    actions = []
    monkeypatch.setattr(cell_claim.CellClaim, "guard", lambda self, action: actions.append(action) or 3)
    monkeypatch.setattr(cell_claim.CellClaim, "start_heartbeat", lambda self: None)
    monkeypatch.setattr(cell_claim.CellClaim, "pull_partial", lambda self: None)
    out = tmp_path / "episode-baselines-text-interfaces" / "shards" / "x.shard0of1.json"
    assert not cell_claim.CellClaim(out).take()
    assert actions == ["check"]
    actions.clear()
    assert cell_claim.CellClaim(out).take(check=False)
    assert actions == ["claim"]


def test_the_guard_never_reads_the_callers_stdin(monkeypatch, tmp_path):
    """A lane feeds its task lines to a `while read` loop; the guard's ssh once read
    them all, and the lane ended after its first cell (2026-12-21)."""

    import subprocess

    from tabgym.benchmark import cell_claim

    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    seen = []
    monkeypatch.setattr(cell_claim.subprocess, "run",
                        lambda command, **kwargs: seen.append(kwargs) or type("D", (), {"returncode": 0})())
    cell_claim.CellClaim(tmp_path / "episode-llm" / "x.json").guard("check")
    assert seen[0].get("stdin") is subprocess.DEVNULL
