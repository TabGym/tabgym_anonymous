"""A CoT-ended prompt is evaluated on what the model generates.

Scoring label tokens straight after `Reasoning:` would grade a rationale-trained
model on a continuation it was never trained to produce. So a prompt that ends at
the reasoning marker is decoded greedily, the terminal `Answer:` line is parsed
with the same grammar the GRPO reward uses, and class probabilities are scored
after the model's own rationale so ROC AUC and log loss remain available.
"""


import numpy as np
import torch

import tabgym.benchmark.task_metrics as evaluation
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.inference import CandidateScoringResult
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample


def _cot_example(query_target="yes"):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="cls", source_family_id="cls",
        task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target=query_target,
        target_protocol_id="class-v1", class_choices=["no", "yes"],
        label_to_symbol=[("no", "A"), ("yes", "B")],
        support_targets=["no"],
    )
    return RenderedTrainingExample(
        source, "render-cot-v1", "[Row]\n- \"x\": 1\nAnswer: A\n\n[Row]\n- \"x\": 2\nReasoning:", " B",
    )


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __init__(self, completions):
        self.completions = list(completions)
        self.calls = 0

    def __call__(self, prompts, return_tensors="pt", padding=False, add_special_tokens=True, **kwargs):
        values = [prompts] if isinstance(prompts, str) else list(prompts)
        width = max(len(value) for value in values)
        ids = [[2] * (width - len(v)) + [3] * len(v) for v in values]
        mask = [[0] * (width - len(v)) + [1] * len(v) for v in values]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

    def decode(self, token_ids, skip_special_tokens=True):
        text = self.completions[self.calls % len(self.completions)]
        self.calls += 1
        return text


class _Model:
    def __init__(self, emit_eos=True):
        self.emit_eos = emit_eos

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, **kwargs):
        tail = torch.full((input_ids.shape[0], max_new_tokens), 7, dtype=input_ids.dtype)
        if self.emit_eos:
            tail[:, -1] = 1
        return torch.cat([input_ids, tail], dim=1)


def test_cot_prompt_is_decoded_and_scored_after_its_own_rationale(monkeypatch):
    seen_prefixes = []

    def fake_score(model, tokenizer, prefix, values, device, **kwargs):
        seen_prefixes.append(prefix)
        return CandidateScoringResult(np.array([0.2, 0.8]), 12, 2, 1, 0.9)

    monkeypatch.setattr(evaluation, "score_values_with_metadata", fake_score)
    example = _cot_example()
    metrics, rows = evaluation.evaluate_rendered_examples(
        _Model(), _Tokenizer([" x is 2, like the yes rows.\nAnswer: B"]), [example],
        max_reasoning_new_tokens=8,
    )
    row = rows[0]
    assert row["prediction"] == "B" and row["predicted_label"] == "yes"
    assert row["generated_answer"] == "B"
    assert row["parsed"] is True
    assert row["truncated"] is False
    assert row["raw_completion"].endswith("Answer: B")
    assert row["probabilities"] == {"A": 0.2, "B": 0.8}
    # Probabilities condition on the model's own rationale and end at the
    # answer marker, so the scored tokens are the ones the model would produce.
    assert seen_prefixes == [example.prompt + " x is 2, like the yes rows.\nAnswer:"]
    assert metrics["evaluation/classification_accuracy"] == 1.0
    assert metrics["evaluation/classification_parse_rate"] == 1.0
    assert metrics["evaluation/classification_truncation_rate"] == 0.0


def test_generated_answer_outside_the_option_set_counts_as_unparsed(monkeypatch):
    monkeypatch.setattr(
        evaluation, "score_values_with_metadata",
        lambda *args, **kwargs: CandidateScoringResult(np.array([0.7, 0.3]), 12, 2, 1, 0.9),
    )
    _, rows = evaluation.evaluate_rendered_examples(
        _Model(), _Tokenizer([" x is 2.\nAnswer: Z"]), [_cot_example()],
        max_reasoning_new_tokens=8,
    )
    assert rows[0]["parsed"] is False
    assert rows[0]["generated_answer"] == "Z"
    # Falls back to the scored argmax so the row still carries a prediction.
    assert rows[0]["prediction"] == "A"


def test_truncated_rationale_is_reported_not_mistaken_for_a_wrong_answer(monkeypatch):
    seen_prefixes = []

    def fake_score(model, tokenizer, prefix, values, device, **kwargs):
        seen_prefixes.append(prefix)
        return CandidateScoringResult(np.array([0.4, 0.6]), 12, 2, 1, 0.9)

    monkeypatch.setattr(evaluation, "score_values_with_metadata", fake_score)
    example = _cot_example()
    metrics, rows = evaluation.evaluate_rendered_examples(
        _Model(emit_eos=False), _Tokenizer([" x is 2 and it keeps going"]), [example],
        max_reasoning_new_tokens=8,
    )
    assert rows[0]["parsed"] is False
    assert rows[0]["truncated"] is True
    assert rows[0]["generated_answer"] is None
    assert rows[0]["prediction"] == "B"
    assert seen_prefixes == [example.prompt + " x is 2 and it keeps going\nAnswer:"]
    assert metrics["evaluation/classification_parse_rate"] == 0.0
    assert metrics["evaluation/classification_truncation_rate"] == 1.0


def test_batched_path_matches_sequential_for_cot_prompts(monkeypatch):
    monkeypatch.setattr(
        evaluation, "score_values_with_metadata",
        lambda *args, **kwargs: CandidateScoringResult(np.array([0.2, 0.8]), 12, 2, 1, 0.9),
    )
    examples = [_cot_example(), _cot_example("no")]
    completions = [" reason.\nAnswer: B", " reason.\nAnswer: A"]
    sequential = evaluation.predict_rendered_examples(
        _Model(), _Tokenizer(completions), examples, max_reasoning_new_tokens=8,
    )
    batched = evaluation.predict_rendered_examples_batched(
        _Model(), _Tokenizer(completions), examples, batch_size=2,
        max_reasoning_new_tokens=8,
    )
    keys = ("prediction", "generated_answer", "parsed", "truncated", "probabilities")
    assert [{k: r[k] for k in keys} for r in sequential] == [
        {k: r[k] for k in keys} for r in batched
    ]
    assert [r["prediction"] for r in batched] == ["B", "A"]


def test_direct_prompts_keep_the_scoring_path(monkeypatch):
    monkeypatch.setattr(
        evaluation, "score_values_with_metadata",
        lambda *args, **kwargs: CandidateScoringResult(np.array([0.1, 0.9]), 12, 2, 1, 0.25),
    )
    example = _cot_example()
    direct = RenderedTrainingExample(
        example.source_episode, "render-v1", example.prompt[: -len("\nReasoning:")] + "\nAnswer:", " B",
    )

    class NoGenerate(_Model):
        def generate(self, *args, **kwargs):
            raise AssertionError("direct prompts must not be decoded")

    metrics, rows = evaluation.evaluate_rendered_examples(
        NoGenerate(), _Tokenizer([""]), [direct]
    )
    assert rows[0]["prediction"] == "B"
    assert "parsed" not in rows[0]
    assert "evaluation/classification_parse_rate" not in metrics


def test_batched_direct_prompts_are_length_sorted_but_returned_in_input_order(monkeypatch):
    base = _cot_example()
    stem = base.prompt[: -len("\nReasoning:")]
    # Three direct prompts of very different lengths, deliberately out of order.
    lengths = [400, 5, 120]
    examples = [
        RenderedTrainingExample(
            base.source_episode, "render-v1", stem + ("x" * n) + "\nAnswer:", " B",
        )
        for n in lengths
    ]
    seen_batches = []

    def fake_batch(model, tokenizer, prompts, values, device, **kwargs):
        seen_batches.append([len(p) for p in prompts])
        # Encode the prompt length in the score so the row can be traced back.
        return [
            CandidateScoringResult(np.array([len(p) / 1000.0, 1 - len(p) / 1000.0]), 12, 2, 1, 0.9)
            for p in prompts
        ]

    monkeypatch.setattr(evaluation, "score_single_token_values_batch", fake_batch)
    rows = evaluation.predict_rendered_examples_batched(
        _Model(), _Tokenizer([]), examples, batch_size=2,
    )
    # Batches were formed over the length-sorted order (5, 120), (400).
    assert [sorted(b) == b for b in seen_batches] == [True, True]
    assert seen_batches[0][0] < seen_batches[0][1] < seen_batches[1][0]
    # Rows come back in the caller's order.
    scored = [round(r["probabilities"]["A"] * 1000) - len(stem) - len("\nAnswer:") for r in rows]
    assert scored == lengths
