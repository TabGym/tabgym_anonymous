"""Every consumer of an episode's answer strings reads them from the rendered
example, so a name-encoded corpus is scored, parsed and audited over class
names rather than over the letters the episode also carries."""

import numpy as np

import tabgym.benchmark.task_metrics as evaluation
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.inference import CandidateScoringResult
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample


def _source():
    return SourceEpisode.build(
        split_manifest_id="split", table_id="cls", source_family_id="cls",
        task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target="yes",
        target_protocol_id="class-v1", class_choices=["no", "yes"],
        label_to_symbol=[("no", "B"), ("yes", "A")],
        support_targets=["no"],
    )


def _name_example():
    return RenderedTrainingExample(
        _source(), "render-v1", "prompt\nAnswer:", " yes",
        label_to_answer=(("no", "no"), ("yes", "yes")),
    )


def test_gold_answer_follows_the_rendered_answers_not_the_symbols():
    assert _name_example().gold_answer == "yes"
    legacy = RenderedTrainingExample(_source(), "render-v1", "prompt\nAnswer:", " A")
    assert legacy.gold_answer == "A"


def test_legacy_records_without_answers_round_trip():
    legacy = RenderedTrainingExample(_source(), "render-v1", "prompt\nAnswer:", " A")
    payload = legacy.to_dict()
    assert "label_to_answer" not in payload
    assert RenderedTrainingExample.from_dict(payload) == legacy


def test_name_encoded_records_round_trip():
    example = _name_example()
    restored = RenderedTrainingExample.from_dict(example.to_dict())
    assert restored == example
    assert restored.label_to_answer == (("no", "no"), ("yes", "yes"))


def test_scorer_scores_class_names_for_a_name_encoded_example(monkeypatch):
    seen = {}

    def fake_score(model, tokenizer, prompt, choices, device):
        seen["choices"] = list(choices)
        return CandidateScoringResult(np.array([0.2, 0.8]), 12, 2, 1, 0.25)

    monkeypatch.setattr(evaluation, "score_values_with_metadata", fake_score)
    row = evaluation._classification_prediction(
        _name_example(),
        fake_score(None, None, "prompt", evaluation._answer_symbols(_name_example()), None),
    )
    assert seen["choices"] == ["no", "yes"]
    assert row["gold"] == "yes" and row["prediction"] == "yes"
    assert row["probabilities"] == {"no": 0.2, "yes": 0.8}
