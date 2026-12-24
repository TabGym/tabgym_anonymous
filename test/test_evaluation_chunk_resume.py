import json
from types import SimpleNamespace

import pytest

from tabgym.benchmark import job
from tabgym.benchmark.job import _evaluate_resumably


def _examples(counts):
    examples = []
    for dataset, count in counts.items():
        for index in range(count):
            episode = SimpleNamespace(
                episode_id=f"{dataset}-{index}", source_family_id=dataset, table_id=dataset,
                task_type="classification",
            )
            # Prompt lengths are out of order, so the scorer order differs from corpus order.
            examples.append(SimpleNamespace(source_episode=episode, prompt="x" * ((index * 7) % 11)))
    return examples


class Scorer:
    def __init__(self, fail_after_calls=None):
        self.scored = []
        self.calls = 0
        self.fail_after_calls = fail_after_calls

    def __call__(self, model, tokenizer, examples, **kwargs):
        if self.fail_after_calls is not None and self.calls >= self.fail_after_calls:
            raise RuntimeError("simulated crash")
        self.calls += 1
        ids = [example.source_episode.episode_id for example in examples]
        self.scored.extend(ids)
        return {}, [{"episode_id": episode_id, "task_type": "classification"} for episode_id in ids]


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(job, "RESUME_CHUNK_EPISODES", 4)
    monkeypatch.setattr(job, "aggregate_prediction_rows", lambda rows: {"n": float(len(rows))})


def _run(tmp_path, examples, scorer, batch_size=2):
    return _evaluate_resumably(
        model=object(), tokenizer=None, examples=examples, evaluator=scorer,
        output_dir=tmp_path, evaluation_id="evaluation-1", max_regression_new_tokens=8,
        inference_batch_size=batch_size,
    )


def test_a_crash_inside_a_dataset_loses_only_the_current_chunk(tmp_path):
    examples = _examples({"a": 3, "b": 10})
    with pytest.raises(RuntimeError):
        _run(tmp_path, examples, Scorer(fail_after_calls=3))
    saved = (tmp_path / "partial" / "dataset.partial.jsonl").read_text().splitlines()
    assert len(saved) == 8  # dataset a in one call, then two chunks of 4 of dataset b

    second = Scorer()
    _, rows = _run(tmp_path, examples, second)
    assert len(second.scored) == 2
    assert not set(second.scored) & {json.loads(line)["episode_id"] for line in saved}
    assert [row["episode_id"] for row in rows] == [e.source_episode.episode_id for e in examples]
    assert not (tmp_path / "partial" / "dataset.partial.jsonl").exists()


def test_chunks_follow_the_scorer_order_in_whole_batches(tmp_path):
    examples = _examples({"a": 10})
    scorer = Scorer()
    _run(tmp_path, examples, scorer, batch_size=3)
    expected = sorted(examples, key=job._scoring_order_key)
    assert scorer.scored == [example.source_episode.episode_id for example in expected]
    assert scorer.calls == 2  # chunk of 6, a multiple of the batch size, then 4


def test_a_torn_last_line_is_dropped_and_a_finished_dataset_is_ignored(tmp_path):
    examples = _examples({"a": 3, "b": 10})
    with pytest.raises(RuntimeError):
        _run(tmp_path, examples, Scorer(fail_after_calls=2))
    path = tmp_path / "partial" / "dataset.partial.jsonl"
    # Rows of dataset a, which the committed file holds, and a torn line.
    with path.open("a") as handle:
        handle.write(json.dumps({"episode_id": "a-0"}) + "\n" + '{"episode_id": "b-')
    second = Scorer()
    _, rows = _run(tmp_path, examples, second)
    assert len(second.scored) == 6
    assert len(rows) == 13


def test_a_dataset_partial_of_another_evaluation_is_refused(tmp_path):
    examples = _examples({"a": 10})
    (tmp_path / "partial").mkdir()
    (tmp_path / "partial" / "dataset.partial.jsonl").write_text(json.dumps({"episode_id": "z-1"}) + "\n")
    with pytest.raises(ValueError, match="does not score"):
        _run(tmp_path, examples, Scorer())
