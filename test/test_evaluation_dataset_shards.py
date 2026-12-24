"""A shard scores a cell's datasets from the end; the main evaluation takes them and stays identical."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig, WandbConfig
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark import dataset_shards, job
from tabgym.benchmark.job import EvaluationJobConfig, run_evaluation_job, run_evaluation_shard
from tabgym.benchmark.predictions import iter_prediction_rows
from tabgym.core.targets import TaskType
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.materialize import materialize_rendered_examples
from tabgym.post_training.records import RenderedTrainingExample


def _episodes():
    return [
        SourceEpisode.build(
            split_manifest_id="split", table_id=f"table-{i // 2}", source_family_id=f"table-{i // 2}",
            task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id=f"q{i}",
            feature_ids=["x"], episode_seed=i, query_target="yes",
            target_protocol_id="class-v1", class_choices=["no", "yes"],
            label_to_symbol=[("no", "A"), ("yes", "B")],
        )
        for i in range(6)
    ]


def _row(example, who):
    episode = example.source_episode
    return {
        "episode_id": episode.episode_id, "table_id": episode.table_id, "task_type": "classification",
        "gold_label": "yes", "predicted_label": "yes", "gold": "B", "prediction": "B",
        "probabilities": {"A": 0.25, "B": 0.75}, "probabilities_by_label": {"no": 0.25, "yes": 0.75},
        "option_mass": 1.0, "class_choices": ["no", "yes"], "source_family_id": episode.source_family_id,
        "scored_by": who,
    }


def _evaluate(who, seen):
    def evaluate(model, tokenizer, examples, **kwargs):
        seen.extend(example.source_episode.table_id for example in examples)
        return {}, [_row(example, who) for example in examples]
    return evaluate


@pytest.fixture
def cell(tmp_path):
    render = tmp_path / "render"
    manifest = materialize_rendered_examples(
        [RenderedTrainingExample(e, "rendering-1", f"p{i}", "Answer: B") for i, e in enumerate(_episodes())],
        render, source_episode_manifest_id="episodes-1", rendering_contract_id="rendering-1",
    )
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    training = TrainingJobConfig(
        stage="direct_sft", base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir="train", output_dir=str(run_dir), wandb=WandbConfig(mode="disabled"),
        sft=SFTStageConfig(TrainerRuntimeConfig(str(run_dir), report_to=())),
    )
    training_path = tmp_path / "training.json"
    write_json_atomic(training_path, training.to_dict())
    write_json_atomic(run_dir / "stage_meta.json", {
        "status": "complete", "job_id": training.job_id, "final_model_path": str(run_dir / "final")})
    return EvaluationJobConfig(
        training_config_path=str(training_path), training_job_id=training.job_id,
        eval_artifact_dir=str(render), eval_manifest_id=manifest.manifest_id,
        output_dir=str(run_dir / "evaluations" / "suite" / "k4"), benchmark="suite", model_label="run",
        support_size=4, task_types=("classification",), engine="vllm",
    )


def _shard(config, owner, seen, monkeypatch):
    monkeypatch.setattr(job, "_verified_adapter_path", lambda *args: Path("adapter"))
    return run_evaluation_shard(config, owner, scorer_loader=lambda *args: (None, None, _evaluate(owner, seen)))


def test_shard_scores_from_the_end_and_main_takes_its_rows(cell, monkeypatch):
    shard_seen, main_seen = [], []
    # The shard alone writes every dataset, last one first.
    assert _shard(cell, "gpu3", shard_seen, monkeypatch) == 3
    assert shard_seen == ["table-2", "table-2", "table-1", "table-1", "table-0", "table-0"]
    monkeypatch.setattr(job, "load_vllm_scorer", lambda *a, **k: (None, None))
    monkeypatch.setattr(job, "evaluate_with_vllm", _evaluate("main", main_seen))
    result = run_evaluation_job(cell, tracking_initializer=lambda *args: None)
    assert main_seen == []
    rows = list(iter_prediction_rows(result["prediction_artifact_dir"]))
    assert [row["scored_by"] for row in rows] == ["gpu3"] * 6
    assert result["prediction_count"] == 6


def test_shard_stops_where_the_main_evaluation_holds_a_dataset(cell, monkeypatch):
    output_dir = Path(cell.output_dir)
    dataset_shards.claim(output_dir, "table-1", dataset_shards.MAIN_OWNER)
    seen = []
    assert _shard(cell, "gpu3", seen, monkeypatch) == 1
    assert seen == ["table-2", "table-2"]


def test_no_shard_directory_no_change(cell, monkeypatch):
    seen = []
    monkeypatch.setattr(job, "load_vllm_scorer", lambda *a, **k: (None, None))
    monkeypatch.setattr(job, "evaluate_with_vllm", _evaluate("main", seen))
    run_evaluation_job(cell, tracking_initializer=lambda *args: None)
    assert seen.count("table-0") == 2 and not (Path(cell.output_dir) / "shards").exists()


def _main(cell, seen, monkeypatch):
    monkeypatch.setattr(job, "load_vllm_scorer", lambda *a, **k: (None, None))
    monkeypatch.setattr(job, "evaluate_with_vllm", _evaluate("main", seen))
    return run_evaluation_job(cell, tracking_initializer=lambda *args: None)


def test_shard_takes_chunks_from_the_end_of_a_dataset_that_the_main_evaluation_holds(cell, monkeypatch):
    output_dir = Path(cell.output_dir)
    monkeypatch.setattr(job, "VLLM_RESUME_CHUNK_EPISODES", 1)
    dataset_shards.claim(output_dir, "table-2", dataset_shards.MAIN_OWNER)
    seen = []
    # Two episodes are left and a chunk is one: the shard scores one from the end and leaves one.
    assert _shard(cell, "gpu3", seen, monkeypatch) == 0
    assert seen == ["table-2"]
    episodes = [e.episode_id for e in _episodes() if e.table_id == "table-2"]
    parts = dataset_shards.read_parts(output_dir, "table-2", cell.evaluation_id, episodes)
    assert len(parts) == 1 and next(iter(parts.values()))["scored_by"] == "gpu3"


def test_main_evaluation_skips_the_episodes_in_the_shard_part_files(cell, monkeypatch):
    output_dir = Path(cell.output_dir)
    dataset_shards.shard_dir(output_dir).mkdir(parents=True)
    examples = {e.episode_id: e for e in _episodes()}
    table_1 = [e for e in examples.values() if e.table_id == "table-1"]
    shard_row = _row(SimpleNamespace(source_episode=table_1[1]), "gpu3")
    dataset_shards.append_part(output_dir, "table-1", cell.evaluation_id, "gpu3", [shard_row])
    seen = []
    result = _main(cell, seen, monkeypatch)
    assert seen.count("table-1") == 1 and seen.count("table-0") == 2 and seen.count("table-2") == 2
    rows = list(iter_prediction_rows(result["prediction_artifact_dir"]))
    assert [row["scored_by"] for row in rows] == ["main"] * 3 + ["gpu3"] + ["main"] * 2
    assert not list(dataset_shards.shard_dir(output_dir).glob("*.part.jsonl"))


def test_part_file_skips_a_cut_line(tmp_path):
    rows = [{"episode_id": "a", "v": 1}]
    path = dataset_shards.append_part(tmp_path, "t", "evaluation-1", "gpu3", rows)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"episode_id": "b", "v"')
    dataset_shards.append_part(tmp_path, "t", "evaluation-1", "gpu3", [{"episode_id": "c", "v": 3}])
    parts = dataset_shards.read_parts(tmp_path, "t", "evaluation-1", ["a", "b", "c"])
    assert sorted(parts) == ["a", "c"]


def test_shared_support_sets_go_set_by_set():
    from types import SimpleNamespace as N
    from tabgym.benchmark.job import _scoring_order

    def ex(table, seed, n):
        return N(prompt="x" * n, source_episode=N(table_id=table, episode_seed=seed, task_type="classification"))

    examples = [ex("t", 2, 10), ex("t", 1, 11), ex("t", 2, 12), ex("t", 1, 9)]
    order = [(e.source_episode.episode_seed, len(e.prompt)) for e in _scoring_order(examples)]
    assert order == [(1, 9), (1, 11), (2, 10), (2, 12)]


def test_plain_corpus_keeps_the_length_order():
    from types import SimpleNamespace as N
    from tabgym.benchmark.job import _scoring_order

    examples = [N(prompt="x" * n, source_episode=N(table_id="t", episode_seed=s, task_type="classification"))
                for s, n in ((1, 30), (2, 10), (3, 20))]
    assert [len(e.prompt) for e in _scoring_order(examples)] == [10, 20, 30]
