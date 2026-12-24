"""A 64k evaluation scores only the episodes whose render differs from a finished 16k cell."""

import json
from pathlib import Path

import pytest

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig, WandbConfig
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.budget_reuse import (
    PartialReuse,
    backfill_evaluation,
    budget64k_render,
)
from tabgym.benchmark.job import EvaluationJobConfig, run_evaluation_job
from tabgym.benchmark.predictions import iter_prediction_rows
from tabgym.core.targets import TaskType
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.materialize import materialize_rendered_examples
from tabgym.post_training.records import RenderedTrainingExample


def _episodes(split="split"):
    return [
        SourceEpisode.build(
            split_manifest_id=split, table_id=f"table-{i}", source_family_id=f"table-{i}",
            task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id=f"q{i}",
            feature_ids=["x"], episode_seed=i, query_target="yes",
            target_protocol_id="class-v1", class_choices=["no", "yes"],
            label_to_symbol=[("no", "A"), ("yes", "B")],
        )
        for i in range(3)
    ]


def _render(directory: Path, episodes, prompts, contract, episode_manifest="episodes-1"):
    return materialize_rendered_examples(
        [RenderedTrainingExample(episode, contract, prompt, "Answer: B")
         for episode, prompt in zip(episodes, prompts)],
        directory, source_episode_manifest_id=episode_manifest, rendering_contract_id=contract,
    )


def _row(example):
    episode = example.source_episode
    return {
        "episode_id": episode.episode_id, "table_id": episode.table_id,
        "task_type": "classification", "gold_label": "yes", "predicted_label": "yes",
        "gold": "B", "prediction": "B", "probabilities": {"A": 0.25, "B": 0.75},
        "probabilities_by_label": {"no": 0.25, "yes": 0.75}, "option_mass": 1.0,
        "class_choices": ["no", "yes"], "source_family_id": episode.source_family_id,
    }


def _evaluator(scored):
    def evaluate(model, tokenizer, examples, **kwargs):
        scored.extend(example.prompt for example in examples)
        return {}, [_row(example) for example in examples]
    return evaluate


@pytest.fixture
def cells(tmp_path):
    episodes = _episodes()
    render16 = tmp_path / "strable-core" / "k4" / "rendered"
    render64 = tmp_path / "strable-core-budget64k" / "k4" / "rendered"
    manifest16 = _render(render16, episodes, ["p0", "p1", "short p2"], "rendering-16k")
    manifest64 = _render(render64, episodes, ["p0", "p1", "long p2"], "rendering-64k")
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    training = TrainingJobConfig(
        stage="direct_sft", base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir="train", output_dir=str(run_dir),
        wandb=WandbConfig(mode="disabled"),
        sft=SFTStageConfig(TrainerRuntimeConfig(str(run_dir), report_to=())),
    )
    training_path = tmp_path / "training.json"
    write_json_atomic(training_path, training.to_dict())
    write_json_atomic(run_dir / "stage_meta.json", {
        "status": "complete", "job_id": training.job_id,
        "final_model_path": str(run_dir / "final"),
    })

    def config(render, manifest, benchmark):
        return EvaluationJobConfig(
            training_config_path=str(training_path), training_job_id=training.job_id,
            eval_artifact_dir=str(render), eval_manifest_id=manifest.manifest_id,
            output_dir=str(run_dir / "evaluations" / benchmark / "k4"),
            benchmark=benchmark, model_label="run", support_size=4,
            task_types=("classification",),
        )

    source = config(render16, manifest16, "strable")
    scored16 = []
    run_evaluation_job(
        source, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored16), tracking_initializer=lambda *args: None,
    )
    assert scored16 == ["p0", "p1", "short p2"]
    return source, config(render64, manifest64, "strable-budget64k")


def test_64k_evaluation_scores_only_the_episodes_that_differ(cells):
    _, target = cells
    scored = []
    result = run_evaluation_job(
        target, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["long p2"]
    assert result["prediction_count"] == 3
    assert result["budget_reuse"]["reused_episodes"] == 2
    assert result["budget_reuse"]["scored_episodes"] == 1
    rows = list(iter_prediction_rows(result["prediction_artifact_dir"]))
    assert len({row["episode_id"] for row in rows}) == 3


def test_fully_identical_render_loads_no_model(cells, tmp_path):
    source, target = cells
    # Make the 64k render identical to the 16k one.
    render = Path(target.eval_artifact_dir)
    for path in render.iterdir():
        path.unlink()
    manifest = _render(render, _episodes(), ["p0", "p1", "short p2"], "rendering-64k")
    target = EvaluationJobConfig(**{
        **{k: v for k, v in target.to_dict().items() if k != "evaluation_id"},
        "eval_manifest_id": manifest.manifest_id,
        "task_types": ("classification",),
    })

    def refuse(*args, **kwargs):
        raise AssertionError("no episode needs a model")

    result = run_evaluation_job(
        target, model_loader=refuse, evaluator=refuse,
        tracking_initializer=lambda *args: None,
    )
    assert result["budget_reuse"]["reused_episodes"] == 3


def test_reuse_needs_the_same_checkpoint(cells):
    source, target = cells
    record_path = Path(source.output_dir) / "evaluation.json"
    record = json.loads(record_path.read_text())
    record["config"]["evaluator_version"] = "another-evaluator"
    write_json_atomic(record_path, record)
    scored = []
    run_evaluation_job(
        target, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["p0", "p1", "long p2"]


def _set_source_engine(source, engine):
    record_path = Path(source.output_dir) / "evaluation.json"
    record = json.loads(record_path.read_text())
    record["config"]["engine"] = engine
    write_json_atomic(record_path, record)


def test_reuse_needs_the_same_engine_unless_cross_engine_reuse(cells):
    source, target = cells
    _set_source_engine(source, "vllm")
    scored = []
    run_evaluation_job(
        target, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["p0", "p1", "long p2"]


def test_cross_engine_reuse_copies_the_rows_of_another_engine(cells):
    source, target = cells
    _set_source_engine(source, "vllm")
    target = EvaluationJobConfig(**{
        **{k: v for k, v in target.to_dict().items() if k != "evaluation_id"},
        "task_types": ("classification",), "cross_engine_reuse": True,
    })
    scored = []
    result = run_evaluation_job(
        target, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["long p2"]
    record = result["budget_reuse"]
    assert record["reused_episodes"] == 2 and record["cross_engine"] is True
    assert [s["engine"] for s in record["sources"]] == ["vllm"]


def test_cross_engine_reuse_leaves_the_evaluation_id(cells):
    _, target = cells
    flagged = EvaluationJobConfig(**{
        **{k: v for k, v in target.to_dict().items() if k != "evaluation_id"},
        "task_types": ("classification",), "cross_engine_reuse": True,
    })
    assert flagged.evaluation_id == target.evaluation_id


def test_backfill_refuses_a_partially_identical_cell_and_writes_nothing(cells):
    source, target = cells
    assert backfill_evaluation(Path(source.output_dir), dry_run=False) == "partial 2/3"
    assert not Path(target.output_dir).exists()
    with pytest.raises(PartialReuse):
        run_evaluation_job(target, reuse_only=True, tracking_initializer=lambda *args: None)


def test_backfill_writes_the_64k_twin_of_an_identical_cell(cells):
    source, target = cells
    render = Path(target.eval_artifact_dir)
    for path in render.iterdir():
        path.unlink()
    _render(render, _episodes(), ["p0", "p1", "short p2"], "rendering-64k")
    assert backfill_evaluation(Path(source.output_dir), dry_run=False) == "backfilled"
    record = json.loads((Path(target.output_dir) / "evaluation.json").read_text())
    assert record["status"] == "complete"
    assert record["config"]["benchmark"] == "strable-budget64k"
    assert record["budget_reuse"]["reused_episodes"] == 3
    assert (Path(target.output_dir) / "aggregation" / "aggregation.json").exists()
    assert backfill_evaluation(Path(source.output_dir), dry_run=False) == "exists"


def test_budget64k_render_names_the_twin(tmp_path):
    root = tmp_path / "beyondarena-core"
    assert budget64k_render(root / "k8-qwen35-budget" / "rendered") == (
        tmp_path / "beyondarena-core-budget64k" / "k8" / "rendered")
    assert budget64k_render(root / "k8-5digit-qwen35" / "rendered") == (
        tmp_path / "beyondarena-core-budget64k" / "k8-5digit-qwen35" / "rendered")
    assert budget64k_render(root / "k8-5digit-qwen35-ps-names-v1" / "rendered") is None
    assert budget64k_render(tmp_path / "x-budget64k" / "k8" / "rendered") is None


def test_budget_reuse_copies_nothing_between_plain_and_latent_renders(cells, tmp_path):
    from tabgym.benchmark.budget_reuse import matching_episodes, target_keys
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    source, _ = cells
    latent_render = tmp_path / "latent-budget64k" / "k4" / "rendered"
    manifest = _render(
        latent_render, _episodes(),
        ["p0\nReasoning:", "p1\nReasoning:", "short p2\nReasoning:"], "rendering-latent",
    )
    latent = list(iter_rendered_examples(latent_render, load_rendered_manifest(latent_render)))
    assert manifest.manifest_id
    plain_render = Path(source.eval_artifact_dir)
    assert matching_episodes(target_keys(latent), plain_render) == set()


def test_budget_reuse_never_crosses_scorers(tmp_path):
    from tabgym.benchmark.budget_reuse import reusable_episode_records
    from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    episodes = _episodes()
    render16 = tmp_path / "strable-core" / "k4" / "rendered"
    render64 = tmp_path / "strable-core-budget64k" / "k4" / "rendered"
    manifest16 = _render(render16, episodes, ["p0", "p1", "p2"], "rendering-16k")
    manifest64 = _render(render64, episodes, ["p0", "p1", "p2"], "rendering-64k")
    examples = list(iter_rendered_examples(render64, load_rendered_manifest(render64)))
    cells = tmp_path / "episode-llm"
    cells.mkdir()
    out = cells / "strable-budget64k-k4-llada2-mini.json"

    def write_source(scorer):
        payload = {
            "format_version": "episode-baselines-v1", "model": "llada2-mini",
            "model_name": "inclusionAI/LLaDA2.0-mini", "model_revision": "rev-1",
            "prompt_format": "plain", "system_prompt": DEFAULT_SYSTEM_PROMPT,
            "episode_dir": str(render16), "rendered_manifest_id": manifest16.manifest_id,
            "predictions": [{"episode_id": e.source_episode.episode_id} for e in examples],
            **({} if scorer is None else {"scorer": scorer}),
        }
        write_json_atomic(cells / "strable-k4-llada2-mini.json", payload)

    def reuse(scorer):
        return reusable_episode_records(
            out, label="llada2-mini", model_name="inclusionAI/LLaDA2.0-mini", revision="rev-1",
            prompt_format="plain", system_prompt=DEFAULT_SYSTEM_PROMPT,
            rendered_manifest_id=manifest64.manifest_id,
            target_episode_manifest_id=manifest64.source_episode_manifest_id,
            examples=examples, scorer=scorer,
        )[0]

    # A causal source file has no scorer key, or the key "episode_llm".
    for causal in (None, "episode_llm"):
        write_source(causal)
        assert reuse("episode_llm-diffusion-v1") == {}
        assert len(reuse("episode_llm")) == 3
    write_source("episode_llm-diffusion-v1")
    assert reuse("episode_llm") == {}
    assert len(reuse("episode_llm-diffusion-v1")) == 3


def test_backfill_writes_no_64k_twin_of_a_diffusion_file(tmp_path):
    from tabgym.benchmark.budget_reuse import backfill_episode_file
    from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    episodes = _episodes()
    render16 = tmp_path / "strable-core" / "k4" / "rendered"
    render64 = tmp_path / "strable-core-budget64k" / "k4" / "rendered"
    manifest16 = _render(render16, episodes, ["p0", "p1", "p2"], "rendering-16k")
    _render(render64, episodes, ["p0", "p1", "p2"], "rendering-64k")
    examples = list(iter_rendered_examples(render16, load_rendered_manifest(render16)))
    cells = tmp_path / "episode-llm"
    cells.mkdir()
    source = cells / "strable-k4-llada2-mini.json"
    twin = cells / "strable-budget64k-k4-llada2-mini.json"

    def write_source(scorer):
        write_json_atomic(source, {
            "format_version": "episode-baselines-v1", "model": "llada2-mini",
            "model_name": "inclusionAI/LLaDA2.0-mini", "model_revision": "rev-1",
            "prompt_format": "plain", "system_prompt": DEFAULT_SYSTEM_PROMPT,
            "episode_dir": str(render16), "rendered_manifest_id": manifest16.manifest_id,
            "predictions": [{"episode_id": e.source_episode.episode_id} for e in examples],
            **({} if scorer is None else {"scorer": scorer}),
        })

    write_source("episode_llm-diffusion-v1")
    assert backfill_episode_file(source, dry_run=False) == "skip"
    assert not twin.exists()
    # The same file of a causal scorer gets its twin.
    for causal in (None, "episode_llm"):
        write_source(causal)
        assert backfill_episode_file(source, dry_run=True) == "would-backfill"


@pytest.mark.parametrize("recorded", [True, False])
def test_shared_support_subsets_of_one_corpus_reuse_each_other(cells, tmp_path, recorded):
    """A shared1 corpus and a shared4 corpus written from one 8-set corpus hold
    the same set-0 episodes under two source-episode manifests. The subset
    record lets the shared4 cell copy the shared1 predictions; without it the
    manifests differ and the cell scores every episode."""

    from tabgym.benchmark.budget_reuse import SUBSET_RECORD

    source16, _ = cells
    episodes = _episodes()
    one = tmp_path / "strable-core-shared1" / "k64" / "rendered"
    four = tmp_path / "strable-core-shared4" / "k64" / "rendered"
    manifest1 = _render(one, episodes[:1], ["p0"], "rendering-shared", "episodes-shared1")
    manifest4 = _render(four, episodes, ["p0", "p1", "p2"], "rendering-shared", "episodes-shared4")
    if recorded:
        for render in (one, four):
            write_json_atomic(render.parent / SUBSET_RECORD, {"source_episode_manifest_id": "episodes-shared8"})

    def config(render, manifest, benchmark):
        return EvaluationJobConfig(**{
            **{k: v for k, v in source16.to_dict().items() if k != "evaluation_id"},
            "eval_artifact_dir": str(render), "eval_manifest_id": manifest.manifest_id,
            "output_dir": str(Path(source16.output_dir).parent.parent / benchmark / "k64"),
            "benchmark": benchmark, "support_size": 64, "task_types": ("classification",),
        })

    scored1, scored4 = [], []
    run_evaluation_job(
        config(one, manifest1, "strable-shared1"), model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored1), tracking_initializer=lambda *args: None,
    )
    result = run_evaluation_job(
        config(four, manifest4, "strable-shared4"), model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored4), tracking_initializer=lambda *args: None,
    )
    assert scored1 == ["p0"]
    if recorded:
        assert scored4 == ["p1", "p2"]
        assert result["budget_reuse"]["reused_episodes"] == 1
        assert result["budget_reuse"]["sources"][0]["source_episode_manifest_id"] == "episodes-shared1"
    else:
        assert scored4 == ["p0", "p1", "p2"]


def test_episode_records_cross_engines_only_with_the_flag(tmp_path):
    from tabgym.benchmark.budget_reuse import reusable_episode_records
    from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    episodes = _episodes()
    render64 = tmp_path / "strable-core-budget64k" / "k4" / "rendered"
    render_long = tmp_path / "strable-core-budget262k" / "k4" / "rendered"
    manifest64 = _render(render64, episodes, ["p0", "p1", "short p2"], "rendering-64k")
    manifest_long = _render(render_long, episodes, ["p0", "p1", "long p2"], "rendering-262k")
    examples = list(iter_rendered_examples(render_long, load_rendered_manifest(render_long)))
    cells = tmp_path / "episode-llm"
    cells.mkdir()
    write_json_atomic(cells / "strable-budget64k-k4-qwen.json", {
        "format_version": "episode-baselines-v1", "model": "qwen",
        "model_name": "Qwen/Qwen3.5-9B", "model_revision": "rev-1",
        "prompt_format": "plain", "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "episode_dir": str(render64), "rendered_manifest_id": manifest64.manifest_id,
        "predictions": [{"episode_id": e.source_episode.episode_id} for e in examples],
    })

    def reuse(cross_engine):
        return reusable_episode_records(
            cells / "strable-budget262k-k4-qwen.json", label="qwen",
            model_name="Qwen/Qwen3.5-9B", revision="rev-1", prompt_format="plain",
            system_prompt=DEFAULT_SYSTEM_PROMPT, rendered_manifest_id=manifest_long.manifest_id,
            target_episode_manifest_id=manifest_long.source_episode_manifest_id,
            examples=examples, engine="vllm", cross_engine=cross_engine,
        )

    assert reuse(False)[0] == {}
    records, record = reuse(True)
    assert len(records) == 2
    assert record["cross_engine"] is True
    assert record["sources"][0]["engine"] == "transformers"


def _subset_split_target(cells, tmp_path, prompts):
    """A render of the same episodes under another split id, as a subset split writes it."""

    source, target = cells
    episodes = _episodes(split="split-subset")
    render = tmp_path / "nearest-test" / "k4" / "rendered"
    manifest = _render(render, episodes, prompts, "rendering-16k", episode_manifest="episodes-subset")
    payload = {k: v for k, v in target.to_dict().items() if k != "evaluation_id"}
    payload.update(eval_artifact_dir=str(render), eval_manifest_id=manifest.manifest_id,
                   output_dir=str(Path(source.output_dir).parent.parent / "nearest-test" / "k4"),
                   benchmark="nearest-test", task_types=("classification",))
    return source, episodes, payload


def test_subset_split_reuses_nothing_without_content_match_sources(cells, tmp_path):
    _, _, payload = _subset_split_target(cells, tmp_path, ["p0", "p1", "other p2"])
    scored = []
    run_evaluation_job(
        EvaluationJobConfig(**payload), model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["p0", "p1", "other p2"]


def test_content_match_copies_identical_episodes_under_the_target_ids(cells, tmp_path):
    source, episodes, payload = _subset_split_target(cells, tmp_path, ["p0", "p1", "other p2"])
    target = EvaluationJobConfig(**{**payload, "content_match_sources": (source.output_dir,)})
    scored = []
    result = run_evaluation_job(
        target, model_loader=lambda *args: (object(), object()),
        evaluator=_evaluator(scored), tracking_initializer=lambda *args: None,
    )
    assert scored == ["other p2"]
    record = result["budget_reuse"]
    assert record["reused_episodes"] == 2
    assert [(s["match"], s["reused_episodes"]) for s in record["sources"]] == [("content", 2)]
    rows = list(iter_prediction_rows(result["prediction_artifact_dir"]))
    assert [row["episode_id"] for row in rows] == [episode.episode_id for episode in episodes]
    assert {episode.episode_id for episode in _episodes()}.isdisjoint(row["episode_id"] for row in rows)


def test_content_match_refuses_a_source_of_another_checkpoint(cells, tmp_path):
    source, _, payload = _subset_split_target(cells, tmp_path, ["p0", "p1", "other p2"])
    record_path = Path(source.output_dir) / "evaluation.json"
    record = json.loads(record_path.read_text())
    record["config"]["evaluator_version"] = "another-evaluator"
    write_json_atomic(record_path, record)
    target = EvaluationJobConfig(**{**payload, "content_match_sources": (source.output_dir,)})
    with pytest.raises(ValueError, match="scored like this cell"):
        run_evaluation_job(
            target, model_loader=lambda *args: (object(), object()),
            evaluator=_evaluator([]), tracking_initializer=lambda *args: None,
        )


def test_content_match_sources_leave_the_evaluation_id_and_survive_json(cells, tmp_path):
    source, _, payload = _subset_split_target(cells, tmp_path, ["p0", "p1", "other p2"])
    plain = EvaluationJobConfig(**payload)
    flagged = EvaluationJobConfig(**{**payload, "content_match_sources": (source.output_dir,)})
    assert flagged.evaluation_id == plain.evaluation_id
    assert EvaluationJobConfig.from_dict(flagged.to_dict()) == flagged
