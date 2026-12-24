"""Pinned, resumable classification baselines with native-format coverage audits."""

from pathlib import Path
import json
import warnings

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.data.pipeline import MaterializationJobConfig, run_materialization_job
from tabgym.benchmark.aggregate import AggregationJobConfig, run_aggregation_job
from tabgym.benchmark.job import evaluation_wandb_settings, load_base_model
from tabgym.benchmark.predictions import load_prediction_manifest, materialize_prediction_rows, iter_prediction_rows
from tabgym.benchmark.tabula_native import TABULA_REVISION, TabulaFormatter, native_example
from tabgym.benchmark.task_metrics import evaluate_rendered_examples
from tabgym.core.ids import stable_id
from tabgym.prompting.prompt_format import PLAIN_FORMATTER
from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples


def _init_wandb(*, label, benchmark, support_size, evaluation_id, model_name, revision):
    """A W&B run for one base-comparison cell, or None if W&B is off or unreachable.

    The run id is the evaluation id, so a resubmitted cell continues its run.
    `WANDB_MODE=disabled` turns the run off.
    """

    try:
        import wandb
        return wandb.init(project="tabgym", id=evaluation_id, resume="allow",
            settings=evaluation_wandb_settings(),
            name=f"{label}-{benchmark}-k{support_size}", group=label,
            tags=["base-comparison", "evaluation", label],
            config={"evaluation_id": evaluation_id, "benchmark": benchmark, "support_size": support_size,
                    "model_label": label, "model_name": model_name, "revision": revision})
    except Exception as error:  # pragma: no cover - backend/network dependent
        warnings.warn(f"W&B tracking unavailable; continuing locally: {error}", RuntimeWarning, stacklevel=2)
        return None


def run_base_comparison(render_config, output, *, benchmark, support_size, native=False):
    cfg = MaterializationJobConfig.from_json(render_config)
    parent = Path(cfg.rendered_output_dir)
    if not (parent / "manifest.json").exists():
        run_materialization_job(cfg)
    manifest = load_rendered_manifest(parent)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model_name = "mlfoundations/tabula-8b" if native else "Qwen/Qwen3.5-9B"
    revision = TABULA_REVISION if native else "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    label = "tabula8b-native-v1" if native else "qwen35-initial-sft-evidence-v1"
    evaluation_id = stable_id("base-comparison", {"model": model_name, "revision": revision,
        "parent_manifest": manifest.manifest_id, "native": native, "version": 1})
    run = _init_wandb(label=label, benchmark=benchmark, support_size=support_size,
        evaluation_id=evaluation_id, model_name=model_name, revision=revision)
    try:
        result = _score_and_aggregate(parent, manifest, output, evaluation_id, model_name, revision, label,
            benchmark=benchmark, support_size=support_size, native=native, run=run)
    finally:
        if run is not None:
            run.finish()
    return result


def _score_and_aggregate(parent, manifest, output, evaluation_id, model_name, revision, label, *,
                         benchmark, support_size, native, run):
    from transformers import AutoTokenizer
    predictions = output / "predictions"
    if (predictions / "manifest.json").exists():
        prediction = load_prediction_manifest(predictions)
        if prediction.evaluation_id != evaluation_id:
            raise ValueError("baseline output belongs to another evaluation")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        examples, excluded = [], []
        for e in iter_rendered_examples(parent, manifest):
            if e.source_episode.task_type.value != "classification":
                continue
            candidate = native_example(e) if native else e
            if native:
                tokens = len(tokenizer(candidate.prompt, add_special_tokens=True)["input_ids"])
                reserve = max(len(tokenizer.encode(label, add_special_tokens=False)) for label in candidate.answer_choices) + 1
                if tokens + reserve > 8192:
                    excluded.append(e.source_episode.episode_id)
                    continue
            examples.append(candidate)
        if not examples:
            raise ValueError("baseline has no eligible episodes")
        if native:
            native_manifest = materialize_rendered_examples(examples, output / "native-corpus",
                source_episode_manifest_id=stable_id("native-eligible-source", {
                    "parent": manifest.source_episode_manifest_id,
                    "episodes": [e.source_episode.episode_id for e in examples]}),
                rendering_contract_id=examples[0].rendering_contract_id)
            scored_manifest_id = native_manifest.manifest_id
        else:
            scored_manifest_id = manifest.manifest_id
        write_json_atomic(output / "coverage.json", {
            "parent_manifest_id": manifest.manifest_id, "eval_manifest_id": scored_manifest_id,
            "included_episode_ids": [e.source_episode.episode_id for e in examples],
            "excluded_episode_ids": excluded, "excluded_reason": "native prompt plus answer exceeds 8192 tokens",
            "comparison_rule": "filter other models to these same episode IDs before comparing",
            "scoring": "forced-choice class-value token likelihood, mean per token; native continuation has no leading space",
        })
        if run is not None:
            run.log({"coverage/included_episodes": len(examples), "coverage/excluded_episodes": len(excluded)})
        model = load_base_model(model_name, revision)
        _, rows = evaluate_rendered_examples(model, tokenizer, examples,
            formatter=TabulaFormatter(format="plain") if native else PLAIN_FORMATTER,
            inference_batch_size=1 if native else 4)
        prediction = materialize_prediction_rows(rows, predictions, evaluation_id=evaluation_id,
            training_job_id=f"base:{model_name}@{revision}", eval_manifest_id=scored_manifest_id)
    agg = AggregationJobConfig(prediction_artifact_dir=str(predictions),
        prediction_manifest_id=prediction.manifest_id, output_dir=str(output / "aggregation"),
        benchmark=benchmark, model_label=label, support_size=support_size)
    result = run_aggregation_job(agg)
    if run is not None:
        summaries = json.loads((output / "aggregation" / "aggregation.json").read_text()).get("summaries", {})
        run.summary.update({f"{name}/{key}": value for name, summary in summaries.items()
                            for key, value in summary.items() if isinstance(value, (int, float))})
    return result


def aggregate_native_matched(baseline_dir, candidate_predictions, parent_rendered, output,
                             *, benchmark, support_size, model_label):
    """Restrict a candidate to native-baseline coverage with checked provenance."""
    baseline_dir, output = Path(baseline_dir), Path(output)
    coverage = read_json(baseline_dir / "coverage.json")
    parent = load_rendered_manifest(parent_rendered)
    candidate = load_prediction_manifest(candidate_predictions)
    if parent.manifest_id != coverage["parent_manifest_id"] or candidate.eval_manifest_id != parent.manifest_id:
        raise ValueError("native comparison uses a different parent rendering")
    eligible = coverage["included_episode_ids"]
    allowed = set(eligible)
    if len(eligible) != len(allowed):
        raise ValueError("native coverage contains duplicate episode IDs")
    examples = [e for e in iter_rendered_examples(parent_rendered, parent)
                if e.source_episode.episode_id in allowed]
    if [e.source_episode.episode_id for e in examples] != eligible:
        raise ValueError("native coverage does not reproduce the parent's episode order")
    paired = materialize_rendered_examples(examples, baseline_dir / "matched-parent-corpus",
        source_episode_manifest_id=stable_id("native-eligible-source", {
            "parent": parent.source_episode_manifest_id, "episodes": eligible}),
        rendering_contract_id=parent.rendering_contract_id)
    rows = {row["episode_id"]: row for row in iter_prediction_rows(candidate_predictions, candidate)
            if row["episode_id"] in allowed}
    if set(rows) != allowed:
        raise ValueError(f"candidate is missing {len(allowed - set(rows))} native-eligible episodes")
    for example in examples:
        row = rows[example.source_episode.episode_id]
        if (row["query_row_id"] != example.source_episode.query_row_id
                or row["gold_label"] != example.source_episode.query_target):
            raise ValueError("candidate prediction disagrees with the paired query or gold target")
    prediction = materialize_prediction_rows((rows[eid] for eid in eligible), output / "predictions",
        evaluation_id=stable_id("native-matched-candidate", {
            "candidate": candidate.manifest_id, "baseline_coverage": coverage,
        }), training_job_id=candidate.training_job_id, eval_manifest_id=paired.manifest_id)
    write_json_atomic(output / "pairing.json", {
        "native_prediction_manifest_id": load_prediction_manifest(baseline_dir / "predictions").manifest_id,
        "candidate_prediction_manifest_id": candidate.manifest_id,
        "matched_prediction_manifest_id": prediction.manifest_id,
        "episode_count": len(eligible), "excluded_episode_count": len(coverage["excluded_episode_ids"]),
        "source_episode_manifest_id": paired.source_episode_manifest_id,
    })
    return run_aggregation_job(AggregationJobConfig(
        prediction_artifact_dir=str(output / "predictions"), prediction_manifest_id=prediction.manifest_id,
        output_dir=str(output / "aggregation"), benchmark=benchmark,
        model_label=model_label + "-tabula-matched", support_size=support_size))
