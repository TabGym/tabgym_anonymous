#!/usr/bin/env python
"""Emit an evaluation job config from completed training and evaluation artifacts.

`prepare-direct-sft` emits an evaluation job as a side effect of the pilot path.
The production path materializes its evaluation corpus separately, because
production evaluation must use `evaluation_sampling` (class-balanced queries and
a support reservoir disjoint from the query set) rather than the generic training
sampler.

That leaves two identities to join: the training job ID and the rendered
evaluation manifest ID. Both are content-addressed, so they cannot be written by
hand ahead of time and must not be guessed. This reads them from the completed
artifacts and writes a config that validates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def many(path: str) -> int:
    """Write the job config of each line of `path`, a JSON list of the arguments of one call.

    One process writes every config of a group. The import of EvaluationJobConfig
    loads torch, which takes about 65 s on Cluster, so a process for each cell
    delayed the start of a worker by minutes. It stops at the first refused cell.
    """
    for line in Path(path).read_text().splitlines():
        if line.strip() and main(json.loads(line)) != 0:
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--training-output-dir", required=True,
                        help="directory holding the completed stage_meta.json")
    parser.add_argument("--eval-artifact-dir", required=True,
                        help="rendered evaluation corpus directory")
    parser.add_argument("--output-dir", required=True,
                        help="where the evaluation run writes its artifacts")
    parser.add_argument("--config-out", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--benchmark", required=True,
                        help="benchmark label shown in reporting (for example beyondarena)")
    parser.add_argument("--model-label", required=True,
                        help="stable human-readable model label shown in reporting")
    parser.add_argument("--task-types", nargs="+", default=None,
                        choices=("classification", "regression"),
                        help="defaults to the task types the checkpoint trained on")
    parser.add_argument("--support-size", type=int, required=True,
                        help="few-shot support size represented by this evaluation corpus")
    parser.add_argument("--inference-batch-size", type=int, default=4,
                        help="prompts scored per forward pass; batches are length-sorted, "
                             "so 4 roughly halves the short-prompt (k=4, k=8) cells. Enters "
                             "the evaluation id when not 1.")
    parser.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=None,
                        help="merge the LoRA weights into the base weights before scoring "
                             "(about 1.45 times faster). Enters the evaluation id when on. "
                             "The default keeps the setting of an existing --config-out, so "
                             "a cell that started keeps its id, and turns it on for a new cell.")
    parser.add_argument("--engine", choices=("transformers", "vllm", "fork"), default=None,
                        help="scoring engine. transformers is refused. fork scores a shared-support "
                             "corpus (classification and bins100 expected_bin) with "
                             "tabgym/benchmark/fork_scoring.py. A finished cell keeps the engine of its "
                             "result, and an existing --config-out keeps its engine; every other cell "
                             "takes --engine, or vllm.")
    parser.add_argument("--checkpoint-step", type=int, default=None,
                        help="score checkpoint-<step> under the training output directory "
                             "instead of the exported final adapter; its SHA256 is pinned "
                             "into the config so a later rewrite of the directory fails loudly")
    parser.add_argument("--regression-decoding", choices=("greedy", "sample_median", "expected_bin"),
                        default="greedy",
                        help="the regression point estimate (tabgym.benchmark.regression_decoding); "
                             "a sampled readout needs the vllm engine and enters the evaluation id")
    parser.add_argument("--cross-engine-reuse", action="store_true",
                        help="let budget reuse copy the predictions of a finished cell of the same "
                             "weights that another engine scored (tabgym.benchmark.budget_reuse); "
                             "does not enter the evaluation id")
    parser.add_argument("--content-match-source", action="append", default=[],
                        help="output directory of a finished cell of the same weights whose rows budget "
                             "reuse may copy by content, for a render of a subset split; repeat for more "
                             "cells; does not enter the evaluation id")
    parser.add_argument("--probe", action="store_true",
                        help="score a checkpoint of an unfinished run with no annealed copy, as a diagnostic; "
                             "--benchmark must end in -probe (EvaluationJobConfig.probe)")
    parser.add_argument("--regression-samples", type=int, default=16)
    parser.add_argument("--regression-temperature", type=float, default=1.0)
    args = parser.parse_args(argv)

    stage_meta = json.loads(
        (Path(args.training_output_dir) / "stage_meta.json").read_text()
    )
    # An annealed checkpoint of a WSD-S run is final while the run trains on.
    annealed = args.checkpoint_step is not None and (
        Path(args.training_output_dir) / "annealed" / f"checkpoint-{args.checkpoint_step}"
    ).is_dir()
    if stage_meta.get("status") != "complete" and not annealed and not args.probe:
        raise SystemExit(
            f"training stage is {stage_meta.get('status')!r}, not complete; "
            "evaluate only a finished run"
        )
    rendered = json.loads(
        (Path(args.eval_artifact_dir) / "manifest.json").read_text()
    )

    # EvaluationJobConfig defaults task_types to both, and the evaluation config
    # decides what gets scored, so omitting it scores a classification-only
    # checkpoint on regression datasets it never trained on. Default to what the
    # checkpoint was trained on.
    task_types = args.task_types or list(
        stage_meta.get("config", {}).get("task_types")
        or ("classification", "regression")
    )

    checkpoint = None
    if args.checkpoint_step is not None:
        checkpoint = Path(args.training_output_dir) / f"checkpoint-{args.checkpoint_step}"
        if not checkpoint.exists():
            # A WSD-S run keeps a copy of each annealed checkpoint there.
            checkpoint = Path(args.training_output_dir) / "annealed" / checkpoint.name
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != args.checkpoint_step:
            raise SystemExit(f"{checkpoint} is at step {state['global_step']}")
        from tabgym.core.artifacts import checkpoint_weights_sha256

        checkpoint_sha256 = checkpoint_weights_sha256(checkpoint)

    payload = {
        "training_config_path": str(Path(args.training_config).resolve()),
        "training_job_id": stage_meta["job_id"],
        "task_types": list(task_types),
        "eval_artifact_dir": str(Path(args.eval_artifact_dir).resolve()),
        "eval_manifest_id": rendered["manifest_id"],
        "output_dir": str(Path(args.output_dir).resolve()),
        "metric_prefix": "test",
        "table_bootstrap_replicates": args.bootstrap_replicates,
        "benchmark": args.benchmark,
        "model_label": args.model_label,
        "support_size": args.support_size,
        "inference_batch_size": args.inference_batch_size,
    }
    # Scoring is vLLM only (2026-11-06), apart from the fork engine of
    # shared-support corpora (2026-11-26). A finished cell keeps the engine of
    # its result, and a cell with transformers rows keeps its config until
    # ops/rekey_eval_partial.py --engine vllm moves it (the evaluator refuses
    # it before that). Every other cell scores with --engine, or vLLM.
    if args.engine == "transformers":
        raise SystemExit("scoring is vLLM only: --engine transformers is refused")
    existing = Path(args.config_out)
    result = Path(args.output_dir) / "evaluation.json"
    if result.exists():
        engine = (json.loads(result.read_text()).get("config") or {}).get("engine", "transformers")
    elif existing.exists():
        engine = json.loads(existing.read_text()).get("engine", "transformers")
    elif (int(stage_meta.get("latent_steps", 0) or 0) > 0
          or int(rendered.get("reasoning_count", 0) or 0) > 0):
        raise SystemExit("scoring is vLLM only, and the vLLM evaluator scores no latent run "
                         "and no reasoning corpus")
    else:
        engine = args.engine or "vllm"
    if engine in ("vllm", "fork"):
        payload["engine"] = engine
    if args.regression_decoding != "greedy":
        payload["regression_decoding"] = args.regression_decoding
        if args.regression_decoding == "sample_median":
            payload["regression_samples"] = args.regression_samples
            payload["regression_temperature"] = args.regression_temperature
    merge = args.merge_adapter
    if merge is None and engine == "vllm":
        # vLLM applies the adapter itself; merging is the transformers speed-up.
        merge = False
    if merge is None:
        existing = Path(args.config_out)
        result = Path(args.output_dir) / "evaluation.json"
        if existing.exists():
            merge = bool(json.loads(existing.read_text()).get("merge_adapter", False))
        elif result.exists():
            merge = bool((json.loads(result.read_text()).get("config") or {}).get("merge_adapter", False))
        else:
            # A cell with partial rows but no config scored unmerged.
            merge = not (Path(args.output_dir) / "partial" / "progress.json").exists()
    if merge:
        payload["merge_adapter"] = True
    if args.cross_engine_reuse:
        payload["cross_engine_reuse"] = True
    if args.content_match_source:
        from tabgym.core.paths import portable_artifact_path

        payload["content_match_sources"] = tuple(
            portable_artifact_path(str(Path(source).resolve())) for source in args.content_match_source)
    if args.probe:
        payload["probe"] = True
    if checkpoint is not None:
        payload["checkpoint_step"] = args.checkpoint_step
        payload["checkpoint_sha256"] = checkpoint_sha256

    from tabgym.benchmark.job import EvaluationJobConfig

    config = EvaluationJobConfig(**payload)
    config.validate()

    out = Path(args.config_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"  training_job_id: {payload['training_job_id']}")
    print(f"  eval_manifest_id: {payload['eval_manifest_id']}")
    print(f"  evaluation_id:   {config.evaluation_id}")
    print(f"  task_types:      {payload['task_types']}")
    print(f"  engine:          {engine}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--many"]:
        raise SystemExit(many(sys.argv[2]))
    raise SystemExit(main())
