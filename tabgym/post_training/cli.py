"""Command-line entry point for one immutable, resumable training stage."""

from __future__ import annotations

import argparse

from tabgym.data.pipeline import MaterializationJobConfig, run_materialization_job
from tabgym.data.smoke import create_smoke_artifacts
from tabgym.benchmark.job import EvaluationJobConfig, run_evaluation_job
from tabgym.benchmark.reference_pool import (
    build_reference_pool,
    frozen_rating_summary,
    predict_base_llm,
    write_reference_pool,
)
from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT
from tabgym.benchmark.aggregate import (
    AggregationJobConfig,
    CheckpointComparisonJobConfig,
    compare_prediction_artifacts,
    run_aggregation_job,
)
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.runner import require_reference_pool, run_training_job
from tabgym.post_training.run_claim import RunOwnedElsewhere
from tabgym.core.safe_stop import RUN_OWNED_ELSEWHERE_EXIT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tabgym")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="run or resume one TRL stage")
    train.add_argument("--config", required=True, help="JSON TrainingJobConfig path")
    materialize = subparsers.add_parser(
        "materialize", help="build immutable source and rendered episode artifacts"
    )
    materialize.add_argument("--config", required=True, help="JSON MaterializationJobConfig path")
    smoke = subparsers.add_parser("smoke-data", help="create a tiny production-format corpus")
    smoke.add_argument("--output", required=True, help="artifact output directory")
    evaluate = subparsers.add_parser(
        "evaluate", help="fresh-load a completed adapter and evaluate a frozen corpus"
    )
    evaluate.add_argument("--config", required=True, help="EvaluationJobConfig JSON path")
    shard = subparsers.add_parser(
        "evaluate-shard", help="score the datasets of a running vLLM cell from the end, on another GPU",
    )
    shard.add_argument("--config", required=True, help="EvaluationJobConfig JSON path of the cell")
    shard.add_argument("--owner", required=True, help="name of this shard in the claim files, e.g. box-a-gpu3")
    base_compare = subparsers.add_parser("evaluate-base-comparison", help="score a pinned initialization or native TabuLa-8B")
    base_compare.add_argument("--render-config", required=True)
    base_compare.add_argument("--output", required=True)
    base_compare.add_argument("--benchmark", required=True)
    base_compare.add_argument("--support-size", type=int, required=True)
    base_compare.add_argument("--native-tabula", action="store_true")
    aggregate = subparsers.add_parser(
        "aggregate", help="compute table-level metrics from frozen prediction rows"
    )
    aggregate.add_argument("--config", required=True, help="AggregationJobConfig JSON path")
    compare = subparsers.add_parser(
        "compare", help="compute paired table-level checkpoint contrasts"
    )
    compare.add_argument("--config", required=True, help="CheckpointComparisonJobConfig JSON path")
    cards = subparsers.add_parser(
        "generate-table-cards", help="generate and freeze one schema-only card per table"
    )
    cards.add_argument("--config", required=True, help="TableCardJobConfig JSON path")
    pool_build = subparsers.add_parser(
        "reference-pool-build",
        help="score frozen opponents on a validation corpus and freeze their ratings",
    )
    pool_build.add_argument("--source-episodes", required=True, help="source episode directory")
    pool_build.add_argument("--rendered", required=True, help="rendered corpus directory")
    pool_build.add_argument(
        "--baseline", action="append", default=[], metavar="NAME=PATH",
        help="episode-baselines JSON scored on the same source episodes",
    )
    pool_build.add_argument(
        "--llm", action="append", default=[], metavar="NAME=DIR",
        help="prediction artifact directory written by reference-pool-base-llm",
    )
    pool_build.add_argument("--out", required=True, help="directory receiving pool.json")
    pool_build.add_argument("--prior-games", type=float, default=1.0)
    pool_build.add_argument("--ties", choices=("half", "skip"), default="half")
    pool_base = subparsers.add_parser(
        "reference-pool-base-llm",
        help="predict a rendered corpus with the untrained base model, as a pool opponent",
    )
    pool_base.add_argument("--base-model", required=True)
    pool_base.add_argument("--revision", required=True)
    pool_base.add_argument("--rendered", required=True, help="rendered corpus directory")
    pool_base.add_argument("--out", required=True, help="prediction artifact directory")
    pool_base.add_argument(
        "--task-types", nargs="+", default=("classification", "regression"),
        choices=("classification", "regression"),
    )
    pool_base.add_argument("--batch-size", type=int, default=1)
    pool_base.add_argument("--tokenizer", default=None)
    pool_base.add_argument("--prompt-format", default="plain", choices=("plain", "chat"),
                           help="wrap each prompt in the tokenizer's chat template (instruct models)")
    pool_base.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    pool_base.add_argument("--max-regression-new-tokens", type=int, default=16,
                           help="generation budget per regression answer; raise it for a model "
                                "that reasons in a <think> block before its number")
    args = parser.parse_args(argv)
    if args.command == "reference-pool-build":
        def named(items):
            pairs = [item.split("=", 1) for item in items]
            if any(len(pair) != 2 for pair in pairs):
                raise SystemExit("opponents are given as NAME=PATH")
            return {name: path for name, path in pairs}

        pool = build_reference_pool(
            source_dir=args.source_episodes, rendered_dir=args.rendered,
            baselines=named(args.baseline), llms=named(args.llm),
            prior_games=args.prior_games, ties=args.ties,
        )
        path = write_reference_pool(pool, args.out)
        print(frozen_rating_summary(pool))
        print(f"complete: {path}")
        return 0
    if args.command == "reference-pool-base-llm":
        manifest = predict_base_llm(
            base_model=args.base_model, revision=args.revision, rendered_dir=args.rendered,
            output_dir=args.out, task_types=args.task_types,
            inference_batch_size=args.batch_size, tokenizer_name_or_path=args.tokenizer,
            prompt_format=args.prompt_format, system_prompt=args.system_prompt,
            max_regression_new_tokens=args.max_regression_new_tokens,
        )
        print(f"complete: {manifest.manifest_id} ({manifest.prediction_count} rows)")
        return 0
    if args.command == "smoke-data":
        result = create_smoke_artifacts(args.output)
        print(f"complete: {result['training_config']} ({result['training_job_id']})")
        return 0
    if args.command == "materialize":
        config = MaterializationJobConfig.from_json(args.config)
        source, rendered = run_materialization_job(config)
        print(f"complete: {source.manifest_id} -> {rendered.manifest_id}")
        return 0
    if args.command == "evaluate-base-comparison":
        from tabgym.benchmark.base_job import run_base_comparison
        from tabgym.core.paths import resolve_artifact_path
        run_base_comparison(args.render_config, resolve_artifact_path(args.output),
                            benchmark=args.benchmark, support_size=args.support_size,
                            native=args.native_tabula)
        return 0
    if args.command == "evaluate":
        result = run_evaluation_job(EvaluationJobConfig.from_json(args.config))
        print(f"{result['status']}: {result['evaluation_id']}")
        return 0
    if args.command == "evaluate-shard":
        from tabgym.benchmark.job import run_evaluation_shard

        written = run_evaluation_shard(EvaluationJobConfig.from_json(args.config), args.owner)
        print(f"shard {args.owner}: {written} datasets")
        return 0
    if args.command == "aggregate":
        result = run_aggregation_job(AggregationJobConfig.from_json(args.config))
        print(f"complete: {result['aggregation_id']}")
        return 0
    if args.command == "compare":
        result = compare_prediction_artifacts(
            CheckpointComparisonJobConfig.from_json(args.config)
        )
        print(f"complete: {result['comparison_id']}")
        return 0
    if args.command == "generate-table-cards":
        from tabgym.data.table_cards_job import TableCardJobConfig, run_table_card_job
        result = run_table_card_job(TableCardJobConfig.from_json(args.config))
        print(f"{result['status']}: {result['job_id']} ({result['accepted']} accepted, "
              f"{result['fallback']} fallback, {result['truncated']} truncated) -> {result['output_path']}")
        return 0
    config = TrainingJobConfig.from_json(args.config)
    require_reference_pool(config)
    try:
        result = run_training_job(config)
    except RunOwnedElsewhere as error:
        # Every rank gets the refusal, so every rank exits with this code.
        print(f"run owned elsewhere: {error}", flush=True)
        return RUN_OWNED_ELSEWHERE_EXIT
    print(f"{result['status']}: {result['job_id']}")
    return 0
