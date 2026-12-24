#!/usr/bin/env python
"""Rate checkpoints of a training run on its validation corpus with a chosen regression readout.

The trainer rates each checkpoint on the transformers engine with the readout of
``sft.runtime.task_eval_regression_decoding`` (greedy for the configs from before
2026-12-06, expected_bin for newer bins100 configs). This script rates the same
checkpoints on the same validation examples against the same reference pool
through vLLM, once per readout. The default
readouts are ``expected_bin`` (the readout of the bins100 suite cells) and
``greedy`` (the control against the trainer's own number).

    python tools/validation_readout.py run --training-config CONFIG [--steps 16000 32000]
    python tools/validation_readout.py report --training-config CONFIG

``run`` scores each step in its own process, because one process holds one
vLLM engine, and then prints the report. Without ``--steps`` it takes every
annealed checkpoint of the run. A step that has an output file is not scored
again. The outputs are ``<run>/validation-readout/step<N>.json`` (the metrics
per readout) and ``step<N>-<readout>.rows.jsonl`` (the prediction rows). They
are monitoring values: no report, figure or checkpoint selection reads them.

``--eval-artifact-dir`` and ``--reference-pool`` rate the checkpoints on another
validation render and its pool, for example the filtered set
``t4-validation-v2``. Give ``--output-name`` with them, so that the outputs go to
their own directory of the run. ``--step 0`` with ``--final`` rates the exported
``final`` adapter of a run that has no checkpoint of its last step.
``--all-tables`` scores every table of the render.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUTPUT_DIR = "validation-readout"
DEFAULT_READOUTS = ("expected_bin", "greedy")


def _config(path: str):
    from tabgym.post_training.job import TrainingJobConfig

    return TrainingJobConfig.from_json(path)


def _run_dir(config) -> Path:
    from tabgym.core.paths import resolve_artifact_path

    return Path(resolve_artifact_path(config.output_dir))


def checkpoint_dir(run_dir: Path, step: int) -> Path:
    """The annealed copy of a step if the run has one, else the rolling checkpoint."""

    for candidate in (run_dir / "annealed" / f"checkpoint-{step}", run_dir / f"checkpoint-{step}"):
        # A full-finetune checkpoint holds the model and has no adapter.
        if (candidate / "adapter_config.json").exists() or (candidate / "config.json").exists():
            return candidate
    raise FileNotFoundError(f"no checkpoint of step {step} under {run_dir}")


def annealed_steps(run_dir: Path) -> list[int]:
    return sorted(
        int(path.name.split("-")[1]) for path in (run_dir / "annealed").glob("checkpoint-*")
        if (path / "adapter_config.json").exists()
    )


def ensure_scoring_vllm(argv: list[str]) -> None:
    """Start this script again in the scoring vLLM venv when the python has another vLLM."""

    from importlib.metadata import PackageNotFoundError, version

    from tabgym.benchmark.engines import SCORING_VLLM_VERSION
    from tabgym.benchmark.episode_llm import scoring_python

    try:
        current = version("vllm").split("+")[0]
    except PackageNotFoundError:
        current = None
    if current == SCORING_VLLM_VERSION:
        return
    if os.environ.get("TABGYM_VLLM_REEXEC"):
        raise SystemExit(f"the scoring venv has vLLM {current}, not {SCORING_VLLM_VERSION}")
    python = scoring_python()
    if not python.exists():
        raise SystemExit(f"no scoring vLLM venv at {python} (set TABGYM_VLLM_VENV)")
    env = dict(os.environ, TABGYM_VLLM_REEXEC="1", VLLM_USE_FLASHINFER_SAMPLER="0",
               PATH=f"{python.parent}:{os.environ.get('PATH', '')}",
               PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    # The transformers allocator setting breaks the vLLM memory pool.
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.chdir(REPO)
    os.execve(str(python), [str(python), "-u", str(Path(__file__).resolve()), *argv], env)


def _other_validation(config, args):
    """The config with the validation render and pool of the command line, if given."""

    from dataclasses import replace

    changes = {}
    if args.eval_artifact_dir:
        changes["eval_artifact_dir"] = args.eval_artifact_dir
    if args.reference_pool:
        changes["validation_reference_pool"] = args.reference_pool
    if changes and args.output_name == OUTPUT_DIR:
        raise SystemExit("give --output-name with another validation render or pool")
    return replace(config, **changes) if changes else config


def validation_examples(config, all_tables: bool = False):
    """The examples that the trainer scores, and the rendered manifest they come from.

    ``all_tables`` takes every table of the render, not the first
    ``task_eval_max_tables`` tables of each task type.
    """

    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest
    from tabgym.post_training.runner import _runtime, monitoring_examples, select_task_types

    manifest = load_rendered_manifest(config.eval_artifact_dir)
    examples = select_task_types(
        list(iter_rendered_examples(config.eval_artifact_dir, manifest)), config.task_types,
    )
    runtime = _runtime(config)
    limit = None if all_tables else getattr(runtime, "task_eval_max_tables", None)
    return monitoring_examples(examples, limit), manifest


def score(args) -> int:
    ensure_scoring_vllm(sys.argv[1:])

    from importlib.metadata import version

    from tabgym.core.artifacts import read_json, write_json_atomic
    from tabgym.benchmark.job import evaluate_with_vllm, load_vllm_scorer
    from tabgym.benchmark.reference_pool import (
        load_reference_pool, rating_metrics, verify_pool_against_corpus,
    )
    from tabgym.benchmark.regression_decoding import RegressionDecoding
    from tabgym.prompting.prompt_format import build_prompt_formatter

    config = _other_validation(_config(args.training_config), args)
    run_dir = _run_dir(config)
    adapter = run_dir / "final" if args.final else checkpoint_dir(run_dir, args.step)
    name = "final" if args.final else f"step{args.step}"
    out_dir = run_dir / args.output_name
    out_path = out_dir / f"{name}.json"
    done = read_json(out_path).get("readouts", {}) if out_path.exists() else {}
    readouts = [mode for mode in args.readouts if mode not in done]
    if not readouts:
        print(f"step {args.step}: every readout is in {out_path}", flush=True)
        return 0

    examples, manifest = validation_examples(config, args.all_tables)
    if not config.validation_reference_pool:
        raise SystemExit("the training config has no validation_reference_pool")
    pool = load_reference_pool(config.validation_reference_pool)
    verify_pool_against_corpus(pool, manifest, examples)

    scorer, tokenizer = load_vllm_scorer(config, adapter, read_json(run_dir / "stage_meta.json"))
    formatter = build_prompt_formatter(config.prompt_format, tokenizer, config.system_prompt)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in readouts:
        metrics, rows = evaluate_with_vllm(
            scorer, tokenizer, examples, formatter=formatter, decoding=RegressionDecoding(mode),
        )
        metrics.update(rating_metrics(rows, pool))
        rows_path = out_dir / f"{name}-{mode}.rows.jsonl"
        rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        done[mode] = metrics
        write_json_atomic(out_path, {
            "job_id": config.job_id,
            "step": args.step,
            "checkpoint": str(adapter),
            "eval_manifest_id": manifest.manifest_id,
            "reference_pool_id": pool.pool_id,
            "engine": "vllm",
            "vllm_version": version("vllm"),
            "num_examples": len(examples),
            "readouts": done,
        })
        print(f"step {args.step} {mode}: Elo {metrics.get('evaluation/rating_elo'):.1f}", flush=True)
    return 0


def trainer_ratings(run_dir: Path) -> dict[int, dict]:
    """The trainer's own evaluation rows per step, from the newest trainer state of the run."""

    states = sorted(
        list(run_dir.glob("checkpoint-*/trainer_state.json"))
        + list(run_dir.glob("annealed/checkpoint-*/trainer_state.json")),
        key=lambda path: int(path.parent.name.split("-")[1]),
    )
    if not states:
        return {}
    history = json.loads(states[-1].read_text())["log_history"]
    return {int(row["step"]): row for row in history if "eval_rating_elo" in row}


def report(args) -> int:
    config = _config(args.training_config)
    run_dir = _run_dir(config)
    trainer = trainer_ratings(run_dir)
    files = sorted((run_dir / args.output_name).glob("step*.json"),
                   key=lambda path: int(path.stem.removeprefix("step")))
    files += sorted((run_dir / args.output_name).glob("final.json"))
    if not files:
        print(f"no readout files under {run_dir / args.output_name}")
        return 1
    modes = sorted({mode for path in files for mode in json.loads(path.read_text())["readouts"]})
    header = ["step", "trainer greedy Elo"] + [f"{mode} Elo" for mode in modes] \
        + [f"{mode} median nRMSE" for mode in modes]
    print(" | ".join(header))
    for path in files:
        payload = json.loads(path.read_text())
        step = int(payload["step"])
        cells = [path.stem.removeprefix("step")]
        row = trainer.get(step)
        cells.append("-" if row is None else f"{row['eval_rating_elo']:.0f}")
        for key, fmt in (("evaluation/rating_elo", "{:.0f}"),
                         ("evaluation/regression_normalized_rmse_median", "{:.3f}")):
            for mode in modes:
                value = payload["readouts"].get(mode, {}).get(key)
                cells.append("-" if value is None else fmt.format(value))
        print(" | ".join(cells))
    return 0


def run(args) -> int:
    config = _config(args.training_config)
    run_dir = _run_dir(config)
    steps = args.steps or annealed_steps(run_dir)
    if not steps:
        raise SystemExit(f"no annealed checkpoint under {run_dir}; give --steps")
    failed = []
    for step in steps:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "score",
                   "--training-config", args.training_config, "--step", str(step),
                   "--readouts", *args.readouts, "--output-name", args.output_name]
        for flag, value in (("--eval-artifact-dir", args.eval_artifact_dir),
                            ("--reference-pool", args.reference_pool)):
            if value:
                command += [flag, value]
        if subprocess.run(command, cwd=REPO).returncode != 0:
            failed.append(step)
    report(args)
    if failed:
        print(f"FAILED steps: {failed}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "score", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--training-config", required=True)
        sub.add_argument("--eval-artifact-dir", default=None,
                         help="rate on this validation render, not the one of the training config")
        sub.add_argument("--reference-pool", default=None, help="pool.json of that render")
        sub.add_argument("--output-name", default=OUTPUT_DIR,
                         help="directory of the outputs under the run directory")
        if name == "run":
            sub.add_argument("--steps", type=int, nargs="*", default=None,
                             help="checkpoint steps; default: every annealed checkpoint")
        if name == "score":
            sub.add_argument("--step", type=int, required=True)
            sub.add_argument("--all-tables", action="store_true",
                             help="score every validation table; the trainer of a config with "
                                  "task_eval_max_tables scores a part of them")
            sub.add_argument("--final", action="store_true",
                             help="rate the exported final adapter; the step is a label only")
        if name != "report":
            sub.add_argument("--readouts", nargs="+", default=list(DEFAULT_READOUTS),
                             choices=("greedy", "expected_bin", "sample_median"))
    args = parser.parse_args()
    return {"run": run, "score": score, "report": report}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
