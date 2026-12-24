#!/usr/bin/env python
"""Score an untrained LLM on the same few-shot episodes the baselines saw.

The GBDT/TabPFN baselines are fitted on each episode's exact support rows and
predict that episode's exact query row (see episode_baselines.py). To place a
language model on the same axes, it has to be scored on those same episodes
rather than on a separate protocol -- otherwise the comparison measures the
protocol, not the model.

Inference reuses predict_rendered_examples, the path the training-time evaluator
already uses, so a zero-shot number here and a finetuned number there differ only
by the weights.

The scorer uses vLLM (tabgym.benchmark.vllm_scoring) only, and it starts itself
again in the scoring vLLM venv when the running python has another vLLM release. vLLM splits the
layers over the visible GPUs by tensor parallelism. Each record and the output
name the engine, and a partial from the other engine is refused, unless
ops/rekey_eval_partial.py moved the cell to vLLM and recorded how many rows
transformers scored.

Output is the episode-baselines-v1 schema, so these results flow through the
existing explorer loader instead of a parallel one.

One conversion matters and is easy to get wrong: predict_rendered_examples keys
class probabilities by answer *symbol* (A/B/C...), and the episode builder
permutes symbols per episode. Pooling those across a table's episodes -- which is
exactly what ROC AUC does -- would mix classes together, because "A" is a
different class in different episodes. The label-keyed view is emitted instead.
"""

from __future__ import annotations

import argparse
from typing import Any
import json
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from tabgym.core import safe_stop
from tabgym.benchmark import gpu_sleep
from tabgym.benchmark.cell_claim import CellClaim
from tabgym.benchmark.episode_tracking import EpisodeTracker, add_tracking_arguments
from tabgym.core.artifacts import file_sha256
from tabgym.benchmark.regression_decoding import (
    DEFAULT_SAMPLES, DEFAULT_TEMPERATURE, REGRESSION_DECODINGS, RegressionDecoding,
)
from tabgym.core.finished_index import finished_header, stub_payload
from tabgym.core.sliding_flex_attention import PADDED_NAME, resolve_attn_implementation
from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT, build_prompt_formatter


#: The evaluator identity of a diffusion-model cell. Budget reuse never
#: copies records between two cells of different scorers.
DIFFUSION_SCORER = "episode_llm-diffusion-v1"


def to_episode_baseline_record(row: dict, model_label: str) -> dict:
    """Convert one prediction row into the schema the explorer reads."""

    record = {
        "episode_id": row["episode_id"],
        "table_id": row["table_id"],
        "task_type": row["task_type"],
        "model": model_label,
        "support_size": row["support_size"],
    }
    if row["task_type"] == "classification":
        # Label namespace, never the symbol namespace: symbols are permuted per
        # episode, so symbol-keyed probabilities are not comparable across the
        # episodes that a per-table ROC AUC pools.
        record.update({
            "prediction": row["predicted_label"],
            "gold": row["gold_label"],
            "correct": bool(row["predicted_label"] == row["gold_label"]),
            "probabilities": row["probabilities_by_label"],
            "support_classes": list(row["class_choices"]),
            # Carried through so a chance-level score can be told apart from a
            # model that never answered in the required format. Renormalizing
            # over the options makes those two look identical afterwards.
            "option_mass": row.get("option_mass"),
        })
    else:
        # effective_prediction applies the frozen support-median fallback when the
        # model emits something unparseable, so an unparseable answer scores as a
        # bad prediction rather than dropping the episode and flattering the model.
        record.update({
            "prediction": row["effective_prediction"],
            "gold": row["gold"],
            "regression_scale": row.get("regression_scale"),
            "parsed": row.get("parsed"),
            "truncated": row.get("truncated"),
            # The answer transform of the render and the readout that produced
            # the point estimate, so a row says what number it came from.
            **({"answer_transform": row["answer_transform"]} if row.get("answer_transform") else {}),
            **({key: row[key] for key in ("decoding", "sample_count", "samples_parsed", "sample_iqr")
                if key in row} if row.get("decoding", "greedy") != "greedy" else {}),
        })
    return record


def completed_output(out: Path, *, expected: int) -> bool:
    """True when `out` is a finished scorer artifact covering every selected episode."""

    if not out.is_file():
        return False
    try:
        with out.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return False
    return completed_payload(payload, expected=expected)


def completed_payload(payload: dict, *, expected: int) -> bool:
    return (
        payload.get("format_version") == "episode-baselines-v1"
        and payload.get("episode_count") == expected
    )


def engine_rekey_path(out: Path) -> Path:
    """The record that ops/rekey_eval_partial.py writes when it moves a cell to vLLM."""

    return out.with_suffix(out.suffix + ".partial.rekeyed.json")


def engine_rekey(out: Path) -> dict | None:
    path = engine_rekey_path(out)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def resolve_engine(args) -> str:
    """The engine of a run. Scoring is vLLM only (2026-11-06).

    The scorer refuses a run that vLLM cannot score here: --engine transformers,
    a diffusion model, an image cell or an adapter. It also refuses a cell whose
    partial rows transformers scored and that ops/rekey_eval_partial.py has
    not moved to vLLM, because one cell never mixes engines without that record.
    """

    from tabgym.benchmark.diffusion_scoring import diffusion_family

    if args.engine == "transformers":
        raise SystemExit("scoring is vLLM only: --engine transformers is refused")
    if args.engine == "fork":
        # The shared-support exception of 2026-11-26 (tabgym/benchmark/fork_scoring.py).
        if args.image_root is not None or args.adapter is not None:
            raise SystemExit("--engine fork takes no --image-root or --adapter")
        return "fork"
    if diffusion_family(args.model) is not None:
        raise SystemExit(f"scoring is vLLM only, and vLLM cannot load the diffusion model {args.model}")
    if args.image_root is not None or args.adapter is not None:
        raise SystemExit("scoring is vLLM only, and this scorer gives vLLM no --image-root or --adapter")
    out = Path(args.out)
    if (record := engine_rekey(out)) is not None:
        return record.get("new_engine", "vllm")
    partial = out.with_suffix(out.suffix + ".partial.jsonl")
    try:
        with partial.open(encoding="utf-8") as handle:
            first = handle.readline()
    except OSError:
        return "vllm"
    if first.strip() and json.loads(first).get("engine", "transformers") != "vllm":
        raise SystemExit(f"{partial} has transformers rows: move the cell with "
                         "ops/rekey_eval_partial.py --engine vllm --model MODEL OUT.json")
    return "vllm"


def _fork_versions() -> dict[str, str]:
    """The releases that a fork-engine cell scored with (provenance, as in job.py)."""

    from importlib.metadata import version

    return {name: version(name) for name in ("transformers", "torch", "flash-linear-attention")}


def scoring_python() -> Path:
    """The python of the scoring vLLM venv (ops/env.sh on Cluster, a link on the boxes)."""

    venv = (os.environ.get("TABGYM_VLLM_VENV") or os.environ.get("CLUSTER_SCORING_VLLM_VENV")
            or str(Path.home() / ".venvs" / "tabgym-scoring-vllm-py311"))
    return Path(venv) / "bin" / "python"


def ensure_scoring_vllm(argv: list[str]) -> None:
    """Run this scorer in the scoring vLLM venv, so a launcher may start it from any venv.

    When the running python has another vLLM release (or none), the process
    starts again in the scoring venv with --engine vllm and the same arguments.
    """

    from importlib.metadata import PackageNotFoundError, version

    from tabgym.benchmark.engines import SCORING_VLLM_VERSION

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
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, TABGYM_VLLM_REEXEC="1", VLLM_USE_FLASHINFER_SAMPLER="0",
               PATH=f"{python.parent}:{os.environ.get('PATH', '')}",
               PYTHONPATH=os.pathsep.join(filter(None, [str(repo), os.environ.get("PYTHONPATH")])))
    # The transformers allocator setting breaks the vLLM memory pool.
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    rest, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg == "--engine":
            skip = True
        elif not arg.startswith("--engine="):
            rest.append(arg)
    print(f"vLLM {current} is not the scoring release {SCORING_VLLM_VERSION}; "
          f"starting again in {python}", flush=True)
    os.chdir(repo)
    os.execve(str(python), [str(python), "-u", "-m", "tabgym.benchmark.episode_llm",
                            *rest, "--engine", "vllm"], env)


def load_partial_records(path: Path, examples, model_label: str,
                         engine: str = "transformers", decoding: str = "greedy") -> list[dict]:
    """Resume only an exact prefix of the frozen rendered corpus."""

    if not path.exists():
        return []
    # A cell moved to vLLM keeps the first rows that the old engine scored.
    rekey = engine_rekey(Path(str(path).removesuffix(".partial.jsonl")))
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if line_number > len(examples):
                raise ValueError("partial LLM result exceeds the frozen corpus")
            expected = examples[line_number - 1].source_episode.episode_id
            if row.get("episode_id") != expected:
                raise ValueError("partial LLM result is not a frozen-corpus prefix")
            if row.get("model") != model_label:
                raise ValueError("partial LLM result belongs to another model")
            moved = (rekey is not None and engine == rekey["new_engine"]
                     and row.get("engine", "transformers") == rekey["old_engine"]
                     and line_number <= rekey["old_engine_rows"])
            if row.get("engine", "transformers") != engine and not moved:
                raise ValueError(f"partial LLM result was scored with the "
                                 f"{row.get('engine', 'transformers')} engine, not {engine}")
            found = row.get("decoding", "greedy")
            if row.get("task_type") == "regression" and found != decoding:
                raise ValueError(f"partial LLM result was decoded with {found}, not {decoding}")
            rows.append(row)
    return rows


def check_adapter(path: Path) -> None:
    """Refuse an adapter that is not a final adapter or that changes the vision tower.

    Only the `final` adapter of a run is reported. An adapter key with `visual`
    changes the vision tower, and a text-only run must not have one.
    """

    path = Path(path)
    if path.name != "final":
        raise ValueError(f"adapter {path} is not a 'final' adapter directory")
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as handle:
        visual = [key for key in handle.keys() if "visual" in key]  # noqa: SIM118 - safe_open is not iterable
    if visual:
        raise ValueError(f"adapter {path} has {len(visual)} visual keys, e.g. {visual[0]}")


def select_examples(examples, *, task_type: str | None, limit: int):
    """Apply an explicit task smoke filter before taking a deterministic prefix."""

    selected = list(examples)
    if task_type:
        selected = [
            example for example in selected
            if example.source_episode.task_type == task_type
        ]
    return selected[:limit] if limit else selected


#: Episodes per flush of the partial file. A safe stop waits for one chunk at most.
CHUNK_EPISODES = 16
#: vLLM batches the prompts of one chunk, so its chunks are larger.
VLLM_CHUNK_EPISODES = 128
#: The fork scorer keeps the cache of the last prefix from one chunk to the next
#: (ForkScorer.prefix_cache), so its chunks stay small.
FORK_CHUNK_EPISODES = 32


def safe_stop_path(out: Path) -> Path:
    """Give the safe-stop request file of the output file `out`."""

    return Path(f"{out}{safe_stop.SAFE_STOP_FILE}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rendered", help="rendered episode directory")
    parser.add_argument("--model", required=True, help="HuggingFace model name")
    parser.add_argument(
        "--revision", required=True,
        help="Immutable model revision. Required: a moving tag would make the "
             "number unreproducible and silently incomparable to later runs.",
    )
    parser.add_argument(
        "--label", required=True,
        help="Name shown in the explorer, e.g. qwen2.5-1.5b-base",
    )
    parser.add_argument("--out")
    parser.add_argument(
        "--cell", action="append", default=[], metavar="RENDERED=OUT[=WANDB_RUN_NAME]",
        help="one cell of the same model; may repeat. The cells share one loaded "
             "engine, so a job of several cells pays the model load once. "
             "Replaces --rendered, --out and --wandb-run-name.",
    )
    parser.add_argument(
        "--task-type", choices=("classification", "regression"),
        help="Optional smoke/diagnostic filter applied before --limit.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default=PADDED_NAME)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--device-map", choices=("auto",),
        help="Split the layers over all visible GPUs, for weights larger than one card.",
    )
    parser.add_argument("--prompt-format", default="plain", choices=("plain", "chat"),
                        help="wrap each prompt in the tokenizer's chat template (instruct models)")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--image-root", type=Path,
        help="The images/ directory of an image corpus. The prompts are then scored "
             "with their images through the model processor.",
    )
    parser.add_argument("--adapter", type=Path, help="A LoRA adapter directory named 'final'.")
    parser.add_argument(
        "--merge-adapter", action="store_true",
        help="Merge the --adapter weights into the base weights before scoring (about 1.45 "
             "times faster; bf16 rounding changes the probabilities by up to 0.03).",
    )
    parser.add_argument(
        "--attention", choices=("block-causal", "bidirectional"),
        help="Diffusion models only: replaces the attention type of the model family. "
             "A value different from the family default must end the label as '-<attention>'.",
    )
    parser.add_argument(
        "--engine", choices=("auto", "transformers", "vllm", "fork"), default="auto",
        help="vllm (and auto, the default): score through vLLM, with tensor parallelism over "
             "the visible GPUs. fork: score a shared-support render (classification, or bins100 "
             "regression with --regression-decoding expected_bin) with "
             "tabgym/benchmark/fork_scoring.py in the Qwen3.5 venv (fla, causal-conv1d). "
             "transformers is refused.",
    )
    parser.add_argument(
        "--regression-decoding", choices=REGRESSION_DECODINGS, default="greedy",
        help="vLLM only: the regression point estimate. sample_median takes the median of "
             "--regression-samples samples at --regression-temperature; expected_bin takes "
             "the expectation over the scored bin strings of a bins100 render.",
    )
    parser.add_argument("--regression-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--regression-temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--cross-engine-reuse", action="store_true",
        help="let budget reuse copy the predictions of a finished file of the same model that "
             "another engine scored (tabgym.benchmark.budget_reuse)",
    )
    parser.add_argument("--max-model-len", type=int, default=73728,
                        help="vLLM only: the longest formatted prompt it accepts")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                        help="vLLM only: the share of each card that it takes")
    add_tracking_arguments(parser)
    args = parser.parse_args()
    cells = parse_cells(args, parser)
    # The refusals that depend on no cell (engine, model family, adapter) come
    # before the restart in the scoring venv; each cell's partial is checked
    # again in the loop below.
    first = argparse.Namespace(**vars(args))
    first.rendered, first.out, _ = cells[0]
    args.engine = resolve_engine(first)
    print(f"engine: {args.engine}", flush=True)
    if args.engine != "fork":
        ensure_scoring_vllm(sys.argv[1:])
    from tabgym.benchmark.diffusion_scoring import diffusion_family

    family = diffusion_family(args.model)
    if args.merge_adapter and args.adapter is None:
        parser.error("--merge-adapter needs --adapter")
    if family is not None:
        if args.image_root is not None or args.adapter is not None:
            parser.error("a diffusion model takes no --image-root and no --adapter")
        if (args.attention is not None and args.attention != family.attention
                and not args.label.endswith(f"-{args.attention}")):
            parser.error(f"--label must end in '-{args.attention}' when --attention "
                         f"replaces the family attention '{family.attention}'")
    elif args.attention is not None:
        parser.error("--attention applies to diffusion models only")
    if args.engine == "vllm":
        if family is not None or args.image_root is not None or args.adapter is not None:
            parser.error("--engine vllm takes no diffusion model, --image-root or --adapter")
        from tabgym.benchmark.engines import vllm_supports

        if not vllm_supports(args.model):
            parser.error(f"vLLM cannot load {args.model} (tabgym.benchmark.engines)")
    elif args.engine == "fork":
        if family is not None:
            parser.error("--engine fork takes no diffusion model")
        if args.regression_decoding not in ("greedy", "expected_bin"):
            parser.error("--engine fork reads regression with --regression-decoding expected_bin only")
        if args.task_type == "regression" and args.regression_decoding != "expected_bin":
            parser.error("--engine fork scores regression with --regression-decoding expected_bin")
    elif args.regression_decoding != "greedy":
        parser.error("--regression-decoding other than greedy needs --engine vllm")
    try:
        RegressionDecoding(args.regression_decoding, args.regression_samples,
                           args.regression_temperature)
    except ValueError as error:
        parser.error(str(error))
    if args.adapter is not None:
        # Before the model loads, so a bad adapter costs no GPU time.
        check_adapter(args.adapter)
    scorers: dict[str, Any] = {}
    status = 0
    for rendered, out, run_name in cells:
        cell_args = argparse.Namespace(**vars(args))
        cell_args.rendered, cell_args.out, cell_args.wandb_run_name = rendered, out, run_name
        cell_args.engine = resolve_engine(cell_args)
        status = max(status, score_cell(cell_args, family, scorers))
    return status


def parse_cells(args, parser) -> list[tuple[str, str, str | None]]:
    """The (rendered, out, wandb run name) of each cell of the job."""

    if args.cell and (args.rendered or args.out):
        parser.error("--cell replaces --rendered and --out")
    if not args.cell:
        if not (args.rendered and args.out):
            parser.error("give --rendered and --out, or one --cell per cell")
        return [(args.rendered, args.out, args.wandb_run_name)]
    cells = []
    for spec in args.cell:
        parts = spec.split("=")
        if len(parts) not in (2, 3):
            parser.error(f"--cell takes RENDERED=OUT[=WANDB_RUN_NAME], not {spec!r}")
        cells.append((parts[0], parts[1], parts[2] if len(parts) == 3 else None))
    return cells


def score_cell(args, family, scorers: dict[str, Any]) -> int:
    """Score one cell. ``scorers`` holds the engine that the cells share."""

    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    manifest = load_rendered_manifest(args.rendered)
    examples = select_examples(
        iter_rendered_examples(args.rendered, manifest),
        task_type=args.task_type,
        limit=args.limit,
    )
    print(f"{len(examples)} episodes from {manifest.manifest_id}", flush=True)
    if family is not None:
        from tabgym.benchmark.task_metrics import refuse_non_diffusion_examples

        # Before the model loads, so a wrong corpus costs no GPU time.
        refuse_non_diffusion_examples(examples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = finished_header(out)
    if header and completed_payload(stub_payload(header), expected=len(examples)):
        # box-a holds the finished file. archive_from_cluster.sh evict-committed may
        # have removed the copy on this host.
        print(f"{args.label}: box-a holds {out} with all {len(examples)} episodes, skipping",
              flush=True)
        return 0
    if completed_output(out, expected=len(examples)):
        # A requeued Slurm job re-enters here with the final file already
        # written; scoring it again only burns GPU time and rewinds the W&B run.
        print(f"{args.label}: {out} already holds all {len(examples)} episodes, skipping",
              flush=True)
        return 0
    claim = CellClaim(out)
    if not claim.take():
        return 0
    # A signal or the request file `<out>.safe-stop` now only sets a flag. The
    # directory of the output holds other cells, so the file names this one.
    safe_stop.install(safe_stop_path(out))
    try:
        return score(args, manifest, examples, out, claim, scorers)
    finally:
        claim.release()


def score(args, manifest, examples, out: Path, claim: CellClaim,
          scorers: dict[str, Any] | None = None) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    from tabgym.core.artifacts import write_json_atomic
    from tabgym.benchmark.budget_reuse import reusable_episode_records
    from tabgym.benchmark.diffusion_scoring import diffusion_family
    from tabgym.benchmark.job import uses_image_text_class
    from tabgym.core.paths import portable_artifact_path
    from tabgym.prompting.tokenizer_loading import load_tokenizer
    from tabgym.benchmark.task_metrics import predict_rendered_examples_batched

    engine = getattr(args, "engine", "transformers")
    decoding = RegressionDecoding(
        getattr(args, "regression_decoding", "greedy"),
        getattr(args, "regression_samples", DEFAULT_SAMPLES),
        getattr(args, "regression_temperature", DEFAULT_TEMPERATURE),
    )
    partial = out.with_suffix(out.suffix + ".partial.jsonl")
    rows = load_partial_records(partial, examples, args.label, engine=engine,
                                decoding=decoding.mode)
    if rows:
        print(f"resuming after {len(rows)}/{len(examples)} episodes", flush=True)
    # Episodes that another prompt budget of this model rendered identically
    # are copied, not scored again (tabgym.benchmark.budget_reuse). The match
    # does not see the images or the adapter, so those runs score every episode.
    # A diffusion model also scores every episode.
    family = diffusion_family(args.model)
    diffusion_fields = {} if family is None else {
        "scorer": DIFFUSION_SCORER,
        "attention": family.attention if args.attention is None else args.attention,
    }
    if family is None and args.image_root is None and args.adapter is None:
        reused, reuse_record = reusable_episode_records(
            out, label=args.label, model_name=args.model, revision=args.revision,
            prompt_format=args.prompt_format, system_prompt=args.system_prompt,
            rendered_manifest_id=manifest.manifest_id,
            target_episode_manifest_id=manifest.source_episode_manifest_id,
            examples=examples, engine=engine, decoding=decoding.mode,
            target_render=Path(args.rendered),
            cross_engine=getattr(args, "cross_engine_reuse", False),
        )
    else:
        reused, reuse_record = {}, None
    if reused:
        print(f"budget reuse: {len(reused)}/{len(examples)} episodes copied", flush=True)
    needs_model = any(example.source_episode.episode_id not in reused
                      for example in examples[len(rows):])

    if family is None:
        tokenizer = load_tokenizer(args.model, revision=args.revision)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=True,
        )
    formatter = build_prompt_formatter(args.prompt_format, tokenizer, args.system_prompt)
    processor = None
    if args.image_root is not None:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model_class = (
        AutoModelForImageTextToText
        if uses_image_text_class(args.model)
        else AutoModelForCausalLM
    )
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    model = None
    vllm_scorer = None
    fork_scorer = None
    if needs_model and engine == "fork":
        # One model for all cells of the job, as for vLLM.
        if scorers is not None and "fork" in scorers:
            fork_scorer = scorers["fork"]
        else:
            from tabgym.benchmark.fork_scoring import ForkScorer

            fork_scorer = ForkScorer(args.model, args.revision)
            print(f"loaded {args.model}@{args.revision[:8]} for the fork scorer", flush=True)
            if scorers is not None:
                scorers["fork"] = fork_scorer
    elif needs_model and engine == "vllm":
        # The cells of one job share the engine: the weight load, the compile
        # and the KV-cache profiling run once per job, not once per cell.
        if scorers is not None and "vllm" in scorers:
            vllm_scorer = scorers["vllm"]
        else:
            import torch

            from tabgym.benchmark.vllm_scoring import VllmScorer

            vllm_scorer = VllmScorer(
                args.model, args.revision, dtype=args.dtype,
                tensor_parallel_size=max(torch.cuda.device_count(), 1),
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                image_text=uses_image_text_class(args.model),
            )
            print(f"loaded {args.model}@{args.revision[:8]} in vLLM on "
                  f"{max(torch.cuda.device_count(), 1)} GPUs", flush=True)
            if scorers is not None:
                scorers["vllm"] = vllm_scorer
    elif needs_model:
        if family is not None:
            from tabgym.benchmark import diffusion_scoring

            model = diffusion_scoring.load_diffusion_model(
                args.model, args.revision, getattr(torch, args.dtype),
            )
        else:
            model = model_class.from_pretrained(
                args.model,
                revision=args.revision,
                dtype=getattr(torch, args.dtype),
                attn_implementation=resolve_attn_implementation(args.attn_implementation),
                **({"device_map": args.device_map} if args.device_map else {}),
            )
            model.config.use_cache = True
        if args.image_root is not None:
            from tabgym.benchmark.vision_scoring import linearize_patch_convs

            print(f"patch convolutions as matmul: {linearize_patch_convs(model)}", flush=True)
        if args.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter))
            if args.merge_adapter:
                model = model.merge_and_unload()
            meta_path = Path(args.adapter).resolve().parent / "stage_meta.json"
            latent_steps = (
                int(json.loads(meta_path.read_text()).get("latent_steps", 0) or 0)
                if meta_path.exists() else 0
            )
            if latent_steps > 0:
                from tabgym.post_training.latent_model import LatentWrapper, latent_answer_marker_ids

                model = LatentWrapper(
                    model, latent_steps=latent_steps,
                    answer_marker_ids=latent_answer_marker_ids(tokenizer),
                )
        if torch.cuda.is_available() and not args.device_map:
            model = model.to("cuda")
        model.eval()
        print(f"loaded {args.model}@{args.revision[:8]} on {next(model.parameters()).device}",
              flush=True)

    started = time.time()
    per_table: dict[str, int] = defaultdict(int)
    for row in rows:
        per_table[row["table_id"]] += 1
    tracker = EpisodeTracker.start(
        args, label=args.label, episode_dir=args.rendered, out=out, total=len(examples),
        variant=(
            *sorted({example.answer_transform for example in examples} - {""}),
            *((decoding.mode,) if decoding.mode != "greedy" else ()),
        ),
        config={
            "model_name": args.model, "model_revision": args.revision,
            "prompt_format": args.prompt_format, "inference_batch_size": args.batch_size,
            "adapter_merged": bool(args.merge_adapter),
            "rendered_manifest_id": manifest.manifest_id, "scorer": "episode_llm",
            "engine": engine,
            **decoding.record(),
            "resumed_from": len(rows),
            **diffusion_fields,
        },
    )
    # Chunked so a long run reports progress, and a failure or a safe stop loses
    # at most one chunk.
    chunk = (FORK_CHUNK_EPISODES if fork_scorer is not None
             else VLLM_CHUNK_EPISODES if vllm_scorer is not None else CHUNK_EPISODES)
    with partial.open("a", encoding="utf-8") as checkpoint:
        for start in range(len(rows), len(examples), chunk):
            batch = examples[start : start + chunk]
            to_score = [example for example in batch
                        if example.source_episode.episode_id not in reused]
            if fork_scorer is not None:
                raws = fork_scorer.predict(tokenizer, to_score, formatter) if to_score else []
            elif vllm_scorer is not None:
                from tabgym.benchmark.vllm_scoring import IncompleteOutputError

                try:
                    raws = (vllm_scorer.predict(tokenizer, to_score, formatter, decoding=decoding)
                            if to_score else [])
                except IncompleteOutputError:
                    if not safe_stop.requested():
                        raise
                    # A preemption SIGTERM also stopped the vLLM engine, which aborted
                    # this chunk. The chunks before it are on disk.
                    print("safe stop: vLLM aborted the current chunk; the scorer stops", flush=True)
                    tracker.finish_preempted()
                    raise safe_stop.SafeStopExit()
            else:
                raws = predict_rendered_examples_batched(
                    model, tokenizer, to_score, batch_size=args.batch_size, formatter=formatter,
                    processor=processor, image_root=args.image_root,
                    diffusion_family=family, attention=args.attention,
                ) if to_score else []
            scored = {
                raw["episode_id"]: {**to_episode_baseline_record(raw, args.label),
                                    **({"engine": engine} if (vllm_scorer or fork_scorer) is not None
                                       else {})}
                for raw in raws
            }
            for example in batch:
                episode_id = example.source_episode.episode_id
                record = reused.get(episode_id) or scored[episode_id]
                rows.append(record)
                checkpoint.write(json.dumps(record, separators=(",", ":")) + "\n")
                per_table[record["table_id"]] += 1
            checkpoint.flush()
            done = min(start + chunk, len(examples))
            print(f"  {done}/{len(examples)}", flush=True)
            tracker.progress(done, tables=len(per_table))
            claim.refresh()
            if done < len(examples):
                gpu_sleep.maybe_sleep(vllm_scorer, gpu_sleep.sleep_path(safe_stop_path(out)),
                                      keepalive=claim.refresh)
            if safe_stop.requested() and done < len(examples):
                # The chunk is on disk; a restart scores only the rest.
                print("safe stop: the scorer stops after this chunk", flush=True)
                tracker.finish_preempted()
                raise safe_stop.SafeStopExit()

    payload = {
        "format_version": "episode-baselines-v1",
        "model": args.label,
        # Recorded so a number can always be traced back to exact weights.
        "model_name": args.model,
        "model_revision": args.revision,
        "prompt_format": args.prompt_format,
        "system_prompt": args.system_prompt,
        **diffusion_fields,
        **({
            "adapter": portable_artifact_path(str(args.adapter.resolve())),
            "adapter_sha256": file_sha256(args.adapter / "adapter_model.safetensors"),
        } if args.adapter is not None else {}),
        **({"image_root": portable_artifact_path(str(args.image_root.resolve()))}
           if args.image_root is not None else {}),
        "episode_dir": str(Path(args.rendered).resolve()),
        "rendered_manifest_id": manifest.manifest_id,
        "split_manifest_id": getattr(manifest, "source_episode_manifest_id", None),
        "episode_count": len(rows),
        "succeeded": len(rows),
        "tables_scored": len(per_table),
        "elapsed_seconds": round(time.time() - started, 1),
        "inference_batch_size": args.batch_size,
        **({"engine": "vllm", "vllm_version": _vllm_version(),
            "tensor_parallel_size": vllm_scorer.tensor_parallel_size}
           if vllm_scorer is not None else {}),
        **({"engine": "fork", "fork_versions": _fork_versions()} if engine == "fork" else {}),
        **(decoding.record() if not decoding.is_greedy else {}),
        **({"engine_rekey": engine_rekey(out)} if engine_rekey(out) else {}),
        **({"adapter_merged": True} if args.merge_adapter else {}),
        "predictions": rows,
        "degenerate_tables": [],
        **({"budget_reuse": reuse_record} if reused else {}),
    }
    write_json_atomic(out, payload)
    partial.unlink()
    # The same evaluation.json and aggregation/aggregation.json as a finetuned
    # cell, in <out stem>.aggregation/ (tabgym/benchmark/episode_aggregate.py).
    try:
        from tabgym.benchmark.episode_aggregate import aggregate_episode_file
        aggregate_episode_file(out)
    except Exception as error:  # the result file is complete; a backfill aggregates it later
        print(f"aggregation of {out.name} failed: {error!r}", flush=True)
    # An unparseable answer scores as a wrong prediction rather than dropping the
    # episode, so accuracy alone cannot tell a chance-level model from one that
    # never answered in the required format; option mass separates the two.
    classification = [r for r in rows if r["task_type"] == "classification"]
    option_mass = [r["option_mass"] for r in classification if r.get("option_mass") is not None]
    tracker.summary({
        "episodes": len(rows),
        "tables": len(per_table),
        "elapsed_seconds": payload["elapsed_seconds"],
        "classification_episodes": len(classification),
        "classification_accuracy": (
            sum(r["correct"] for r in classification) / len(classification)
            if classification else None
        ),
        "mean_option_mass": sum(option_mass) / len(option_mass) if option_mass else None,
        "output": str(out.resolve()),
    })
    tracker.finish()
    print(f"\n{args.label}: {len(rows)} episodes over {len(per_table)} tables -> {out}")
    return 0


def _vllm_version() -> str:
    import vllm

    return vllm.__version__


if __name__ == "__main__":
    raise SystemExit(main())
