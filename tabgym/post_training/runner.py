"""Idempotent execution of one SFT or GRPO stage from immutable artifacts."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, UTC
from dataclasses import replace

from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import time
from typing import Any
from collections.abc import Callable, Iterable

from tabgym.core import safe_stop
from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.benchmark import evaluate_rendered_examples
from tabgym.benchmark.reference_pool import (
    load_reference_pool, reference_metrics, require_current_baselines, verify_pool_against_corpus,
    with_rating_metrics,
)
from tabgym.core.paths import ARTIFACT_ROOT_TOKEN, artifact_root, identity_artifact_path
from tabgym.core.sliding_flex_attention import resolve_attn_implementation
from tabgym.post_training.distributed import (
    barrier, broadcast_object, is_main_process, resolve_gradient_accumulation, world_size,
)
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.length_groups import (
    check_epoch,
    check_long_ranks,
    length_grouped_blocks,
    length_grouped_order,
    milestone_block_ends,
    longest_first_order,
)
from tabgym.post_training.latent import curriculum_completion
from tabgym.post_training.milestone_callback import (
    RESUME_SAVE_STEPS_ENV,
    build_milestone_callback,
    build_resume_save_callback,
    build_safe_stop_callback,
)
from tabgym.post_training.run_claim import (
    RunClaim, RunOwnedElsewhere, build_run_claim_callback, run_owner,
)
from tabgym.post_training.schedule_free_callback import build_schedule_free_callback
from tabgym.post_training.optimizer_hyperparameters_callback import build_optimizer_hyperparameters_callback
from tabgym.post_training.wandb_upload import guard_wandb_model_upload
from tabgym.post_training.wsd_schedule import ANNEALED_DIR, WSD_S, build_annealed_callback
from tabgym.post_training.task_metric_callback import (
    build_task_metric_callback, evaluation_batch_kwargs, score_on_every_rank, to_trainer_metric_names,
)
from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_examples, load_rendered_manifest
from tabgym.post_training.records import to_hf_dataset, to_tokenized_sft_dataset
from tabgym.post_training.resources import ResourceUsage, describe_compute, tracking_tags
from tabgym.post_training.rewards import answer_reward, format_reward
from tabgym.post_training.trl_trainers import TRLTrainerFactory, apply_liger_layer_kernels, liger_layer_kernels


def _package_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for package in ("trl", "transformers", "peft", "accelerate", "vllm", "torch"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result


def load_tokenizer(config: TrainingJobConfig):
    from tabgym.prompting.tokenizer_loading import load_tokenizer as load_family_tokenizer

    return load_family_tokenizer(
        config.tokenizer_name_or_path or config.base_model_name_or_path,
        revision=config.model_revision,
    )


def _weight_dtype(runtime):
    """The dtype of the frozen base weights.

    With ``bf16`` on, the weights load in ``model_dtype``: bfloat16 by default,
    or float32 to keep the residual stream in float32 while autocast runs the
    matmuls in bfloat16. Gemma 4 needs float32 here: in pure bfloat16 its LoRA
    gradients change by up to 100x with the rounding of the attention kernel.
    With ``bf16`` off, the weights load in float32.
    """

    import torch

    if runtime is None or not runtime.bf16:
        return torch.float32
    return getattr(torch, getattr(runtime, "model_dtype", "bfloat16"))


def _load_base_model(config: TrainingJobConfig, runtime):
    """Load the base model at the pinned ``model_revision``.

    TRL loads a model that it gets as a name from the default branch and
    ignores the revision, so every family loads here. Qwen3.5, Gemma 4 and
    Ministral 3 use a multimodal ``*ForConditionalGeneration`` wrapper, also
    for text-only inputs, so they load through AutoModelForImageTextToText.
    Llama and OLMo load through AutoModelForCausalLM. ``runtime`` gives the
    weight dtype and the attention kernel; ``None`` gives the defaults.
    """

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    from tabgym.benchmark.job import uses_image_text_class

    auto_model = (
        AutoModelForImageTextToText
        if uses_image_text_class(config.base_model_name_or_path)
        else AutoModelForCausalLM
    )
    model = auto_model.from_pretrained(
        config.base_model_name_or_path,
        revision=config.model_revision,
        dtype=_weight_dtype(runtime),
        attn_implementation=resolve_attn_implementation(
            runtime.attn_implementation if runtime is not None else "sdpa"
        ),
        **_split_placement(),
    )
    model.config.use_cache = False
    _set_device_per_layer(model)
    return model


#: Per-GPU weight limits, for example "0:24GiB,1:64GiB". If this is set, one
#: process puts the layers of the model on these GPUs in order (device 0 gets
#: the embeddings and the first layers, the last device the output head). The
#: global batch, the data order and the schedule do not change, so the job
#: identity does not change. Use it when the model does not fit one card.
TRAIN_SPLIT_ENV = "TABGYM_TRAIN_SPLIT_MAX_MEMORY"


def _split_placement() -> dict[str, Any]:
    """The ``from_pretrained`` placement arguments of TRAIN_SPLIT_ENV, or none."""

    from tabgym.core.model_split import placement

    spec = os.environ.get(TRAIN_SPLIT_ENV, "").strip()
    if not spec:
        return {}
    if world_size() != 1:
        raise ValueError(f"{TRAIN_SPLIT_ENV} splits a model in one process; this run has {world_size()} processes")
    print(f"{TRAIN_SPLIT_ENV}={spec}: the model is split over two or more GPUs", flush=True)
    return placement(spec)


def _set_device_per_layer(model) -> None:
    """Make the GPU of each module of a split model the current CUDA device (``tabgym.core.model_split``)."""

    from tabgym.core.model_split import set_device_per_layer

    set_device_per_layer(model)


def load_sft_model(config: TrainingJobConfig):
    """The base model of a primary SFT stage, before the adapter is attached."""

    return _load_base_model(config, config.sft.runtime if config.sft else None)


def load_trainable_parent_adapter(config: TrainingJobConfig):
    """The base model with the frozen parent's adapter loaded trainable.

    An SFT continuation and a GRPO stage both load the parent; each reads
    the dtype and the attention kernel from its own stage runtime.
    """

    from peft import PeftModel

    model = _load_base_model(config, _runtime(config))
    return PeftModel.from_pretrained(model, config.parent_adapter_path, is_trainable=True)


_ROLLOUT_MODE_FOR_PARENT_STAGE = {"direct_sft": "direct", "reasoning_sft": "reasoning"}


def _same_artifact(recorded: str, adapter_path: Path) -> bool:
    """Whether a recorded adapter path names the declared adapter.

    stage_meta.json records the absolute path where the parent trained. Synced
    to another machine the adapter sits at the same artifact-root-relative
    path under a different mount, and that relative position is the identity
    (see tabgym.core.paths.identity_artifact_path); the prefix is the machine's.
    """

    if not recorded:
        return False
    if Path(recorded).resolve() == adapter_path.resolve():
        return True
    identity = identity_artifact_path(str(adapter_path))
    if identity is None or not identity.startswith(ARTIFACT_ROOT_TOKEN):
        return False
    relative = PurePosixPath(identity[len(ARTIFACT_ROOT_TOKEN):].lstrip("/"))
    recorded_parts = PurePosixPath(recorded.replace("\\", "/")).parts
    return bool(relative.parts) and recorded_parts[-len(relative.parts):] == relative.parts


def verify_parent_lineage(config: TrainingJobConfig) -> None:
    if config.parent_adapter_path is None:
        return
    adapter_path = Path(config.parent_adapter_path)
    # An annealed checkpoint (``<run>/annealed/checkpoint-N``, a WSD-S milestone
    # with the learning rate at zero) is a parent that its run names in its own
    # metadata. The run can be unfinished: the checkpoint is complete by itself.
    annealed = adapter_path.parent.name == "annealed" and config.stage != "grpo"
    metadata_path = (adapter_path.parent.parent if annealed else adapter_path.parent) / "stage_meta.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"SFT parent metadata is missing: {metadata_path}")
    metadata = read_json(metadata_path)
    if annealed:
        if not (adapter_path / CHECKPOINT_COMPLETE_FILE).exists():
            raise ValueError(f"the annealed parent checkpoint is incomplete: {adapter_path}")
    elif metadata.get("status") != "complete":
        raise ValueError("GRPO parent stage is not complete")
    # A parent written under the machine-bound identity, or migrated from it,
    # records that id too; either spelling names the same completed stage.
    parent_ids = {metadata.get("job_id"), metadata.get("legacy_job_id")}
    if config.parent_checkpoint_id not in parent_ids:
        raise ValueError("GRPO parent checkpoint identity mismatch")
    if not annealed and not _same_artifact(metadata.get("final_model_path", ""), adapter_path):
        raise ValueError("GRPO parent metadata points to a different adapter path")
    parent_stage = metadata.get("stage")
    if config.stage != "grpo":
        # An SFT continuation (direct or CoT) trains an SFT parent's adapter on
        # new tables. Its parent must itself be an SFT stage: continuing a GRPO
        # policy with SFT would be a different experiment.
        if parent_stage not in ("direct_sft", "reasoning_sft"):
            raise ValueError(
                f"SFT continuation parent must be an SFT stage, not {parent_stage!r}"
            )
        return
    # Each GRPO branch continues the parent of its own supervision branch. A
    # direct parent was trained to answer at `Answer:`; a CoT parent to reason at
    # `Reasoning:`. Crossing them is not a design cell, and nothing downstream
    # would object: the prompts render, the rewards parse, the run completes.
    expected_mode = _ROLLOUT_MODE_FOR_PARENT_STAGE.get(parent_stage)
    if expected_mode is None:
        raise ValueError(
            f"GRPO parent stage_meta declares stage {parent_stage!r}; a GRPO parent "
            f"must be one of {sorted(_ROLLOUT_MODE_FOR_PARENT_STAGE)}"
        )
    if config.grpo.rollout_mode != expected_mode:
        raise ValueError(
            f"GRPO rollout_mode {config.grpo.rollout_mode!r} does not continue a "
            f"{parent_stage} parent; that parent rolls out in {expected_mode!r} mode"
        )


#: The file that the HF Trainer writes last in a checkpoint.
CHECKPOINT_COMPLETE_FILE = "trainer_state.json"
_REPORTED_INCOMPLETE: set[str] = set()


def _readable_json(path: Path) -> bool:
    try:
        json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return True


def _last_checkpoint(output_dir: Path) -> str | None:
    """Return the newest complete ``checkpoint-<step>`` directory, or None.

    A job that stops during a save leaves a checkpoint with the adapter and
    no trainer state, and a full disk leaves an empty trainer state. The
    Trainer cannot resume from either. The function skips each such directory
    and logs it once.
    """

    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    steps = []
    for child in output_dir.iterdir():
        prefix, _, step = child.name.partition("-")
        if prefix == "checkpoint" and step.isdigit() and child.is_dir():
            steps.append((int(step), child))
    for _, checkpoint in sorted(steps, reverse=True):
        if _readable_json(checkpoint / CHECKPOINT_COMPLETE_FILE):
            return str(checkpoint)
        if str(checkpoint) not in _REPORTED_INCOMPLETE and is_main_process():
            _REPORTED_INCOMPLETE.add(str(checkpoint))
            print(
                f"Skip {checkpoint}: its {CHECKPOINT_COMPLETE_FILE} is missing "
                "or not valid JSON, so the save did not complete.",
                flush=True,
            )
    return None


def _resume_best_checkpoint_callback(output_dir: Path, branch_dir: Path | None = None):
    """Rebase a resumed Trainer state's best checkpoint into this run directory.

    Transformers persists an absolute ``best_model_checkpoint`` in
    ``trainer_state.json``. Copying/resuming a checkpoint in a new output
    directory otherwise makes ``load_best_model_at_end`` look in the old run,
    fail to load anything, and export the last in-memory weights under a stale
    best-checkpoint label.

    A branch (``branch_dir`` is the directory of its ``branch_checkpoint``)
    starts from another run's state. A best checkpoint of that parent run is
    not a checkpoint of the branch, so the callback clears it and the branch
    tracks its own best checkpoint.
    """

    try:
        from transformers import TrainerCallback
    except ImportError:  # pragma: no cover - training dependency
        return None

    # The parent run is matched by the name of its directory. Its recorded
    # path is from the machine that trained it, and a branch can start from
    # the parent's annealed copy, which is one level below the run directory.
    parent_run_names: set[str] = set()
    if branch_dir is not None:
        parent_run_names.add(branch_dir.name)
        if branch_dir.name == ANNEALED_DIR:
            parent_run_names.add(branch_dir.parent.name)

    class ResumeBestCheckpointCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            recorded = getattr(state, "best_model_checkpoint", None)
            if not recorded:
                return control
            recorded_path = Path(recorded)
            if recorded_path.parent.resolve() == output_dir.resolve() and recorded_path.is_dir():
                return control
            candidate = output_dir / recorded_path.name
            if not candidate.is_dir() and branch_dir is not None \
                    and recorded_path.parent.name in parent_run_names:
                print(f"Branch resume: drop the parent's best checkpoint {recorded}.", flush=True)
                state.best_model_checkpoint = None
                state.best_metric = None
                return control
            if not candidate.is_dir():
                raise FileNotFoundError(
                    "resumed trainer state selects a checkpoint that is absent "
                    f"from the active output directory: {recorded} (expected {candidate})"
                )
            state.best_model_checkpoint = str(candidate)
            return control

    return ResumeBestCheckpointCallback()


def _identity_matches(
    existing: dict[str, Any], identity: dict[str, Any], legacy_job_id: str | None = None
) -> bool:
    """Whether an output directory belongs to the job about to write into it.

    The manifests must match exactly: a stage trained on different data is a
    different stage however it is named. The job id may also be the one this
    recipe carried before artifact paths stopped being hashed verbatim, so a
    stage already running when that changed resumes rather than aborting.
    """

    for key, value in identity.items():
        if key == "job_id":
            continue
        if existing.get(key) != value:
            return False
    return existing.get("job_id") in {identity["job_id"], legacy_job_id}


#: Jobs that went into the Slurm queue before 2026-10-06 and rate against
#: pools of pre-e5 baselines. The pool enters job_id, so these jobs keep their
#: pool. Then they can resume and stay comparable with each other. Do not add
#: to this set.
PRE_E5_POOL_JOBS = frozenset({
    "training-b7d3b83d8fdc3b7e7514",  # qwen35_2b_scale_end_256k
    "training-930d5fd82215b430be9c",  # qwen35_4b_scale_end_256k
    "training-01622d402fcbcd9a803d",  # qwen35_27b_scale_end_256k
    "training-8e4116e65c3d1fbc4d50",  # qwen35_scale_end_256k_delta_mix
    "training-e0ab7d50c3d40679ea8a",  # qwen35_scale_end_512k_2epoch
    "training-89e72da0eaba1a908eae",  # qwen35_9b_lora32_scale_end_256k
})


def require_reference_pool(config: TrainingJobConfig) -> None:
    """Refuse to launch a reportable SFT job that rates no checkpoint.

    Every reportable SFT run, except a latent curriculum, logs its Elo against
    the frozen baselines beside the task metrics, so runs stay comparable on
    one scale whatever metric selects the checkpoint. The pool's fitted baselines must be on the current
    execution contract (e5 text embeddings). Called by the ``train`` command,
    not by the runner core, so a stage can still be driven programmatically
    without one.
    """

    if config.validation_reference_pool:
        if config.job_id not in PRE_E5_POOL_JOBS and config.legacy_job_id not in PRE_E5_POOL_JOBS:
            require_current_baselines(load_reference_pool(config.validation_reference_pool))
        return
    if config.sft is None or _runtime(config).smoke:
        return
    # A latent curriculum rates no checkpoint. Its result is the suite Elo
    # contrast against the parent, not a validation rating.
    if config.sft.latent_steps > 0:
        return
    raise ValueError(
        "a reportable SFT job needs validation_reference_pool so its checkpoints "
        "are rated against the frozen baselines; set smoke: true for a run that "
        "is not meant to be reported"
    )


def _runtime(config: TrainingJobConfig):
    return config.sft.runtime if config.sft is not None else config.grpo.runtime


def _run_display_name(config: TrainingJobConfig) -> str:
    """Readable W&B run label naming the corpus, scale, and method.

    The run id stays the content-addressed job_id so resume and lineage are
    unaffected; only the displayed name changes. A short job_id suffix keeps two
    runs of the same recipe distinguishable in the sidebar.
    """

    suffix = config.job_id.rsplit("-", 1)[-1][:8]
    if config.wandb.run_name:
        return f"{config.wandb.run_name}-{suffix}"
    parts = [
        part for part in Path(config.train_artifact_dir).parts
        if part not in {"rendered", "train", "validation", "/"}
    ]
    corpus = parts[-1] if parts else "corpus"
    return f"{corpus}-{config.stage}-{suffix}"


def _init_wandb(config: TrainingJobConfig, identity: dict[str, Any], compute=None):
    """Create the run before Trainer so lineage and custom metrics share one run."""

    runtime = _runtime(config)
    if "wandb" not in runtime.report_to:
        return None
    if config.wandb.mode == "disabled":
        os.environ["WANDB_MODE"] = "disabled"
        return None
    import wandb

    if world_size() == 1:
        # With more processes, run_training_job already turned the upload off.
        # TABGYM_WANDB_LOG_MODEL replaces the config value without a change of
        # job_id, for a run that must not upload its model to W&B.
        os.environ["WANDB_LOG_MODEL"] = os.environ.get("TABGYM_WANDB_LOG_MODEL", config.wandb.log_model)
    # W&B tombstones a deleted run id, so a retry may use another id without
    # touching the content-addressed job identity.
    wandb_run_id = os.environ.get("TABGYM_WANDB_RUN_ID", config.job_id)
    tracking_run = wandb.init(
        project=config.wandb.project,
        entity=config.wandb.entity,
        group=config.wandb.group,
        # Hardware is a run property rather than part of the recipe.
        tags=list(config.wandb.tags) + [config.stage, "lora"]
        + tracking_tags(compute or {}),
        name=_run_display_name(config),
        id=wandb_run_id,
        resume="allow",
        mode=config.wandb.mode,
        # A resumed run writes its console from line 0 of one output.log, over the
        # lines of the earlier session. Multipart logs keep each session in its own
        # files under logs/, and upload a part every 5 minutes.
        settings=wandb.Settings(console_multipart=True, console_chunk_max_seconds=300),
        config={
            "training_job": config.to_dict(),
            "lineage": identity,
            "compute": compute or {},
            "versions": _package_versions(),
        },
    )
    # Chart on the optimizer step rather than the Trainer's fractional epoch, so
    # runs are read in the same units as max_steps and checkpoints.
    tracking_run.define_metric("*", step_metric="train/global_step")
    return tracking_run


def _finite_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Replace non-finite floats with None so JSON and W&B summaries stay portable."""

    return {
        key: (None if isinstance(value, float) and not math.isfinite(value) else value)
        for key, value in metrics.items()
    }


def _tracked_reference(reference: dict[str, float]) -> dict[str, float]:
    """The reference lines under the ``eval_`` names the tracker charts use."""

    return to_trainer_metric_names(dict(reference))


def _record_reference(tracking_run: Any, pool: Any, reference: dict[str, float]) -> None:
    """Freeze the pool's identity and values on the run's config and summary."""

    payload = {
        "pool_id": pool.pool_id,
        "opponents": sorted(pool.opponents),
        "tables": len(pool.tables),
        **_tracked_reference(reference),
    }
    config = getattr(tracking_run, "config", None)
    if hasattr(config, "update"):
        config.update({"reference_pool": payload}, allow_val_change=True)
    summary = getattr(tracking_run, "summary", None)
    if summary is not None:
        for key, value in _tracked_reference(reference).items():
            summary[key] = value


def _elapsed_time_callback(tracking_run: Any) -> Any | None:
    """Build a callback that logs wall-clock elapsed time after each step."""

    if tracking_run is None:
        return None
    from transformers import TrainerCallback

    started = time.monotonic()

    class ElapsedTimeCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            tracking_run.log(
                {
                    "train/global_step": int(state.global_step),
                    "train/elapsed_seconds": time.monotonic() - started,
                },
            )
            return control

    return ElapsedTimeCallback()


def _metric_history(trainer: Any) -> list[dict[str, Any]]:
    """Return the trainer's JSON-safe metric history without model state."""

    history = getattr(getattr(trainer, "state", None), "log_history", ()) or ()
    return [_finite_metrics(dict(entry)) for entry in history]


def _metric_summary(history: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Summarize numeric trainer metrics for lightweight artifact validation."""

    values: dict[str, list[float]] = {}
    for entry in history:
        for key, value in entry.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.setdefault(key, []).append(float(value))
    return {
        key: {"first": series[0], "last": series[-1], "min": min(series), "max": max(series)}
        for key, series in sorted(values.items())
    }


def monitoring_examples(examples, max_tables):
    """The subset the in-training evaluation scores, or everything.

    Whole tables are kept rather than a sample of episodes. Per-table ROC AUC
    needs several episodes of one table to be defined, so thinning episodes
    uniformly would leave most tables unscoreable and the metric would move for
    reasons unrelated to the model. Selection is by sorted table ID, so every
    rung of a scale ladder monitors the identical tables. Classification-only
    runs count only tables with enough gold-label variation for ROC AUC.
    """

    if not max_tables or not examples:
        return examples
    tables = sorted({example.source_episode.table_id for example in examples})
    if len(tables) <= max_tables:
        return examples
    # A mixed run selects checkpoints on a balanced task metric, which the first
    # N table IDs could leave undefined by holding one task type only. Per-type
    # table lists are interleaved so max_tables >= 2 covers both.
    tables_by_type: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        tables_by_type[_task_type_name(example)].add(example.source_episode.table_id)
    by_type = {task_type: sorted(ids) for task_type, ids in tables_by_type.items()}

    # Classification-only checkpoints are selected by macro ROC AUC, which is
    # undefined for a table whose monitoring queries hold one class. Such tables
    # are skipped so the cap yields the requested number of scored tables. The
    # rule reads gold labels only, so it cannot favour a checkpoint.
    if set(by_type) == {"classification"}:
        targets_by_table: dict[str, set[str]] = {table_id: set() for table_id in tables}
        for example in examples:
            episode = example.source_episode
            targets_by_table[episode.table_id].add(str(episode.query_target))
        eligible = [
            table_id for table_id in tables
            if len(targets_by_table[table_id]) >= 2
        ]
        chosen = eligible[:max_tables]
        if len(chosen) < max_tables:
            chosen_set = set(chosen)
            chosen.extend(
                table_id for table_id in tables
                if table_id not in chosen_set
            )
            chosen = chosen[:max_tables]
        kept = set(chosen)
        return [e for e in examples if e.source_episode.table_id in kept]

    chosen: list[str] = []
    index = 0
    task_types = sorted(by_type)
    while len(chosen) < max_tables:
        added = False
        for task_type in task_types:
            candidates = by_type[task_type]
            if index < len(candidates):
                chosen.append(candidates[index])
                added = True
                if len(chosen) == max_tables:
                    break
        if not added:
            break
        index += 1
    kept = set(chosen)
    return [e for e in examples if e.source_episode.table_id in kept]


def select_task_types(examples, task_types):
    """Select immutable rendered examples by the job's declared task contract."""

    allowed = set(task_types)
    return [example for example in examples if _task_type_name(example) in allowed]


def _task_type_name(example) -> str:
    """The task type of a rendered example as a string (an enum or a plain name)."""

    declared = getattr(example.source_episode, "task_type", "unknown")
    return str(getattr(declared, "value", declared))


def _task_evaluation_kwargs(runtime) -> dict[str, int]:
    """Pass a batch size only when it differs from the evaluator's default."""

    return evaluation_batch_kwargs(int(getattr(runtime, "task_eval_batch_size", 1)))


def _build_callbacks(
    config, runtime, output_dir, tokenizer, monitoring, task_evaluator, tracking_run,
    reference: dict[str, float] | None = None, claim: RunClaim | None = None,
) -> list[Any]:
    """Build the callbacks shared by SFT and GRPO trainers.

    GRPO runs no trainer evaluation loop (see the GRPO branch), so its task
    metrics are scored when a checkpoint is saved instead.
    """

    branch_dir = Path(config.branch_checkpoint).parent if config.branch_checkpoint else None
    candidates = [
        build_task_metric_callback(
            examples=monitoring,
            tokenizer=tokenizer,
            evaluator=task_evaluator,
            tracking_run=tracking_run,
            finite=_finite_metrics,
            inference_batch_size=runtime.task_eval_batch_size,
            trigger="save" if config.stage == "grpo" else "evaluate",
            constants=reference,
        ),
        _resume_best_checkpoint_callback(output_dir, branch_dir=branch_dir) if config.resume else None,
        # A loaded optimizer state carries the parent's Adam moments; a branch
        # with new ones trains with the config's values.
        build_optimizer_hyperparameters_callback(runtime) if config.resume else None,
        _elapsed_time_callback(tracking_run),
        build_milestone_callback(runtime.milestone_steps or ()),
        build_annealed_callback(runtime),
        build_resume_save_callback(os.environ.get(RESUME_SAVE_STEPS_ENV)),
        build_run_claim_callback(claim) if claim is not None else None,
        # Every rank gets it: the all-reduce of the request needs all ranks.
        build_safe_stop_callback() if _supports_safe_stop(config) else None,
        # Last: it reads the should_save that the callbacks above set.
        build_schedule_free_callback(runtime.optim),
    ]
    return [callback for callback in candidates if callback is not None]


def _sft_records(config, examples, latent_stage: int | None = None) -> list:
    """The SFT record of each rendered example under the stage's supervision.

    With a ``latent_stage``, each record gets the completion and the latent
    step count of that curriculum stage.
    """

    record_of = _sft_record_maker(config, latent_stage)
    return [record_of(example) for example in examples]


def _sft_record_maker(config, latent_stage: int | None = None):
    """The function that makes the SFT record of one rendered example (``_sft_records``)."""

    supervision = "reasoning" if config.stage == "reasoning_sft" else "direct"
    support_loss_sizes = set(config.sft.support_loss_sizes)

    def sft_record(example):
        declared_k = len(example.source_episode.support_row_ids)
        include_support = config.sft.loss_mode == "all_answers" and (
            not support_loss_sizes or declared_k in support_loss_sizes
        )
        record = example.to_sft(
            supervision, supervise_support_answers=include_support
        )
        record = replace(record, answer_weighting=config.sft.answer_weighting)
        if latent_stage is None:
            return record
        steps, completion = curriculum_completion(example.reasoning_completion, latent_stage)
        return replace(record, completion=completion, latent_steps=steps, latent=True)

    return sft_record


def _pretokenizes(config, formatter) -> bool:
    """Whether the records are tokenized here, with an explicit label mask.

    The production path: every-row loss, a weighted answer loss and the chat
    format all need the mask. Only a query-only, token-mean, plain run lets
    TRL tokenize the prompt and completion itself.
    """

    return (
        config.sft.loss_mode == "all_answers"
        or config.sft.answer_weighting != "token_mean"
        or formatter.format == "chat"   # TRL's own tokenizer knows nothing about wrapping
    )


def _tokenize_scratch(cache: Path) -> Path:
    """An empty directory for the Arrow tables of the training set: ``train-parts`` of ``cache``.

    The parts are the training set of the cache (``_load_shared_datasets``), so
    the set is written once. A cache without its record is incomplete, and the
    next leg builds it again from an empty directory.
    """

    (cache / TOKENIZED_CACHE_RECORD).unlink(missing_ok=True)
    parts = cache / TRAIN_PARTS
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir(parents=True, exist_ok=True)
    return parts


def _pretokenized_datasets(config, train_records, eval_records, tokenizer, formatter, prepare=None,
                           *, cache: Path | None = None):
    """The datasets of the pretokenized path and the collator that pads them.

    With ``prepare``, ``train_records`` holds rendered examples, and the
    tokenization workers make their records with it. The training set goes
    into ``cache`` (default: the cache directory of the job in its run
    directory)."""

    from tabgym.post_training.trl_trainers import AnswerOnlyDataCollator

    drop = config.sft.drop_over_length
    # Answer distillation finds the teacher row of each training row by its
    # corpus index. The evaluation rows have no teacher rows.
    train_dataset = to_tokenized_sft_dataset(
        train_records, tokenizer, config.sft.max_length, formatter, drop_over_length=drop,
        with_corpus_index=config.sft.distillation is not None, scratch=_tokenize_scratch(cache or _job_token_cache(config)),
        prepare=prepare,
    )
    eval_dataset = (
        to_tokenized_sft_dataset(
            eval_records, tokenizer, config.sft.max_length, formatter, drop_over_length=drop,
        )
        if eval_records else None
    )
    return train_dataset, eval_dataset, AnswerOnlyDataCollator(tokenizer)


def _sft_datasets(
    config, train_examples, monitoring, tokenizer, dataset_builder, *,
    latent_stage: int | None = None, cache: Path | None = None,
):
    """Create SFT datasets and the explicit answer-mask collator when required.

    See ``_pretokenizes`` for the choice of path. The TRL-tokenized path
    returns no collator. The pretokenized path writes the training set into
    ``cache`` (see ``_pretokenized_datasets``).
    """

    from tabgym.prompting.prompt_format import build_prompt_formatter

    formatter = build_prompt_formatter(config.prompt_format, tokenizer, config.system_prompt)
    eval_records = _sft_records(config, monitoring, latent_stage) if monitoring else None
    if _pretokenizes(config, formatter) and dataset_builder is to_hf_dataset:
        # The tokenization workers make the training records (_pretokenized_datasets).
        return _pretokenized_datasets(config, train_examples, eval_records, tokenizer, formatter,
                                      prepare=_sft_record_maker(config, latent_stage), cache=cache)
    train_records = _sft_records(config, train_examples, latent_stage)
    if formatter.format == "chat" and dataset_builder is not to_hf_dataset:
        raise ValueError(
            "prompt_format 'chat' requires the pretokenized SFT path; a custom "
            "dataset_builder would tokenize without the chat wrapping"
        )
    if config.sft.drop_over_length:
        raise ValueError("drop_over_length needs the pretokenized SFT path")
    return (
        dataset_builder(train_records),
        dataset_builder(eval_records) if eval_records else None,
        None,
    )


#: The timeout of every collective. Rank 0 tokenizes the corpus and runs the
#: final task evaluation while the other ranks wait at a barrier, and the
#: default of 30 minutes is too short for these.
DISTRIBUTED_TIMEOUT = timedelta(hours=8)


def _start_process_group() -> None:
    """Start the process group of a torchrun launch before the first barrier.

    The Trainer resets the Accelerate state later and calls it again with its
    own timeout. Accelerate does not start a new process group when one
    already exists, so the process group of this call and its timeout stay.
    """

    if world_size() > 1 and "LOCAL_RANK" in os.environ:
        from accelerate import PartialState

        PartialState(timeout=DISTRIBUTED_TIMEOUT)


def _turn_off_wandb_model_upload(config: TrainingJobConfig) -> None:
    """Turn off the W&B model upload of the Trainer in a multi-process run.

    The WandbCallback of Transformers saves the model at the end of
    ``train()`` on rank 0 only. Under FSDP that save gathers the full state
    dict with a collective, so the other ranks hang. Every rank sets the
    variable before the Trainer exists, whatever ``wandb.log_model`` says.
    """

    if world_size() == 1:
        return
    os.environ["WANDB_LOG_MODEL"] = "false"
    if is_main_process():
        print(
            f"WANDB_LOG_MODEL=false: a run of {world_size()} processes uploads no "
            f"model to W&B (wandb.log_model is {config.wandb.log_model!r}).",
            flush=True,
        )


def _check_world_size(config: TrainingJobConfig) -> None:
    """Refuse a process count that the recipe cannot use."""

    world = world_size()
    if config.stage == "grpo" and world > 1:
        raise ValueError(f"GRPO runs in one process; WORLD_SIZE is {world}")
    runtime = _runtime(config)
    if runtime.global_batch_size > 1:
        if "WORLD_SIZE" not in os.environ:
            raise ValueError(
                "A global batch size above 1 needs a torchrun launch (TABGYM_NPROC)."
            )
        if world == 1:
            # FSDP on one rank resumes a checkpoint, and then the next save
            # fails in the gather of the full state dict.
            raise ValueError(
                "A global batch size above 1 needs at least 2 GPUs (TABGYM_NPROC >= 2); "
                f"sft.runtime.global_batch_size is {runtime.global_batch_size}, "
                "WORLD_SIZE is 1."
            )
        try:
            resolve_gradient_accumulation(runtime.global_batch_size, world)
        except ValueError as error:
            raise ValueError(
                f"WORLD_SIZE {world} does not divide sft.runtime.global_batch_size "
                f"{runtime.global_batch_size}"
            ) from error


WORLD_SIZE_RECORD = "world_size.json"


def _world_size_callback(global_batch_size: int) -> Any:
    """Build a callback that records the world size in each checkpoint.

    Rank 0 writes the record. A resume reads it and logs a change of world size.
    """

    from transformers import TrainerCallback

    class WorldSizeCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if is_main_process():
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                write_json_atomic(checkpoint / WORLD_SIZE_RECORD, {
                    "world_size": world_size(),
                    "global_batch_size": global_batch_size,
                })
            return control

    return WorldSizeCallback()


def _branch_checkpoint(config: TrainingJobConfig) -> str:
    """Return the branch checkpoint after a check of its step against the schedule.

    A WSD-S branch starts its schedule at ``wsd_start_step``. A checkpoint at
    another step starts the warmup at the wrong step. A branch with
    ``branch_keeps_schedule`` continues the parent's schedule from the step of
    its checkpoint.
    """

    branch = Path(config.branch_checkpoint)
    step = int(read_json(branch / "trainer_state.json")["global_step"])
    runtime = config.sft.runtime
    if config.branch_keeps_schedule:
        # The parent's schedule continues: the branch takes the step of the checkpoint.
        if not runtime.wsd_start_step <= step < runtime.max_steps:
            raise ValueError(
                f"{branch} is at step {step}, outside the schedule from step {runtime.wsd_start_step} "
                f"to {runtime.max_steps}"
            )
        return str(branch)
    if runtime.lr_scheduler_type == WSD_S and step != runtime.wsd_start_step:
        raise ValueError(
            f"{branch} is at step {step}, but the wsd_s schedule starts at step {runtime.wsd_start_step}"
        )
    return str(branch)


def _log_world_size_change(checkpoint: str | None) -> None:
    """Log a resume that runs under a different world size than its checkpoint."""

    if checkpoint is None or not is_main_process():
        return
    record_path = Path(checkpoint) / WORLD_SIZE_RECORD
    if not record_path.exists():
        return
    recorded = read_json(record_path).get("world_size")
    if recorded != world_size():
        print(
            f"Resume from {checkpoint}: the checkpoint has world size {recorded}, "
            f"this leg has world size {world_size()}. The global batch stays the same.",
            flush=True,
        )


#: The root directory of the shared tokenized caches, with environment
#: variables expanded when the job runs. The default is ``token-cache`` in the
#: artifact root. On Cluster, ``ops/tabgym_job.sh`` sets it to the project space.
TOKEN_CACHE_DIR_ENV = "TABGYM_TOKEN_CACHE_DIR"
#: Increase this number when the content of a tokenized cache changes for the same key.
TOKEN_CACHE_VERSION = 1


def token_cache_key(config: TrainingJobConfig) -> dict[str, Any]:
    """The fields of a job that decide the content of its tokenized datasets.

    The optimizer, the schedule, the adapter, the seed and the step order
    (``group_by_length``, ``group_by_length_in_blocks``) are not in the key.
    The runner applies the step order with ``select`` on the cached datasets.
    So all runs on one corpus with one tokenizer and one length cap share a cache.
    """

    sft = config.sft
    runtime = _runtime(config)
    return {
        "version": TOKEN_CACHE_VERSION,
        "stage": config.stage,
        "train_artifact_dir": identity_artifact_path(config.train_artifact_dir),
        "eval_artifact_dir": identity_artifact_path(config.eval_artifact_dir),
        "task_types": list(config.task_types),
        "task_eval_max_tables": getattr(runtime, "task_eval_max_tables", None),
        "base_model": config.base_model_name_or_path,
        "tokenizer": config.tokenizer_name_or_path,
        "model_revision": config.model_revision,
        "prompt_format": config.prompt_format,
        "system_prompt": None if config.prompt_format == "plain" else config.system_prompt,
        "max_length": sft.max_length,
        "drop_over_length": sft.drop_over_length,
        "packing": sft.packing,
        "loss_mode": sft.loss_mode,
        "support_loss_sizes": list(sft.support_loss_sizes),
        "answer_weighting": sft.answer_weighting,
        "latent_steps": sft.latent_steps,
        "corpus_index": sft.distillation is not None,
    }


def token_cache_id(config: TrainingJobConfig) -> str:
    """The name of the shared tokenized cache of a job: a hash of ``token_cache_key``."""

    import hashlib

    payload = json.dumps(token_cache_key(config), sort_keys=True).encode()
    return "tokens-" + hashlib.sha256(payload).hexdigest()[:20]


def _job_token_cache(config: TrainingJobConfig) -> Path:
    """The tokenized cache of one job in its run directory (before the shared caches)."""

    return Path(config.output_dir) / f".tokenized-{config.job_id}"


def _shared_token_cache(config: TrainingJobConfig) -> Path:
    """The shared tokenized cache of a job, in ``TABGYM_TOKEN_CACHE_DIR``."""

    base = os.environ.get(TOKEN_CACHE_DIR_ENV, "").strip()
    root = Path(os.path.expandvars(base)) if base else artifact_root() / "token-cache"
    return root / token_cache_id(config)


def _tokenized_cache(config: TrainingJobConfig) -> Path:
    """The tokenized datasets of a run, kept across its legs and shared by runs.

    A complete cache in the run directory, from a leg before the shared caches,
    comes first. Otherwise the cache is the shared cache of
    ``token_cache_key``, so a leg of the same job, or another job on the same
    corpus with the same tokenizer and length cap, reads it instead of
    tokenizing again. A run does not remove a shared cache when it completes.
    """

    legacy = _job_token_cache(config)
    if (legacy / TOKENIZED_CACHE_RECORD).exists():
        return legacy
    return _shared_token_cache(config)


def _token_cache_build_dir(cache: Path) -> Path:
    """The directory where this process builds ``cache``, before ``_publish_token_cache``."""

    return cache.with_name(f"{cache.name}.build-{socket.gethostname()}-{os.getpid()}")


def _publish_token_cache(build: Path, cache: Path) -> None:
    """Rename a complete build to ``cache``.

    If another job published a complete cache first, the build is removed and
    the other cache stays. An incomplete cache, from a crash, is replaced.
    """

    try:
        build.rename(cache)
        return
    except OSError:
        pass
    if (cache / TOKENIZED_CACHE_RECORD).exists():
        shutil.rmtree(build, ignore_errors=True)
        return
    shutil.rmtree(cache, ignore_errors=True)
    build.rename(cache)


#: Written last, so a cache that a crash cut short has no record and is rebuilt.
TOKENIZED_CACHE_RECORD = "complete.json"
#: The directory of the training set of a cache, as the Arrow tables that the tokenization wrote.
TRAIN_PARTS = "train-parts"


def tokenized_cache_record(config: TrainingJobConfig) -> dict[str, Any] | None:
    """The record of a complete tokenized cache, or None."""

    path = _tokenized_cache(config) / TOKENIZED_CACHE_RECORD
    return read_json(path) if path.exists() else None


def _save_shared_datasets(cache: Path, train, evaluation, collator, *, train_count: int,
                          key: dict[str, Any] | None = None) -> None:
    """Write the datasets where the other ranks and the later legs read them.

    A training set that the tokenization wrote to ``train-parts`` is in place
    already; the record names its parts. Another training set is saved as
    ``train``."""

    parts = sorted(path.name for path in (cache / TRAIN_PARTS).glob("part-*")) if (cache / TRAIN_PARTS).is_dir() else []
    for name in ("train", "eval", "collator.json", TOKENIZED_CACHE_RECORD):
        target = cache / name
        shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink(missing_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if not parts:
        shutil.rmtree(cache / TRAIN_PARTS, ignore_errors=True)
        train.save_to_disk(str(cache / "train"))
    if evaluation is not None:
        evaluation.save_to_disk(str(cache / "eval"))
    # The other ranks build the same collator from this record.
    write_json_atomic(cache / "collator.json", {"answer_only": collator is not None})
    write_json_atomic(cache / TOKENIZED_CACHE_RECORD, {
        "train_count": train_count, **({"train_parts": parts} if parts else {}),
        **({"key": key} if key is not None else {}),
    })


def _load_shared_datasets(cache: Path, tokenizer):
    """Read the cached datasets, memory-mapped, or return None without a complete cache."""

    if not (cache / TOKENIZED_CACHE_RECORD).exists():
        return None
    from datasets import concatenate_datasets, load_from_disk

    parts = read_json(cache / TOKENIZED_CACHE_RECORD).get("train_parts")
    if parts:
        tables = [load_from_disk(str(cache / TRAIN_PARTS / name)) for name in parts]
        train = tables[0] if len(tables) == 1 else concatenate_datasets(tables)
    else:
        train = load_from_disk(str(cache / "train"))
    evaluation = load_from_disk(str(cache / "eval")) if (cache / "eval").exists() else None
    collator = None
    if read_json(cache / "collator.json")["answer_only"]:
        from tabgym.post_training.trl_trainers import AnswerOnlyDataCollator

        collator = AnswerOnlyDataCollator(tokenizer)
    return train, evaluation, collator


def _shared_sft_datasets(config, train_examples, monitoring, tokenizer, dataset_builder):
    """Build the SFT datasets once on rank 0 and share them with the other ranks.

    In one process, this is ``_sft_datasets``. With more processes, rank 0
    writes a dataset that has ``save_to_disk`` to the tokenized cache, and the
    other ranks read it after the barrier. A rank that finds no cache builds
    the datasets itself. Rank 0 builds the cache in a directory of its own and
    renames it at the end (``_publish_token_cache``), so two jobs that build
    the same shared cache at the same time do not write into one directory.
    """

    cache = _tokenized_cache(config)
    cached = _load_shared_datasets(cache, tokenizer)
    if cached is not None:
        if is_main_process():
            print(f"tokenized datasets read from {cache}", flush=True)
        return cached
    if train_examples is None:
        raise RuntimeError(f"the tokenized cache {cache} is incomplete and the corpus was not loaded")
    if world_size() == 1 or is_main_process():
        build = _token_cache_build_dir(cache)
        datasets = _sft_datasets(config, train_examples, monitoring, tokenizer, dataset_builder,
                                 cache=build)
        if hasattr(datasets[0], "save_to_disk"):
            _save_shared_datasets(build, *datasets, train_count=len(train_examples),
                                  key=token_cache_key(config))
            _publish_token_cache(build, cache)
            print(f"tokenized datasets written to {cache}", flush=True)
            # The memory-mapped copy replaces the one built in RAM.
            datasets = _load_shared_datasets(cache, tokenizer)
        if world_size() > 1:
            barrier()
        return datasets
    barrier()
    shared = _load_shared_datasets(cache, tokenizer)
    if shared is not None:
        return shared
    return _sft_datasets(config, train_examples, monitoring, tokenizer, dataset_builder)


def _token_lengths(dataset) -> list[int]:
    """Return the token count of each row of the ``input_ids`` column."""

    if hasattr(dataset, "with_format"):
        # Arrow reads the list lengths without a copy of 2.5e9 token ids.
        import pyarrow.compute as pc

        return pc.list_value_length(dataset.with_format("arrow")["input_ids"]).to_pylist()
    return [len(ids) for ids in dataset["input_ids"]]


def _group_by_length(dataset, group_size: int, seed: int):
    """Return the dataset in the length-grouped epoch order."""

    return dataset.select(length_grouped_order(_token_lengths(dataset), group_size, seed))


def _group_by_length_in_blocks(dataset, runtime):
    """Return the dataset with length-grouped steps inside each block between two checkpoints."""

    lengths = _token_lengths(dataset)
    ends = milestone_block_ends(
        len(lengths), runtime.global_batch_size,
        (*runtime.wsd_milestones, *runtime.milestone_steps), runtime.wsd_start_step,
    )
    if is_main_process():
        print(f"group_by_length_in_blocks: {len(ends)} blocks, ends {ends}", flush=True)
    return dataset.select(length_grouped_blocks(lengths, runtime.global_batch_size, runtime.seed, ends))


#: Number of ranks, from rank 0, that have the memory for a long example, and the token count
#: above which an example is long (for example "1" and "68608"). If both are set, each step
#: gives its longest examples to the first ranks, and the run refuses a step with more long
#: examples than such ranks. The examples of each step do not change, so the gradients and
#: the job identity do not change. Use it when rank 0 has a larger card than the other
#: ranks, or a model that is split over more cards.
LONG_RANKS_ENV = "TABGYM_TRAIN_LONG_RANKS"
LONG_TOKENS_ENV = "TABGYM_TRAIN_LONG_TOKENS"


def _long_examples_to_first_ranks(dataset):
    """Return the dataset with the longest example of each step first (LONG_RANKS_ENV)."""

    ranks, tokens = os.environ.get(LONG_RANKS_ENV, "").strip(), os.environ.get(LONG_TOKENS_ENV, "").strip()
    if not ranks and not tokens:
        return dataset
    if not ranks or not tokens:
        raise ValueError(f"set {LONG_RANKS_ENV} and {LONG_TOKENS_ENV} together")
    world = world_size()
    if world < 2:
        raise ValueError(f"{LONG_RANKS_ENV} needs a run of two or more processes")
    lengths = _token_lengths(dataset)
    order = longest_first_order(lengths, world)
    check_long_ranks([lengths[i] for i in order], world, int(ranks), int(tokens))
    if is_main_process():
        long = sum(length > int(tokens) for length in lengths)
        print(f"{LONG_RANKS_ENV}={ranks}: {long} of {len(lengths)} examples are above {tokens} tokens; "
              f"the first {ranks} rank(s) of each step read them", flush=True)
    return dataset.select(order)


@contextmanager
def _on_local_gpu(model):
    """Move a CPU model to the GPU of this rank for the time of the context.

    Only a multi-process run needs this. Under FSDP the Trainer does not move
    the model before ``train`` wraps it, so the step-0 evaluation finds the
    model on the CPU. One process and DDP keep the device of the Trainer.
    """

    import torch

    parameter = next(model.parameters(), None) if hasattr(model, "parameters") else None
    if (
        world_size() == 1 or parameter is None or parameter.device.type != "cpu"
        or not torch.cuda.is_available()
    ):
        yield model
        return
    model.to(torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))))
    try:
        yield model
    finally:
        model.to(torch.device("cpu"))
        torch.cuda.empty_cache()


def _to_training_device(model: Any) -> Any:
    """Move a model to the GPU when one is available, and return it.

    The latent path scores the step-0 task evaluation before it builds the
    first trainer. No trainer moved the model at that time, so the parent
    stays on the CPU and the fla kernels refuse CPU tensors.
    """

    import torch

    if torch.cuda.is_available():
        model.to(torch.device("cuda"))
    return model


def _supports_safe_stop(config: TrainingJobConfig) -> bool:
    """Give False for a latent curriculum.

    The curriculum starts the next stage when a trainer returns, so a stage
    that stopped on request would count as complete.
    """

    return not (
        config.stage in ("direct_sft", "reasoning_sft") and config.sft.latent_steps > 0
    )


def _check_claim(claim: RunClaim | None) -> None:
    """Stop every rank if rank 0 lost the run claim. Every rank must call it."""

    lost = broadcast_object(None if claim is None else claim.lost)
    if lost:
        raise RunOwnedElsewhere(lost)


def _take_claim(output_dir: Path, main: bool) -> RunClaim | None:
    """Take the output directory on rank 0, or stop every rank.

    Rank 0 takes the output directory before any rank reads stage_meta.json,
    so a second copy of the run (a Slurm requeue after a move) writes nothing.
    The other ranks do not touch the claim; a refusal stops every rank.
    """

    claim = RunClaim(output_dir, run_owner()) if main else None
    refusal = None
    if claim is not None:
        try:
            claim.acquire()
        except RunOwnedElsewhere as error:
            refusal = str(error)
    refusal = broadcast_object(refusal)
    if refusal:
        raise RunOwnedElsewhere(refusal)
    if claim is not None:
        claim.start_heartbeat()
    return claim


def _load_examples(config: TrainingJobConfig, train_manifest, eval_manifest,
                   *, cached_train_count: int | None = None):
    """The rendered examples of the job's task types, train and evaluation.

    With ``cached_train_count``, the training corpus is not read: a complete
    tokenized cache holds its rows, and the count stands in for the examples
    in the checks. The first element is then that count.
    """

    if cached_train_count is not None:
        train_examples = cached_train_count
    else:
        train_examples = select_task_types(
            load_rendered_examples(config.train_artifact_dir, train_manifest),
            config.task_types,
        )
    eval_examples = (
        select_task_types(
            load_rendered_examples(config.eval_artifact_dir, eval_manifest),
            config.task_types,
        )
        if config.eval_artifact_dir and eval_manifest else None
    )
    if not train_examples:
        raise ValueError(f"training artifact has no examples for task types {config.task_types}")
    train_count = train_examples if isinstance(train_examples, int) else len(train_examples)
    runtime = _runtime(config)
    if runtime.global_batch_size > 1:
        check_epoch(train_count, runtime.global_batch_size, runtime.max_steps, runtime.num_train_epochs)
    if config.stage == "reasoning_sft" and cached_train_count is None:
        missing = [example.source_episode.episode_id for example in train_examples if example.reasoning_completion is None]
        if missing:
            raise ValueError(f"reasoning SFT artifact is missing {len(missing)} frozen traces")
    return train_examples, eval_examples


def open_teacher_store(config: TrainingJobConfig):
    """Open the teacher store of an answer distillation job."""

    from tabgym.core.paths import resolve_artifact_path
    from tabgym.post_training.teacher_logprobs import TeacherStore

    return TeacherStore.open(Path(resolve_artifact_path(config.sft.distillation.teacher_logprobs_dir)))


def check_teacher_coverage(
    config: TrainingJobConfig, store, start_step: int, *, train_count: int | None = None,
) -> int:
    """Refuse a leg that reads a corpus index with no teacher row.

    The leg starts at ``start_step`` and ends at the next WSD-S milestone, or
    at ``max_steps`` if no milestone comes after ``start_step``. With one
    episode per step in corpus order, step s reads corpus index s. The
    function also compares the store manifest with the job, the supervision
    fields included, and refuses group_by_length. If
    ``train_count`` is set, it must be the episode count of the corpus: the
    teacher store counts the raw corpus position. It returns the end step of
    the leg.
    """

    from tabgym.post_training.teacher_logprobs import check_manifest

    runtime = config.sft.runtime
    episodes_per_step = (
        runtime.global_batch_size if runtime.global_batch_size > 1
        else runtime.per_device_train_batch_size * runtime.gradient_accumulation_steps * world_size()
    )
    if episodes_per_step != 1:
        raise ValueError(
            f"answer distillation needs one episode per step; this job reads {episodes_per_step} "
            "(per_device_train_batch_size * gradient_accumulation_steps * world size)"
        )
    if not runtime.corpus_order:
        raise ValueError("answer distillation needs corpus_order, so that step s reads corpus index s")
    if runtime.group_by_length or runtime.group_by_length_in_blocks:
        raise ValueError("answer distillation refuses group_by_length: it changes the order of the rows")
    # The teacher stage writes the contract of the corpus manifest, which is
    # the contract of each example in the corpus.
    manifest = load_rendered_manifest(config.train_artifact_dir)
    if train_count is not None and train_count != manifest.example_count:
        raise ValueError(
            f"answer distillation needs the whole corpus: the job selects {train_count} of the "
            f"{manifest.example_count} episodes, so the corpus index of a row is not its "
            "index in the teacher store"
        )
    check_manifest(
        store,
        teacher_job_id=config.sft.distillation.teacher_job_id,
        corpus_manifest_id=manifest.manifest_id,
        rendering_contract_id=manifest.rendering_contract_id,
        prompt_format=config.prompt_format,
        max_length=config.sft.max_length,
        supervision={
            "answer_weighting": config.sft.answer_weighting,
            "loss_mode": config.sft.loss_mode,
            "support_loss_sizes": list(config.sft.support_loss_sizes),
            "system_prompt": config.system_prompt,
        },
    )
    later = [milestone for milestone in runtime.wsd_milestones if milestone > start_step]
    required_end = later[0] if later else runtime.max_steps
    store.require(start_step, required_end)
    return required_end


def _checkpoint_step(checkpoint: str | None) -> int:
    """The global step of a checkpoint, or 0 without one."""

    if checkpoint is None:
        return 0
    return int(read_json(Path(checkpoint) / "trainer_state.json")["global_step"])


def _build_sft_trainer(
    config, train_examples, monitoring, tokenizer, callbacks, *,
    factory_builder, parent_loader, sft_model_loader, dataset_builder,
    teacher_store=None,
):
    """Build the SFT trainer of a primary stage or a continuation.

    With ``teacher_store``, the collator adds the teacher rows to each
    training batch, and the loss gets the distillation term.
    """

    runtime = config.sft.runtime
    train_dataset, eval_dataset, data_collator = _shared_sft_datasets(
        config, train_examples, monitoring, tokenizer, dataset_builder
    )
    distillation: dict[str, Any] = {}
    if teacher_store is not None:
        from tabgym.post_training.trl_trainers import DistillingCollator

        if data_collator is None:
            raise ValueError("answer distillation needs the pretokenized SFT path")
        # The cached datasets come back with a plain collator. This one
        # replaces it on every path.
        data_collator = DistillingCollator(tokenizer, teacher_store)
        block = config.sft.distillation
        distillation = {"distillation": (block.alpha, block.temperature)}
    grouping: dict[str, Any] = {}
    if runtime.group_by_length:
        # Each optimizer step reads one group of similar lengths. The
        # trainer reads the dataset in this order (see build_sft).
        train_dataset = _group_by_length(train_dataset, runtime.global_batch_size, runtime.seed)
        grouping = {"grouped": True}
    elif runtime.corpus_order:
        # The trainer reads the corpus order (see build_sft).
        if runtime.group_by_length_in_blocks:
            train_dataset = _group_by_length_in_blocks(train_dataset, runtime)
        grouping = {"grouped": True}
    if grouping:
        train_dataset = _long_examples_to_first_ranks(train_dataset)
    # A continuation loads the frozen parent's adapter trainable, the way
    # GRPO does; a primary stage attaches a new adapter to the base.
    continuing = config.parent_adapter_path is not None
    # A full finetune trains the base weights and gets no adapter.
    factory = factory_builder(config.adapter, create_adapter=not continuing and not config.full_finetune)
    model = parent_loader(config) if continuing else sft_model_loader(config)
    if liger_layer_kernels(runtime):
        model = apply_liger_layer_kernels(model)
    return factory.build_sft(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config.sft,
        callbacks=callbacks,
        data_collator=data_collator,
        **grouping,
        **distillation,
    )


def _build_grpo_trainer(config, train_examples, tokenizer, callbacks, *,
                        factory_builder, parent_loader, dataset_builder):
    """Build the GRPO trainer on the frozen parent's adapter."""

    train_records = [example.to_grpo(config.grpo.rollout_mode) for example in train_examples]
    factory = factory_builder(config.adapter, create_adapter=False)
    # No eval dataset: TRL's GRPO evaluation generates every eval prompt
    # through vLLM, which cost more than the training between
    # evaluations and crashed the interpreter in a C extension. The
    # task-metric callback scores each saved checkpoint instead.
    return factory.build_grpo(
        model=parent_loader(config),
        processing_class=tokenizer,
        train_dataset=dataset_builder(train_records),
        eval_dataset=None,
        reward_funcs=[answer_reward, format_reward],
        config=config.grpo,
        callbacks=callbacks,
    )


def _score_step_zero(model, tokenizer, monitoring, task_evaluator, task_evaluation_kwargs,
                     tracking_run, reference, main: bool) -> dict[str, Any]:
    """Score the untrained adapter on the monitoring subset and log it at step 0.

    Scored on the same monitoring subset as every later evaluation, so the
    step-0 point sits on the curve's own scale; a full-set baseline beside
    capped checkpoints would compare different tables. The Trainer wraps the
    model in train(), so at step 0 the model is not sharded and a forward
    pass has no collective. Only rank 0 scores, and the other ranks get its
    metrics.
    """

    def score(model):
        with _on_local_gpu(model):
            return task_evaluator(model, tokenizer, monitoring, **task_evaluation_kwargs)[0]

    raw_baseline = broadcast_object(score(model) if main else None) or {}
    baseline_task_metrics = _finite_metrics({
        key.replace("evaluation/", "baseline/", 1): value
        for key, value in raw_baseline.items()
    })
    # Also under the trainer's eval_ names, so eval_rating_elo and the
    # task metrics start at step 0 on the same W&B panels as the checkpoints.
    step_zero = _finite_metrics({
        key.replace("evaluation/", "eval_", 1): value
        for key, value in raw_baseline.items()
    })
    if tracking_run is not None:
        tracking_run.log({**_tracked_reference(reference), **baseline_task_metrics, **step_zero}, step=0)
    return baseline_task_metrics


def _last_evaluation_row(trainer) -> dict[str, Any]:
    """The trainer's evaluation metrics at its final step, or {} if it did not evaluate there."""

    state = getattr(trainer, "state", None)
    history = getattr(state, "log_history", None) or []
    step = getattr(state, "global_step", None)
    for row in reversed(history):
        if row.get("step") == step and any(key.startswith("eval_") for key in row):
            return {key: value for key, value in row.items() if key.startswith("eval_")}
    return {}


def _last_task_scoring(trainer, callbacks) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The task metrics and predictions that the callback scored on the exported weights.

    They stand in for the final scoring only when the model that the trainer
    exports is the one that the callback scored last: the final step, unless
    load_best_model_at_end put another checkpoint in its place.
    """

    state = getattr(trainer, "state", None)
    step = getattr(state, "global_step", None)
    best = getattr(state, "best_model_checkpoint", None)
    if best and not str(best).rstrip("/").endswith(f"checkpoint-{step}"):
        return None
    for callback in callbacks:
        last = getattr(callback, "last_scoring", None)
        if last is not None and last[0] == step:
            return last[1], last[2]
    return None


def _score_final(config, final_model, tokenizer, eval_examples, monitoring, task_evaluator,
                 task_evaluation_kwargs, tracking_run, reference, output_dir: Path, main: bool,
                 last_scored=None):
    """Score the final model on the evaluation corpus and write the predictions.

    ``last_scored`` is the callback's scoring of these same weights at the last
    step; when it covers the same examples, the final scoring reads it instead
    of a third pass over the corpus.
    """

    # A smoke run cannot be reported, so it reuses the monitoring subset
    # to stay short; every reportable run evaluates the full corpus.
    final_task_examples = monitoring if _runtime(config).smoke else eval_examples
    kept: dict[str, Any] = {}

    def score(model):
        metrics, kept["predictions"] = task_evaluator(
            model, tokenizer, final_task_examples, **task_evaluation_kwargs,
        )
        return metrics

    if last_scored is not None and final_task_examples is monitoring:
        task_metrics, kept["predictions"] = _finite_metrics(last_scored[0]), last_scored[1]
        if main:
            print("final task evaluation: the last step scored these weights on the same examples",
                  flush=True)
    else:
        # Every rank scores; only rank 0 writes the predictions.
        task_metrics = _finite_metrics(score_on_every_rank(final_model, score) or {})
    if main:
        write_json_atomic(output_dir / "evaluation_predictions.json", {
            "job_id": config.job_id,
            "scope": "monitoring" if _runtime(config).smoke else "full",
            "example_count": len(final_task_examples),
            "metrics": task_metrics,
            "predictions": kept.get("predictions", []),
        })
        if tracking_run is not None:
            tracking_run.log({**_tracked_reference(reference), **task_metrics})
            for key, value in task_metrics.items():
                tracking_run.summary[key] = value
    return task_metrics


def _write_moved_record(metadata_path: Path, running: dict[str, Any], trainer, usage,
                        checkpoint: str | None) -> None:
    """Record a run that stopped on request, so the next owner resumes it.

    Not complete: the next start resumes from the checkpoint of this step,
    as it resumes a running run.
    """

    write_json_atomic(metadata_path, {
        **running,
        "status": "moved",
        "moved_at": datetime.now(UTC).isoformat(),
        "stopped_at_step": int(getattr(trainer.state, "global_step", 0) or 0),
        "resources": usage.snapshot(),
        "resumed_from": checkpoint,
    })


def _write_failed_record(metadata_path: Path, running: dict[str, Any], error: BaseException) -> None:
    """Record a crash, so a dead run never reads as alive on disk."""

    write_json_atomic(metadata_path, {
        **running,
        "status": "failed",
        "failed_at": datetime.now(UTC).isoformat(),
        "failure": {"type": type(error).__name__, "message": str(error)[:2000]},
    })


def run_training_job(
    config: TrainingJobConfig,
    *,
    factory_builder: Callable[..., Any] = TRLTrainerFactory,
    tokenizer_loader: Callable[[TrainingJobConfig], Any] = load_tokenizer,
    parent_loader: Callable[[TrainingJobConfig], Any] = load_trainable_parent_adapter,
    dataset_builder: Callable[[Iterable[Any]], Any] = to_hf_dataset,
    sft_model_loader: Callable[[TrainingJobConfig], Any] = load_sft_model,
    task_evaluator: Callable[..., Any] = evaluate_rendered_examples,
    tracking_initializer: Callable[..., Any] = _init_wandb,
) -> dict[str, Any]:
    config.validate()
    _check_world_size(config)
    verify_parent_lineage(config)
    _start_process_group()
    _turn_off_wandb_model_upload(config)
    main = is_main_process()
    runtime = _runtime(config)
    global_batch_size = runtime.global_batch_size
    output_dir = Path(config.output_dir)
    metadata_path = output_dir / "stage_meta.json"
    train_manifest = load_rendered_manifest(config.train_artifact_dir)
    eval_manifest = (
        load_rendered_manifest(config.eval_artifact_dir) if config.eval_artifact_dir else None
    )
    identity = {
        "job_id": config.job_id,
        "train_manifest_id": train_manifest.manifest_id,
        "eval_manifest_id": None if eval_manifest is None else eval_manifest.manifest_id,
    }
    pool = None
    if config.validation_reference_pool:
        pool = load_reference_pool(config.validation_reference_pool)
        if config.selects_on_rating:
            # The pool decides which checkpoint is exported, so resuming into
            # a directory rated against another pool is an identity change.
            identity["reference_pool_id"] = pool.pool_id
    legacy_job_id = config.legacy_job_id
    if legacy_job_id == identity["job_id"]:
        legacy_job_id = None

    claim = _take_claim(output_dir, main)
    if _supports_safe_stop(config):
        # A signal or the request file now only sets a flag. The run saves and
        # stops at the next step end, and exits SAFE_STOP_EXIT.
        safe_stop.install(output_dir / safe_stop.SAFE_STOP_FILE)

    # Every rank reads the same file, so all ranks return here or none does.
    existing: dict[str, Any] = {}
    if metadata_path.exists():
        existing = read_json(metadata_path)
        if not _identity_matches(existing, identity, legacy_job_id):
            raise FileExistsError(f"incompatible training stage already exists at {output_dir}")
        if existing.get("status") == "complete":
            if claim is not None:
                claim.release()
            return existing
    # No rank writes stage_meta.json before every rank has read it.
    barrier()

    # A complete tokenized cache of an earlier leg holds the training rows,
    # so this leg reads neither the corpus nor the tokenizer output again.
    cache_record = (
        tokenized_cache_record(config)
        if config.stage in ("direct_sft", "reasoning_sft") and config.sft.latent_steps == 0 else None
    )
    train_examples, eval_examples = _load_examples(
        config, train_manifest, eval_manifest,
        cached_train_count=None if cache_record is None else int(cache_record["train_count"]),
    )
    train_count = train_examples if isinstance(train_examples, int) else len(train_examples)
    if isinstance(train_examples, int):
        train_examples = None
    reference: dict[str, float] = {}
    tokenizer = tokenizer_loader(config)
    from functools import partial

    from tabgym.prompting.prompt_format import build_prompt_formatter

    formatter = build_prompt_formatter(config.prompt_format, tokenizer, config.system_prompt)
    task_evaluator = partial(task_evaluator, formatter=formatter)
    readout = getattr(_runtime(config), "task_eval_regression_decoding", "greedy")
    if readout != "greedy":
        from tabgym.benchmark.regression_decoding import RegressionDecoding

        task_evaluator = partial(task_evaluator, regression_decoding=RegressionDecoding(readout))
    if pool is not None:
        # Verified before any GPU work: a pool scored on other episodes would
        # rate the checkpoint on games it never played.
        verify_pool_against_corpus(pool, eval_manifest, eval_examples or ())
        task_evaluator = with_rating_metrics(task_evaluator, pool)
        # The opponents' frozen Elo and protocol means, logged as flat lines
        # in every evaluation row so the tracker shows the checkpoint against
        # the baselines it is rated on.
        reference = reference_metrics(pool, pool.scope_for(config.task_types))

    if main:
        output_dir.mkdir(parents=True, exist_ok=True)
    compute = describe_compute()
    usage = ResourceUsage(compute)
    running = {
        **identity,
        # A monitoring pool is recorded so the run says what its Elo curve was
        # rated against, without making a run that gained one a different stage.
        **({"reference_pool_id": pool.pool_id} if pool is not None else {}),
        "status": "running",
        "stage": config.stage,
        "config": config.to_dict(),
        "selected_train_examples": train_count,
        "selected_eval_examples": len(eval_examples or ()),
        # The directory names the recipe; the hardware is recorded here.
        "compute": compute,
        "started_at": usage.started_at,
        "versions": _package_versions(),
    }
    if legacy_job_id:
        # Lets a stage started under the machine-bound identity resume.
        running["legacy_job_id"] = legacy_job_id
    if global_batch_size > 1:
        # One entry for each leg. A resume may run under another world size.
        running["global_batch_size"] = global_batch_size
        running["world_sizes"] = list(existing.get("world_sizes") or []) + [world_size()]
    if main:
        write_json_atomic(metadata_path, running)
    barrier()

    tracking_run = tracking_initializer(config, identity, compute) if main else None
    if tracking_run is not None and reference:
        _record_reference(tracking_run, pool, reference)

    try:
        # The Trainer's eval_loss loop and the task evaluation both run over the
        # monitoring subset; the final evaluation still uses everything.
        monitoring = monitoring_examples(
            eval_examples or (), getattr(runtime, "task_eval_max_tables", None)
        )
        task_evaluation_kwargs = _task_evaluation_kwargs(runtime)
        callbacks = _build_callbacks(
            config, runtime, output_dir, tokenizer, monitoring, task_evaluator, tracking_run,
            reference, claim,
        )
        if global_batch_size > 1:
            callbacks.append(_world_size_callback(global_batch_size))
        sft = config.stage in ("direct_sft", "reasoning_sft")
        latent = sft and config.sft.latent_steps > 0
        latent_model = None
        latent_stages: list[dict[str, Any]] = []
        trainer = None
        if latent:
            if config.parent_adapter_path is None:
                raise ValueError("latent SFT continues a parent adapter; set parent_adapter_path")
            from tabgym.post_training.latent_model import LatentWrapper, latent_answer_marker_ids

            # The curriculum builds one trainer per stage, so no trainer exists yet.
            factory = factory_builder(config.adapter, create_adapter=False)
            latent_model = _to_training_device(LatentWrapper(
                parent_loader(config), latent_steps=0,
                answer_marker_ids=latent_answer_marker_ids(tokenizer),
            ))
        elif sft:
            teacher_store = open_teacher_store(config) if config.sft.distillation is not None else None
            trainer = _build_sft_trainer(
                config, train_examples, monitoring, tokenizer, callbacks,
                factory_builder=factory_builder, parent_loader=parent_loader,
                sft_model_loader=sft_model_loader, dataset_builder=dataset_builder,
                teacher_store=teacher_store,
            )
            # The dataset holds everything training reads; the rendered
            # examples (prompt text and episodes of the whole corpus) are not
            # needed again and would otherwise stay resident for the run.
            train_examples = None
        else:
            trainer = _build_grpo_trainer(
                config, train_examples, tokenizer, callbacks,
                factory_builder=factory_builder, parent_loader=parent_loader,
                dataset_builder=dataset_builder,
            )

        if trainer is not None:
            guard_wandb_model_upload(trainer)

        resume_checkpoint = None
        if not latent:
            resume_checkpoint = _last_checkpoint(output_dir) if config.resume else None
            if resume_checkpoint is None and config.branch_checkpoint is not None:
                resume_checkpoint = _branch_checkpoint(config)
            if sft and config.sft.distillation is not None:
                # Refuse the leg before training if a step of it has no teacher row.
                leg_end = check_teacher_coverage(
                    config, teacher_store, _checkpoint_step(resume_checkpoint), train_count=train_count,
                )
                if main:
                    print(f"teacher rows cover this leg up to step {leg_end}", flush=True)

        baseline_task_metrics: dict[str, Any] = {}
        if eval_examples and runtime.task_eval_on_start and resume_checkpoint is not None:
            # The Trainer loads the checkpoint's adapter inside train(), so the
            # model here is the untrained adapter. A resumed run scored it as
            # its step-0 point before, which on a branch sat 370 Elo under the
            # checkpoint it continued from.
            print(f"Resume from {resume_checkpoint}: no step-0 task evaluation of the untrained adapter.",
                  flush=True)
        elif eval_examples and runtime.task_eval_on_start:
            baseline_task_metrics = _score_step_zero(
                latent_model if latent else trainer.model, tokenizer, monitoring,
                task_evaluator, task_evaluation_kwargs, tracking_run, reference, main,
            )

        if not latent:
            checkpoint = resume_checkpoint
            _log_world_size_change(checkpoint)
            train_result = trainer.train(resume_from_checkpoint=checkpoint)
            if safe_stop.training_stopped():
                _check_claim(claim)
                if main:
                    _write_moved_record(metadata_path, running, trainer, usage, checkpoint)
                    # The GPU manager gives the run to the next owner. A claim
                    # with moved_to stays, so only that owner can take it.
                    claim.release()
                barrier()
                raise safe_stop.SafeStopExit()
        else:
            from tabgym.post_training.latent_runner import run_latent_curriculum, stage_records

            trainer, train_result, trained_stages = run_latent_curriculum(
                config, factory=factory, model=latent_model, tokenizer=tokenizer,
                train_examples=train_examples, monitoring=monitoring,
                callbacks_builder=lambda stage_runtime, stage_dir: _build_callbacks(
                    config, stage_runtime, stage_dir, tokenizer, monitoring,
                    task_evaluator, tracking_run, reference, claim,
                ),
                dataset_builder=dataset_builder,
            )
            train_examples = None
            checkpoint = trained_stages[0]["resumed_from"] if trained_stages else None
            # A restarted job trains only the stages after the last complete
            # one, so the records of all stages come from the stage directories.
            latent_stages = stage_records(output_dir, config.sft.latent_steps)
        # The last step evaluated already when it fell on the cadence: the
        # trainer's own loop and the task callback both ran there, so a second
        # trainer.evaluate() would score the same weights again.
        final_eval_metrics = _last_evaluation_row(trainer) if eval_examples and config.stage != "grpo" else {}
        if not final_eval_metrics and eval_examples and config.stage != "grpo" and trainer is not None:
            final_eval_metrics = trainer.evaluate()
        final_model = latent_model if latent else trainer.model
        task_metrics: dict[str, Any] = {}
        if eval_examples:
            task_metrics = _score_final(
                config, final_model, tokenizer, eval_examples, monitoring, task_evaluator,
                task_evaluation_kwargs, tracking_run, reference, output_dir, main,
                last_scored=_last_task_scoring(trainer, callbacks),
            )

        # A copy that lost the claim must not export over the new owner's files.
        _check_claim(claim)
        final_dir = output_dir / "final"
        if not latent:
            # Every rank calls save_model: under FSDP the gather of the full
            # state dict is collective, and the Trainer writes only on rank 0.
            trainer.save_model(str(final_dir))
            if main and hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(final_dir)
        else:
            from tabgym.post_training.latent_runner import save_adapter

            # The last stage's adapter, saved again where the loaders look.
            save_adapter(latent_model, final_dir, tokenizer)
        metric_history = _metric_history(trainer)
        metric_history_path = output_dir / "trainer_metric_history.json"
        if main:
            write_json_atomic(metric_history_path, {
                "job_id": config.job_id,
                "records": metric_history,
            })
        complete = {
            **running,
            "status": "complete",
            # GPU time is charged per card held, so an allocation's cost is
            # recorded here rather than reconstructed from W&B timestamps later.
            "resources": usage.snapshot(),
            "resumed_from": checkpoint,
            "final_model_path": str(final_dir),
            "best_checkpoint": getattr(getattr(trainer, "state", None), "best_model_checkpoint", None),
            "train_metrics": _finite_metrics(getattr(train_result, "metrics", {})),
            "trainer_metric_history_path": str(metric_history_path),
            "trainer_metric_records": len(metric_history),
            "trainer_metric_summary": _metric_summary(metric_history),
            "baseline_task_metrics": baseline_task_metrics,
            "final_eval_metrics": _finite_metrics(final_eval_metrics),
            "task_metrics": task_metrics,
            **({
                "latent_steps": config.sft.latent_steps,
                "latent_stages": latent_stages,
            } if latent else {}),
            "wandb_run": None if tracking_run is None else {
                "id": tracking_run.id,
                "project": tracking_run.project,
                "url": tracking_run.url,
            },
        }
        _check_claim(claim)
        if not main:
            barrier()
            return complete
        # Other runs read the shared cache, so only the cache of this job goes.
        shutil.rmtree(_job_token_cache(config), ignore_errors=True)
        write_json_atomic(metadata_path, complete)
        claim.release()
        # The other ranks return after rank 0 wrote the complete record.
        barrier()
        return read_json(metadata_path)
    except BaseException as error:
        # A dead run must not read as alive on disk or as finished on W&B:
        # stage_meta.json stayed `running` after a crash and the tracker was
        # closed cleanly from `finally`, so an OOM and a healthy run looked the
        # same until someone read the log.
        # A run that lost its claim leaves stage_meta.json to the new owner.
        # A run that stopped on request wrote its "moved" record.
        if main and not isinstance(error, (RunOwnedElsewhere, safe_stop.SafeStopExit)):
            _write_failed_record(metadata_path, running, error)
        if tracking_run is not None:
            if isinstance(error, safe_stop.SafeStopExit):
                safe_stop.finish_tracking_run(tracking_run)
            else:
                tracking_run.finish(exit_code=1)
            tracking_run = None
        raise
    finally:
        if claim is not None:
            claim.stop()
        if tracking_run is not None:
            tracking_run.finish()
