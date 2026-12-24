"""Curriculum for latent SFT: one trainer and one adapter per stage.

Stage ``s`` moves the first ``s`` rationale sentences into ``s`` latent
positions. Stage 0 trains on the full rationale. Each stage writes its adapter
to ``stage-s/final``. A restarted job skips the stages that have this adapter
and continues the next stage from the newest one.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any
from collections.abc import Callable, Sequence

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.post_training.distributed import world_size
from tabgym.post_training.runner import _finite_metrics, _last_checkpoint, _sft_datasets


def stage_dirs(output_dir: Path, latent_steps: int) -> list[Path]:
    """Return the output directory of each stage, from stage 0 to stage N."""

    return [Path(output_dir) / f"stage-{stage}" for stage in range(latent_steps + 1)]


def completed_stages(output_dir: Path, latent_steps: int) -> int:
    """Count the leading stages that saved a final adapter."""

    count = 0
    for stage_dir in stage_dirs(output_dir, latent_steps):
        if not (stage_dir / "final" / "adapter_config.json").exists():
            break
        count += 1
    return count


STAGE_RECORD = "stage_record.json"


def stage_records(output_dir: Path, latent_steps: int) -> list[dict[str, Any]]:
    """Return the saved record of each stage that has one, in stage order."""

    return [
        read_json(stage_dir / STAGE_RECORD)
        for stage_dir in stage_dirs(output_dir, latent_steps)
        if (stage_dir / STAGE_RECORD).exists()
    ]


def save_adapter(model: Any, path: Path, tokenizer: Any = None) -> None:
    """Save the adapter of the PEFT model in the wrapper, not the full weights."""

    model.model.save_pretrained(str(path))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(path)


def load_stage_adapter(peft_model: Any, path: Path) -> None:
    """Load the weights of a saved adapter into the active trainable adapter."""

    peft_model.load_adapter(str(path), adapter_name=peft_model.active_adapter, is_trainable=True)


def run_latent_curriculum(
    config,
    *,
    factory: Any,
    model: Any,
    tokenizer: Any,
    train_examples: Sequence[Any],
    monitoring: Sequence[Any] | None,
    callbacks_builder: Callable[[Any, Path], list[Any]],
    dataset_builder: Callable[..., Any],
    adapter_loader: Callable[[Any, Path], None] = load_stage_adapter,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Train the stages that have no final adapter, in order.

    The model is a ``LatentWrapper``. Each stage sets ``model.latent_steps`` to
    the stage number before it builds the datasets and the trainer. The task
    metric callback and the final evaluation read this attribute, so they
    score the model at the latent step count of its current stage.

    Return the last trainer, its train result and one record for each stage
    that this call trained. Each stage also writes its record to
    ``stage-s/stage_record.json``. The trainer and the result are None when all the
    stages were complete before the call.
    """

    if world_size() > 1:
        raise ValueError(
            f"latent SFT runs in one process; WORLD_SIZE is {world_size()}"
        )
    output_dir = Path(config.output_dir)
    total = config.sft.latent_steps
    runtime = config.sft.runtime
    dirs = stage_dirs(output_dir, total)
    first = completed_stages(output_dir, total)
    if first > 0:
        # The next stage continues from the newest stage, not from the parent.
        adapter_loader(model.model, dirs[first - 1] / "final")
    max_steps = math.ceil(
        len(train_examples) * config.sft.latent_curriculum_epochs
        / (runtime.per_device_train_batch_size * runtime.gradient_accumulation_steps)
    )
    trainer = train_result = None
    records: list[dict[str, Any]] = []
    for stage in range(first, total + 1):
        stage_dir = dirs[stage]
        model.latent_steps = stage
        stage_runtime = replace(runtime, output_dir=str(stage_dir), max_steps=max_steps)
        stage_config = replace(config.sft, runtime=stage_runtime)
        train_dataset, eval_dataset, data_collator = _sft_datasets(
            config, train_examples, monitoring, tokenizer, dataset_builder, latent_stage=stage,
        )
        # The trainer holds the wrapper itself in a single process, so the
        # task metric callback sees its latent_steps. An Accelerate wrap would
        # hide the attribute; unwrap the model before the evaluator if that
        # changes.
        trainer = factory.build_sft(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            config=stage_config,
            callbacks=callbacks_builder(stage_runtime, stage_dir),
            data_collator=data_collator,
        )
        checkpoint = _last_checkpoint(stage_dir)
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        record = {
            "stage": stage,
            "latent_steps": stage,
            "steps": max_steps,
            "resumed_from": checkpoint,
            "final_model_path": str(stage_dir / "final"),
            "train_metrics": _finite_metrics(getattr(train_result, "metrics", {})),
        }
        # The record goes first. A crash between the two writes leaves a
        # record and no adapter, so the restart trains the stage again and
        # writes the record again.
        write_json_atomic(stage_dir / STAGE_RECORD, record)
        save_adapter(model, stage_dir / "final", tokenizer)
        records.append(record)
    model.latent_steps = total
    return trainer, train_result, records
