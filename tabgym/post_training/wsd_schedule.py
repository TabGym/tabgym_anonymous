"""WSD-S: a warmup-stable-decay schedule that continues from its decayed checkpoints.

The learning rate stays at its peak, and before each milestone it decays
linearly to zero over a fraction of the steps up to that milestone. The run
then continues from the decayed weights: a short warmup takes the learning rate
back to the peak (Wen et al. 2024, "Understanding Warmup-Stable-Decay Learning
Rates"). One run thus gives an annealed model at each milestone.

A run can start its WSD-S schedule at a later step (``wsd_start_step``) from the
checkpoint of another run (``TrainingJobConfig.branch_checkpoint``). The warmup
at that step then takes the learning rate from zero to the peak.
"""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path
from collections.abc import Sequence

#: The scheduler name in TrainerRuntimeConfig.lr_scheduler_type.
WSD_S = "wsd_s"
#: The rotation of save_total_limit deletes old checkpoints. A copy of each
#: annealed checkpoint goes to this subdirectory of the output directory, where
#: the rotation does not look.
ANNEALED_DIR = "annealed"


def decay_windows(milestones: Sequence[int], decay_fraction: float) -> list[tuple[int, int]]:
    """Return the ``(first, end)`` steps of the decay before each milestone."""

    return [(m - max(1, round(decay_fraction * m)), m) for m in milestones]


def wsd_s_lr_factor(
    step: int,
    *,
    milestones: Sequence[int],
    decay_fraction: float,
    warmup_steps: int,
    start_step: int = 0,
) -> float:
    """Return the multiplier of the peak learning rate after ``step`` steps.

    The convention is that of the HuggingFace schedules: the optimizer step
    with index ``step`` (from zero) uses this factor. A decay ends at 1/length
    on its last step, and a warmup starts at zero on its first step.
    """

    for first, end in decay_windows(milestones, decay_fraction):
        if first <= step < end:
            return (end - step) / (end - first)
    for origin in (start_step, *milestones[:-1]):
        if warmup_steps > 0 and origin <= step < origin + warmup_steps:
            return (step - origin) / warmup_steps
    return 1.0


def validate_wsd_s(
    *, milestones: Sequence[int], decay_fraction: float, warmup_steps: int,
    start_step: int, max_steps: int,
) -> None:
    """Refuse a WSD-S schedule whose phases overlap or do not end the run."""

    if not milestones or list(milestones) != sorted(set(milestones)):
        raise ValueError("wsd_milestones must be a strictly increasing, non-empty list")
    if milestones[-1] != max_steps:
        raise ValueError("the last WSD-S milestone must be max_steps")
    if not 0.0 < decay_fraction < 1.0:
        raise ValueError("wsd_decay_fraction must lie in (0, 1)")
    if warmup_steps < 0 or start_step < 0:
        raise ValueError("wsd_warmup_steps and wsd_start_step cannot be negative")
    origins = [start_step, *milestones[:-1]]
    for origin, (first, _) in zip(origins, decay_windows(milestones, decay_fraction)):
        if origin + warmup_steps > first:
            raise ValueError(
                f"the warmup from step {origin} reaches the decay that starts at step {first}"
            )


def wsd_s_scheduler(optimizer, runtime):
    """Return a LambdaLR for the WSD-S schedule of ``runtime``.

    The factor is a partial of a module function, so the scheduler state that
    a checkpoint saves holds no schedule. A resume takes its schedule from the
    config.
    """

    from torch.optim.lr_scheduler import LambdaLR

    factor = partial(
        wsd_s_lr_factor,
        milestones=tuple(runtime.wsd_milestones),
        decay_fraction=runtime.wsd_decay_fraction,
        warmup_steps=runtime.wsd_warmup_steps,
        start_step=runtime.wsd_start_step,
    )
    return LambdaLR(optimizer, factor)


def wsd_s_trainer_class(base, runtime):
    """Give a Trainer class the WSD-S scheduler of ``runtime``."""

    class WsdSTrainer(base):
        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = wsd_s_scheduler(
                    self.optimizer if optimizer is None else optimizer, runtime
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

    return WsdSTrainer


def build_annealed_callback(runtime):
    """Evaluate and save at each WSD-S milestone, and keep a copy of the save.

    Returns None for a run on another schedule. The copy goes to
    ``<output_dir>/annealed/checkpoint-<step>``. Only the main process copies.
    """

    if runtime.lr_scheduler_type != WSD_S:
        return None

    from transformers import TrainerCallback

    milestones = set(runtime.wsd_milestones)

    class AnnealedCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in milestones:
                control.should_evaluate = args.eval_strategy != "no"
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if state.global_step in milestones and state.is_world_process_zero:
                keep_annealed(Path(args.output_dir), state.global_step)
            return control

    return AnnealedCallback()


def keep_annealed(output_dir: Path, step: int) -> Path:
    """Copy ``checkpoint-<step>`` to the annealed directory and return the copy.

    The copy of a full-finetune checkpoint has no ``optimizer.pt``, so a
    ``branch_checkpoint`` cannot start from it.
    """

    source = output_dir / f"checkpoint-{step}"
    target = output_dir / ANNEALED_DIR / source.name
    if not target.exists():
        partial_target = target.with_name(target.name + ".partial")
        shutil.rmtree(partial_target, ignore_errors=True)
        # A full-finetune checkpoint has no adapter file. Its optimizer state
        # is twice the size of the model, and the copy leaves it out.
        full = not (source / "adapter_model.safetensors").exists()
        shutil.copytree(source, partial_target,
                        ignore=shutil.ignore_patterns("optimizer.pt") if full else None)
        partial_target.rename(target)
    return target
