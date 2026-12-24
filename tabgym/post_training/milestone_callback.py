"""Evaluate and checkpoint a long run at the step counts shorter runs end on.

The scale ladder trains one run per corpus size, each annealed to zero learning
rate at its own end. Intermediate checkpoints of the largest run are not a
substitute for the shorter rungs: with a linear schedule decaying over
max_steps, step 1,900 of a 31,897-step run sits at 94% of peak learning rate
while a completed 1,900-step run has fully annealed, so the intermediate
checkpoint is systematically worse. Recording those points anyway measures what
annealing is worth at each scale, at no extra training cost.
"""

from __future__ import annotations

from collections.abc import Iterable


def build_milestone_callback(steps: Iterable[int]):
    """Force an evaluation and a save at each named step.

    Returns None when no milestones are configured, so callers can pass the
    result straight through.
    """

    milestones = sorted({int(step) for step in steps if int(step) > 0})
    if not milestones:
        return None

    from transformers import TrainerCallback

    milestone_set = set(milestones)

    class MilestoneCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in milestone_set:
                # Evaluation is the point: the checkpoint alone would record no
                # metric at the milestone, and the comparison is between metrics.
                control.should_evaluate = True
                control.should_save = True
            return control

    return MilestoneCallback()


#: Steps between extra checkpoints kept only for resuming. The evaluation
#: cadence (evaluation_ratio) sets save_steps and enters the job identity, so a
#: running run cannot change it; a preempted 512k-step run saving every 25,600
#: steps loses up to three hours. These saves carry no evaluation and leave the
#: evaluation schedule, the metrics and the job id unchanged.
RESUME_SAVE_STEPS_ENV = "TABGYM_RESUME_SAVE_STEPS"


def build_resume_save_callback(every: int | str | None):
    """Save a resumable checkpoint every ``every`` steps, or None when unset."""

    every = int(every) if every not in (None, "") else 0
    if every <= 0:
        return None

    from transformers import TrainerCallback

    class ResumeSaveCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every == 0:
                control.should_save = True
            return control

    return ResumeSaveCallback()


def build_safe_stop_callback():
    """Save a checkpoint and stop the run at the step end after a safe-stop request.

    The callback asks all ranks at each step end (`tabgym.core.safe_stop`), so all
    ranks save and stop at the same step. Put it before the schedule-free
    callback, which reads the should_save that this callback sets.
    """

    from transformers import TrainerCallback

    from tabgym.core import safe_stop

    class SafeStopCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if safe_stop.requested_on_any_rank():
                control.should_save = True
                control.should_training_stop = True
                if not safe_stop.training_stopped():
                    print(f"safe stop: save and stop at step {state.global_step}", flush=True)
                safe_stop.mark_training_stopped()
            return control

    return SafeStopCallback()
