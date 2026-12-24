"""Save the averaged weights of a schedule-free optimizer, not its gradient point.

A schedule-free optimizer (``schedule_free_radam``, ``schedule_free_adamw``)
keeps the model parameters at the point where it computes the gradient while it
trains, and at the average of its iterates after ``optimizer.eval()``. Only the
average is the trained model. The Trainer calls ``optimizer.eval()`` before an
evaluation and ``optimizer.train()`` before each training step, but not before
it saves a checkpoint. A save with no evaluation before it, and the final save
after the last step, would then write the gradient point.
"""

from __future__ import annotations


def build_schedule_free_callback(optim: str):
    """Put the optimizer in eval mode before each save, or None for other optimizers."""

    if not optim.startswith("schedule_free"):
        return None

    from transformers import TrainerCallback

    class ScheduleFreeSaveCallback(TrainerCallback):
        # on_save runs after the checkpoint is written, so the switch happens at
        # the end of the step that asks for the save. The callback must come
        # after every callback that sets should_save in on_step_end. The next
        # training step switches back to train mode.
        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            if optimizer is not None and (control.should_save or control.should_training_stop):
                optimizer.eval()
            return control

    return ScheduleFreeSaveCallback()
