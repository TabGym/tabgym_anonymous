"""Put the config's optimizer hyperparameters and cadence on a resumed Trainer.

A resumed Trainer loads the optimizer and scheduler state of the checkpoint.
Torch restores the saved hyperparameters of every parameter group with the
optimizer state (``betas``, ``eps``, ``lr``, ``initial_lr``) and the saved
``base_lrs`` with the scheduler state, which a LambdaLR multiplies at every
step. A branch that changes ``learning_rate``, ``adam_beta2`` or
``adam_epsilon`` would otherwise train with the parent's values and show the
new ones only in its config. The Trainer also reads ``logging_steps``,
``eval_steps`` and ``save_steps`` from the checkpoint's ``trainer_state.json``,
so a branch would log, evaluate and save at the parent's cadence. The callback
puts the config's values back at ``on_train_begin``. Weight decay stays as
saved, because the Trainer gives the no-decay group its own value.
"""

from __future__ import annotations


def build_optimizer_hyperparameters_callback(runtime):
    """Return the callback for ``runtime``, or None when there is no Trainer."""

    try:
        from transformers import TrainerCallback
    except ImportError:  # pragma: no cover - training dependency
        return None

    wanted = {"betas": (runtime.adam_beta1, runtime.adam_beta2), "eps": runtime.adam_epsilon}
    peak = runtime.learning_rate

    class OptimizerHyperparametersCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
            changed: dict = {}
            if optimizer is not None:
                changed.update(set_optimizer_hyperparameters(optimizer, wanted))
            if lr_scheduler is not None:
                changed.update(set_scheduler_base_lr(lr_scheduler, peak))
            if changed:
                print(f"Resumed optimizer: set {changed} from the config.", flush=True)
            cadence = set_state_cadence(state, args)
            if cadence:
                print(f"Resumed trainer state: set {cadence} from the config.", flush=True)
            return control

    return OptimizerHyperparametersCallback()


def set_optimizer_hyperparameters(optimizer, wanted: dict) -> dict:
    """Set each key of ``wanted`` on every parameter group that has it.

    Returns the keys that changed, with their old and new values. A key that a
    group does not have (another optimizer family) is left alone.
    """

    changed: dict = {}
    for group in optimizer.param_groups:
        for key, value in wanted.items():
            if key in group and tuple_or_value(group[key]) != tuple_or_value(value):
                changed[key] = (tuple_or_value(group[key]), tuple_or_value(value))
                group[key] = value
    return changed


def set_scheduler_base_lr(scheduler, peak: float) -> dict:
    """Set ``peak`` as the base learning rate of ``scheduler`` and its optimizer.

    The scheduler's current factor (its last rate over its old base) is kept,
    so the rate of the next step is ``peak`` times the schedule's factor at
    that step. Returns ``{"base_lrs": (old, new)}`` when a base changed.
    """

    old = tuple(float(rate) for rate in scheduler.base_lrs)
    new = tuple(peak for _ in old)
    if old == new:
        return {}
    last = list(getattr(scheduler, "_last_lr", None) or old)
    groups = scheduler.optimizer.param_groups
    for group, old_base, last_rate in zip(groups, old, last):
        factor = last_rate / old_base if old_base else 1.0
        group["initial_lr"] = peak
        group["lr"] = peak * factor
    scheduler.base_lrs = list(new)
    scheduler._last_lr = [group["lr"] for group in groups]
    return {"base_lrs": (old, new)}


def set_state_cadence(state, args) -> dict:
    """Give ``state`` the logging, evaluation and save cadence of ``args``.

    A resumed ``TrainerState`` carries the checkpoint's cadence, and the
    Trainer's flow callback reads the cadence from the state, not from the
    arguments. Returns the fields that changed, with their old and new values.
    """

    changed: dict = {}
    for field in ("logging_steps", "eval_steps", "save_steps"):
        wanted = getattr(args, field, None)
        current = getattr(state, field, None)
        if wanted is not None and current is not None and current != wanted:
            changed[field] = (current, wanted)
            setattr(state, field, wanted)
    return changed


def tuple_or_value(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value
