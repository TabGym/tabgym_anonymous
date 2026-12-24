"""The optimization schedule must be declared, not inherited.

The trainer factory passed only the learning rate and the step count. Everything
else that determines the trajectory -- the optimizer, the decay shape, warmup,
weight decay, gradient clipping, the Adam moments -- fell through to whatever
HuggingFace happened to default to. None of it appeared in a config, a W&B
record, or the content-addressed job identity, so two runs could differ in all of
it and be indistinguishable afterwards.

The declared values reproduce the previous defaults exactly, so this changes what
is recorded rather than what is computed.
"""

from dataclasses import asdict

import pytest

from tabgym.core.config import TrainerRuntimeConfig

SCHEDULE_FIELDS = (
    "optim", "lr_scheduler_type", "warmup_ratio", "weight_decay",
    "max_grad_norm", "adam_beta1", "adam_beta2", "adam_epsilon",
)


def _runtime(**kw):
    return TrainerRuntimeConfig(output_dir="out", **kw)


def test_the_schedule_is_part_of_the_recorded_config():
    payload = asdict(_runtime())
    for name in SCHEDULE_FIELDS:
        assert name in payload, f"{name} must be recorded, not inherited"


def test_declared_defaults_reproduce_the_previous_implicit_behaviour():
    """Identity may change here; the trajectory may not."""

    runtime = _runtime()
    assert runtime.optim == "adamw_torch"
    assert runtime.lr_scheduler_type == "linear"
    assert runtime.warmup_ratio == 0.0
    assert runtime.weight_decay == 0.0
    assert runtime.max_grad_norm == 1.0
    assert (runtime.adam_beta1, runtime.adam_beta2) == (0.9, 0.999)
    assert runtime.adam_epsilon == 1e-8


def test_only_one_warmup_representation_exists():
    """HF lets warmup_steps silently override warmup_ratio.

    Carrying both invites a config whose two halves disagree, with no error and
    no way to tell from the artifact which one applied.
    """

    payload = asdict(_runtime())
    assert "warmup_ratio" in payload
    assert "warmup_steps" not in payload


@pytest.mark.parametrize("kw", [
    {"warmup_ratio": 1.0}, {"warmup_ratio": -0.1},
    {"weight_decay": -1.0},
    {"max_grad_norm": 0.0}, {"max_grad_norm": -1.0},
    {"adam_beta1": 0.0}, {"adam_beta2": 1.0},
    {"adam_epsilon": 0.0},
    {"optim": ""}, {"lr_scheduler_type": ""},
    {"learning_rate": 0.0},
])
def test_an_impossible_schedule_is_refused(kw):
    with pytest.raises(ValueError):
        _runtime(**kw).validate()


def test_the_default_schedule_validates():
    _runtime().validate()


def test_the_schedule_reaches_the_trainer_arguments():
    """A field nobody passes through is documentation, not configuration."""

    import inspect

    from tabgym.post_training import trl_trainers

    source = inspect.getsource(trl_trainers)
    for name in SCHEDULE_FIELDS:
        assert f"runtime.{name}" in source, f"{name} is declared but never passed to the trainer"
