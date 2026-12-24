"""WSD-S schedule, its config checks, and a branch from another run's checkpoint."""

import pytest
import torch

from tabgym.core.config import TrainerRuntimeConfig
from tabgym.post_training.wsd_schedule import (
    ANNEALED_DIR, build_annealed_callback, wsd_s_lr_factor, wsd_s_trainer_class,
)

SCHEDULE = dict(milestones=(32000, 64000), decay_fraction=0.1, warmup_steps=400, start_step=22800)


@pytest.mark.parametrize("step, factor", [
    (22800, 0.0),            # the warmup at the branch starts from zero
    (23000, 0.5),
    (23200, 1.0),            # stable
    (28799, 1.0),
    (28800, 1.0),            # the first decay step is at the peak
    (30400, 0.5),
    (31999, 1 / 3200),
    (32000, 0.0),            # the warmup after the 32k decay
    (32200, 0.5),
    (32400, 1.0),
    (57600, 1.0),
    (63999, 1 / 6400),
])
def test_factor(step, factor):
    assert wsd_s_lr_factor(step, **SCHEDULE) == pytest.approx(factor)


def _runtime(**overrides):
    fields = dict(
        lr_scheduler_type="wsd_s", max_steps=64000, wsd_milestones=(32000, 64000),
        wsd_warmup_steps=400, wsd_start_step=22800, metric_for_best_model="eval_loss",
        load_best_model_at_end=False,
    )
    return TrainerRuntimeConfig(**{**fields, **overrides})


def test_valid_schedule():
    _runtime().validate()


@pytest.mark.parametrize("overrides, message", [
    ({"wsd_milestones": (32000,)}, "max_steps"),
    ({"wsd_milestones": (64000, 32000)}, "increasing"),
    ({"wsd_start_step": 28700}, "reaches the decay"),
    ({"warmup_ratio": 0.01}, "warmup_ratio"),
])
def test_invalid_schedule(overrides, message):
    with pytest.raises(ValueError, match=message):
        _runtime(**overrides).validate()


def test_wsd_fields_need_wsd_scheduler():
    with pytest.raises(ValueError, match="wsd_s"):
        TrainerRuntimeConfig(wsd_milestones=(10,), metric_for_best_model="eval_loss").validate()


class _Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)

    def forward(self, x, y):
        return {"loss": torch.nn.functional.mse_loss(self.layer(x).squeeze(-1), y)}


def _rows():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 4, generator=generator)
    return [{"x": x[i], "y": x[i].sum()} for i in range(64)]


def test_branch_resumes_trainer_state_with_new_schedule(tmp_path):
    from transformers import Trainer, TrainerCallback, TrainingArguments

    common = dict(
        per_device_train_batch_size=2, learning_rate=1e-2, report_to=[], use_cpu=True,
        logging_strategy="no", save_strategy="steps", seed=0,
    )
    parent = Trainer(
        model=_Linear(), train_dataset=_rows(),
        args=TrainingArguments(output_dir=str(tmp_path / "parent"), max_steps=24, save_steps=6,
                               lr_scheduler_type="linear", **common),
    )
    parent.train()

    runtime = _runtime(max_steps=24, wsd_milestones=(14, 24), wsd_decay_fraction=0.25,
                       wsd_warmup_steps=2, wsd_start_step=6)
    rates = {}

    class Record(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
            rates[state.global_step] = optimizer.param_groups[0]["lr"]

    branch_dir = tmp_path / "branch"
    branch = wsd_s_trainer_class(Trainer, runtime)(
        model=_Linear(), train_dataset=_rows(),
        callbacks=[Record(), build_annealed_callback(runtime)],
        args=TrainingArguments(output_dir=str(branch_dir), max_steps=24, save_steps=100,
                               lr_scheduler_type="constant", **common),
    )
    branch.train(resume_from_checkpoint=str(tmp_path / "parent" / "checkpoint-6"))

    assert min(rates) == 6 and branch.state.global_step == 24
    # The first step after the resume uses the learning rate that the parent's
    # optimizer state holds. From then on the new schedule applies.
    for step in range(7, 24):
        assert rates[step] == pytest.approx(1e-2 * wsd_s_lr_factor(
            step, milestones=(14, 24), decay_fraction=0.25, warmup_steps=2, start_step=6,
        ))
    assert (branch_dir / ANNEALED_DIR / "checkpoint-14" / "trainer_state.json").exists()
    assert (branch_dir / ANNEALED_DIR / "checkpoint-24").exists()
