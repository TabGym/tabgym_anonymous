"""A schedule-free run saves the averaged weights at every checkpoint.

The Trainer switches a schedule-free optimizer to eval mode before an
evaluation but not before a save. Without the callback, a checkpoint with no
evaluation before it holds the gradient point, which is not the trained model.
"""

import pytest
import torch

from tabgym.core.config import TrainerRuntimeConfig
from tabgym.post_training.schedule_free_callback import build_schedule_free_callback


def test_other_optimizers_get_no_callback():
    assert build_schedule_free_callback("adamw_torch") is None


@pytest.mark.parametrize("scheduler, warmup", [("linear", 0.0), ("constant", 0.03)])
def test_schedule_free_needs_constant_scheduler_and_no_warmup(scheduler, warmup):
    with pytest.raises(ValueError, match="schedule-free"):
        TrainerRuntimeConfig(
            optim="schedule_free_radam", lr_scheduler_type=scheduler, warmup_ratio=warmup,
        ).validate()


class _Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)

    def forward(self, x, y):
        return {"loss": torch.nn.functional.mse_loss(self.layer(x).squeeze(-1), y)}


def _train(tmp_path, with_callback):
    pytest.importorskip("schedulefree")
    from transformers import Trainer, TrainingArguments

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(32, 4, generator=generator)
    rows = [{"x": x[i], "y": x[i].sum()} for i in range(32)]
    args = TrainingArguments(
        output_dir=str(tmp_path), max_steps=6, save_steps=3, save_strategy="steps",
        per_device_train_batch_size=4, learning_rate=1e-2, optim="schedule_free_radam",
        lr_scheduler_type="constant", report_to=[], use_cpu=True, logging_strategy="no",
    )
    callback = build_schedule_free_callback(args.optim)
    trainer = Trainer(
        model=_Linear(), args=args, train_dataset=rows,
        callbacks=[callback] if with_callback else [],
    )
    trainer.train()
    return trainer


def _saved_in_eval_mode(checkpoint):
    state = torch.load(checkpoint / "optimizer.pt", weights_only=False)
    return [not group["train_mode"] for group in state["param_groups"]]


def test_every_checkpoint_holds_the_averaged_weights(tmp_path):
    trainer = _train(tmp_path, with_callback=True)
    assert all(_saved_in_eval_mode(tmp_path / "checkpoint-3"))
    assert all(_saved_in_eval_mode(tmp_path / "checkpoint-6"))
    # The final save after train() also gets the averaged weights.
    assert not trainer.optimizer.param_groups[0]["train_mode"]


def test_without_the_callback_a_checkpoint_holds_the_gradient_point(tmp_path):
    _train(tmp_path, with_callback=False)
    assert not any(_saved_in_eval_mode(tmp_path / "checkpoint-3"))
