"""A branch with new Adam moments trains with them, not with the parent's.

Torch restores the saved ``betas`` and ``eps`` of every parameter group when
the Trainer loads an optimizer state. The callback puts the config's values
back after the load.
"""

import torch

from tabgym.core.config import TrainerRuntimeConfig
from tabgym.post_training.optimizer_hyperparameters_callback import (
    build_optimizer_hyperparameters_callback, set_optimizer_hyperparameters,
)


def _optimizer(beta2: float, eps: float):
    weight = torch.nn.Parameter(torch.zeros(2))
    return torch.optim.AdamW([{"params": [weight], "weight_decay": 0.0}], lr=1e-3, betas=(0.9, beta2), eps=eps)


def test_loaded_state_restores_the_parents_betas_and_the_callback_puts_the_configs_back():
    parent = _optimizer(0.999, 1e-8)
    branch = _optimizer(0.95, 1e-8)
    branch.load_state_dict(parent.state_dict())
    assert branch.param_groups[0]["betas"] == (0.9, 0.999)

    runtime = TrainerRuntimeConfig(adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8)
    callback = build_optimizer_hyperparameters_callback(runtime)
    callback.on_train_begin(None, None, "control", optimizer=branch)
    assert branch.param_groups[0]["betas"] == (0.9, 0.95)
    assert branch.param_groups[0]["eps"] == 1e-8


def test_matching_values_change_nothing():
    optimizer = _optimizer(0.95, 1e-6)
    assert set_optimizer_hyperparameters(optimizer, {"betas": (0.9, 0.95), "eps": 1e-6}) == {}


def test_a_group_without_the_key_is_left_alone():
    weight = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    assert set_optimizer_hyperparameters(optimizer, {"betas": (0.9, 0.95)}) == {}
    assert "betas" not in optimizer.param_groups[0]


def test_loaded_scheduler_state_restores_the_parents_peak_and_the_callback_puts_the_configs_back():
    from torch.optim.lr_scheduler import LambdaLR

    from tabgym.post_training.optimizer_hyperparameters_callback import set_scheduler_base_lr

    factor = lambda step: 0.5 if step >= 10 else 1.0  # noqa: E731
    parent = LambdaLR(_optimizer(0.999, 1e-8), factor)
    for _ in range(12):
        parent.optimizer.step()
        parent.step()
    branch_optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=2e-5, betas=(0.9, 0.95))
    branch = LambdaLR(branch_optimizer, factor)
    branch.load_state_dict(parent.state_dict())
    assert branch.base_lrs == [1e-3]

    changed = set_scheduler_base_lr(branch, 2e-5)
    assert changed == {"base_lrs": ((1e-3,), (2e-5,))}
    assert branch.base_lrs == [2e-5]
    assert branch_optimizer.param_groups[0]["initial_lr"] == 2e-5
    assert branch_optimizer.param_groups[0]["lr"] == 2e-5 * 0.5
    assert branch.get_last_lr() == [2e-5 * 0.5]
    branch.step()
    assert branch_optimizer.param_groups[0]["lr"] == 2e-5 * 0.5


def test_matching_peak_changes_nothing():
    from torch.optim.lr_scheduler import LambdaLR

    from tabgym.post_training.optimizer_hyperparameters_callback import set_scheduler_base_lr

    scheduler = LambdaLR(_optimizer(0.95, 1e-8), lambda step: 1.0)
    assert set_scheduler_base_lr(scheduler, 1e-3) == {}


def test_the_callback_resets_the_scheduler_and_the_cadence_of_a_resumed_state():
    from types import SimpleNamespace

    from torch.optim.lr_scheduler import LambdaLR

    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=5e-5, betas=(0.9, 0.999))
    scheduler = LambdaLR(optimizer, lambda step: 1.0)
    runtime = TrainerRuntimeConfig(learning_rate=2e-5, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8)
    args = SimpleNamespace(logging_steps=160, eval_steps=1600, save_steps=1600)
    state = SimpleNamespace(logging_steps=640, eval_steps=12800, save_steps=12800)

    build_optimizer_hyperparameters_callback(runtime).on_train_begin(
        args, state, "control", optimizer=optimizer, lr_scheduler=scheduler,
    )
    assert scheduler.base_lrs == [2e-5]
    assert optimizer.param_groups[0]["lr"] == 2e-5
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.95)
    assert (state.logging_steps, state.eval_steps, state.save_steps) == (160, 1600, 1600)
