"""The exported checkpoint must be chosen by something that discriminates.

eval_loss plateaus within about ten steps and then varies by ~0.01 with no
trend, so selecting on it means the exported model is whichever checkpoint noise
happened to favour. That is not a hyperparameter choice, it is a coin flip that
looks like a choice, and it is invisible in the artifact afterwards.

Smoke runs are exempt because they have no task evaluation to select on -- but
they must say so, so that a production run cannot reach the exemption by
accident.
"""

import pytest

from tabgym.core.config import ATTENTION_AND_MLP, AdapterConfig, TrainerRuntimeConfig


def _runtime(**kw):
    return TrainerRuntimeConfig(output_dir="out", **kw)


def test_a_production_run_cannot_select_on_eval_loss():
    with pytest.raises(ValueError, match="eval_loss cannot select"):
        _runtime(metric_for_best_model="eval_loss").validate()


def test_a_smoke_run_may_select_on_eval_loss():
    _runtime(metric_for_best_model="eval_loss", smoke=True).validate()


def test_selection_is_not_enforced_when_nothing_is_selected():
    """Without load_best_model_at_end the metric never picks a checkpoint."""

    _runtime(metric_for_best_model="eval_loss", load_best_model_at_end=False).validate()


def test_the_default_metric_is_the_pool_rating_and_correctly_oriented():
    runtime = _runtime()
    assert runtime.metric_for_best_model == "eval_rating_elo"
    assert runtime.greater_is_better is True


def test_an_unnamed_metric_is_refused():
    with pytest.raises(ValueError, match="selection metric must be named"):
        _runtime(metric_for_best_model="").validate()


def test_the_adapter_covers_attention_and_mlp_by_default():
    """Frozen from the capacity ablation: placement beat size at matched params."""

    assert AdapterConfig().target_modules == ATTENTION_AND_MLP
    assert set(ATTENTION_AND_MLP) >= {"q_proj", "gate_proj", "up_proj", "down_proj"}


def test_adapter_scaling_is_exposed_so_rank_comparisons_can_hold_it_fixed():
    """Varying rank without holding alpha/r fixed varies two things at once."""

    assert AdapterConfig(r=16, alpha=16).scaling == 1.0
    assert AdapterConfig(r=64, alpha=64).scaling == AdapterConfig(r=16, alpha=16).scaling
