"""The Liger layer kernels: the field, its identity rule and the trainer plumbing.

The kernels replace the RMSNorm and SwiGLU forwards of the decoder layers and
keep the fused cross-entropy off, so the weighted-answer loss keeps its
``logits_to_keep`` path. They change no gradient beyond kernel rounding, so the
default leaves every recorded ``job_id`` as it is.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig, WandbConfig
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training import trl_trainers
from tabgym.post_training.trl_trainers import (
    LIGER_LAYER_KERNEL_OPTIONS, LIGER_LAYER_KERNELS_ENV, _memory_options, liger_layer_kernels,
)


def _job(**runtime_fields):
    runtime = TrainerRuntimeConfig(
        "out", report_to=(), per_device_train_batch_size=1, gradient_accumulation_steps=1,
        load_best_model_at_end=False, **runtime_fields,
    )
    return TrainingJobConfig(
        stage="direct_sft", base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir="train", output_dir="out", task_types=("classification",),
        wandb=WandbConfig(mode="disabled"),
        sft=SFTStageConfig(runtime, loss_mode="all_answers", answer_weighting="answer_mean"),
    )


def test_default_leaves_job_id_unchanged():
    assert _job().job_id == _job(liger_layer_kernels=False).job_id
    assert _job(liger_layer_kernels=True).job_id != _job().job_id


def test_weighted_answers_accept_the_layer_kernels_and_refuse_the_fused_loss():
    _job(liger_layer_kernels=True).validate()
    with pytest.raises(ValueError, match="without Liger"):
        _job(use_liger_kernel=True).validate()


def test_environment_variable_asks_for_the_kernels(monkeypatch):
    runtime = _job().sft.runtime
    monkeypatch.delenv(LIGER_LAYER_KERNELS_ENV, raising=False)
    assert not liger_layer_kernels(runtime)
    monkeypatch.setenv(LIGER_LAYER_KERNELS_ENV, "1")
    assert liger_layer_kernels(runtime)
    monkeypatch.delenv(LIGER_LAYER_KERNELS_ENV)
    assert liger_layer_kernels(replace(runtime, liger_layer_kernels=True))


def test_layer_kernels_do_not_turn_on_the_trl_liger_flag():
    class Options:
        def __init__(self, use_liger_kernel=False, dataset_num_proc=None, activation_offloading=False):
            pass

    assert "use_liger_kernel" not in _memory_options(_job(liger_layer_kernels=True).sft.runtime, Options)


def test_fused_cross_entropy_stays_off():
    assert LIGER_LAYER_KERNEL_OPTIONS["fused_linear_cross_entropy"] is False
    assert LIGER_LAYER_KERNEL_OPTIONS["cross_entropy"] is False
    assert LIGER_LAYER_KERNEL_OPTIONS["rms_norm"] and LIGER_LAYER_KERNEL_OPTIONS["swiglu"]


def test_unknown_family_is_refused():
    pytest.importorskip("liger_kernel")
    model = SimpleNamespace(config=SimpleNamespace(model_type="no-such-family"))
    with pytest.raises(ValueError, match="no layer kernels"):
        trl_trainers.apply_liger_layer_kernels(model)


def test_layer_input_offload_default_leaves_job_id_unchanged():
    assert _job().job_id == _job(offload_layer_inputs=False).job_id
    assert _job(offload_layer_inputs=True).job_id != _job().job_id


def test_layer_input_offload_environment_variable(monkeypatch):
    runtime = _job().sft.runtime
    monkeypatch.delenv(trl_trainers.OFFLOAD_LAYER_INPUTS_ENV, raising=False)
    assert not trl_trainers.offload_layer_inputs_requested(runtime)
    assert not trl_trainers.offload_layer_inputs_requested(None)
    monkeypatch.setenv(trl_trainers.OFFLOAD_LAYER_INPUTS_ENV, "1")
    assert trl_trainers.offload_layer_inputs_requested(None)
    monkeypatch.delenv(trl_trainers.OFFLOAD_LAYER_INPUTS_ENV)
    assert trl_trainers.offload_layer_inputs_requested(replace(runtime, offload_layer_inputs=True))


def test_offloaded_checkpoint_matches_plain_checkpoint_on_cpu_tensors():
    """A CPU input takes the plain checkpoint path and gives the same gradient."""

    torch = pytest.importorskip("torch")
    weight = torch.randn(8, 8, requires_grad=True)
    x = torch.randn(4, 8, requires_grad=True)
    function = lambda h: torch.tanh(h @ weight)
    expected = torch.autograd.grad(function(x).sum(), (x, weight))
    actual = torch.autograd.grad(trl_trainers._offloaded_checkpoint(function, x).sum(), (x, weight))
    for a, b in zip(actual, expected):
        assert torch.allclose(a, b)


def test_offload_replaces_the_checkpoint_function_of_checkpointed_layers_only():
    torch = pytest.importorskip("torch")
    from transformers.modeling_layers import GradientCheckpointingLayer

    class Layer(GradientCheckpointingLayer):
        def forward(self, hidden_states):
            return hidden_states

    on, off = Layer(), Layer()
    on.gradient_checkpointing = True
    model = torch.nn.Sequential(on, off)
    trl_trainers.offload_layer_inputs(model)
    assert on._gradient_checkpointing_func is trl_trainers._offloaded_checkpoint
    assert not hasattr(off, "_gradient_checkpointing_func")


def test_layer_input_arena_reuses_one_block_over_steps():
    """On a GPU, the parked inputs of every step are slices of one block, and the gradients are those of the plain checkpoint."""

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("the arena needs CUDA page-locked memory")
    from torch.utils.checkpoint import checkpoint

    arena = trl_trainers._PinnedArena()
    old, trl_trainers._ARENA = trl_trainers._ARENA, arena
    try:
        layers = [torch.nn.Linear(16, 16).cuda() for _ in range(3)]
        arena.layers = len(layers)

        def gradients(tokens, wrap):
            torch.manual_seed(0)
            x = torch.randn(1, tokens, 16, device="cuda", requires_grad=True)
            hidden = x
            for layer in layers:
                hidden = wrap(lambda t, layer=layer: torch.tanh(layer(t)) + t, hidden)
            return torch.autograd.grad(hidden.pow(2).mean(), [x] + [layer.weight for layer in layers])

        sizes = []
        for tokens in (64, 256, 128):
            actual = gradients(tokens, trl_trainers._offloaded_checkpoint)
            expected = gradients(tokens, lambda f, t: checkpoint(f, t, use_reentrant=False))
            assert all(torch.equal(a, b) for a, b in zip(actual, expected))
            del actual
            assert arena.live == 0 and arena.offset == 0
            sizes.append(arena.capacity)
        # One slot per layer and one for the gradients; a shorter prompt keeps the block.
        assert sizes[1] == (len(layers) + 1) * 256 * 16 * 4 and sizes[2] == sizes[1]
    finally:
        arena._free()
        trl_trainers._ARENA = old
