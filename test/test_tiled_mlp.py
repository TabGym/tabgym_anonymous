"""TABGYM_TILED_MLP_TOKENS: the MLP of each decoder layer runs on chunks of the sequence."""

import functools

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from tabgym.post_training import trl_trainers
from tabgym.post_training.trl_trainers import TILED_MLP_TOKENS_ENV, tile_mlps


class CountingMLP(torch.nn.Module):
    def __init__(self, hidden, inner):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, inner, bias=False)
        self.up_proj = torch.nn.Linear(hidden, inner, bias=False)
        self.down_proj = torch.nn.Linear(inner, hidden, bias=False)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class FakeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, hidden=8, inner=16):
        super().__init__()
        self.mixer = torch.nn.Linear(hidden, hidden)
        self.mlp = CountingMLP(hidden, inner)

    def forward(self, x):
        # The cumulative sum mixes tokens, as attention does.
        x = x + torch.cumsum(self.mixer(x), dim=1) / x.shape[1]
        return x + self.mlp(torch.tanh(x))


class FakeModel(torch.nn.Module):
    def __init__(self, layers=3, checkpoint_function=None):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList(FakeDecoderLayer() for _ in range(layers))
        for layer in self.layers:
            layer.gradient_checkpointing = checkpoint_function is not None
            if checkpoint_function is not None:
                layer._gradient_checkpointing_func = checkpoint_function

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def loss_and_grads(model, x):
    x = x.clone().requires_grad_(True)
    loss = (model(x) ** 2).mean()
    loss.backward()
    return loss.detach(), x.grad, [p.grad.clone() for p in model.parameters()]


PLAIN_CHECKPOINT = functools.partial(checkpoint, use_reentrant=False)


@pytest.mark.parametrize("checkpoint_function", [None, PLAIN_CHECKPOINT, trl_trainers._offloaded_checkpoint])
@pytest.mark.parametrize("chunk", [4, 7, 64])
def test_tiled_mlp_gives_the_same_loss_and_gradients(monkeypatch, checkpoint_function, chunk):
    x = torch.randn(1, 30, 8, dtype=torch.float64)
    reference = FakeModel(checkpoint_function=checkpoint_function).double().train()
    expected = loss_and_grads(reference, x)
    monkeypatch.setenv(TILED_MLP_TOKENS_ENV, str(chunk))
    tiled = FakeModel(checkpoint_function=checkpoint_function).double().train()
    tile_mlps(tiled)
    actual = loss_and_grads(tiled, x)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    for got, want in zip(actual[2], expected[2]):
        torch.testing.assert_close(got, want)


def test_recompute_of_a_checkpointed_layer_skips_the_mlp(monkeypatch):
    monkeypatch.setenv(TILED_MLP_TOKENS_ENV, "10")
    model = FakeModel(layers=1, checkpoint_function=PLAIN_CHECKPOINT).double().train()
    tile_mlps(model)
    loss_and_grads(model, torch.randn(1, 30, 8, dtype=torch.float64))
    # Three chunks in the forward pass and three in the backward pass; the
    # recompute of the layer runs none.
    assert model.layers[0].mlp.calls == 6


def test_short_sequences_and_no_grad_use_the_plain_forward(monkeypatch):
    monkeypatch.setenv(TILED_MLP_TOKENS_ENV, "64")
    model = FakeModel(layers=1).double().train()
    tile_mlps(model)
    loss_and_grads(model, torch.randn(1, 30, 8, dtype=torch.float64))
    assert model.layers[0].mlp.calls == 1
    with torch.no_grad():
        model(torch.randn(1, 300, 8, dtype=torch.float64))
    assert model.layers[0].mlp.calls == 2


def test_tile_mlps_wraps_once_and_only_with_the_variable(monkeypatch):
    monkeypatch.delenv(TILED_MLP_TOKENS_ENV, raising=False)
    model = FakeModel(layers=2)
    tile_mlps(model)
    assert not any(getattr(layer.mlp, "_tabgym_tiled", False) for layer in model.layers)
    monkeypatch.setenv(TILED_MLP_TOKENS_ENV, "4")
    tile_mlps(model)
    first = model.layers[0].mlp.forward
    tile_mlps(model)
    assert model.layers[0].mlp.forward is first
    assert all(layer.mlp._tabgym_tiled for layer in model.layers)
