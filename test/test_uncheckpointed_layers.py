import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from tabgym.post_training import trl_trainers
from tabgym.post_training.trl_trainers import (
    CHECKPOINT_ABOVE_TOKENS_ENV,
    UNCHECKPOINTED_LAYER_TOKENS_ENV,
    selective_checkpointing,
    spread_indices,
    layer_token_budget,
)


class FakeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.gradient_checkpointing = True


class FakeModel(torch.nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(FakeDecoderLayer() for _ in range(n_layers))


def states(model):
    return [layer.gradient_checkpointing for layer in model.layers]


def test_budget_resolves_per_card():
    assert layer_token_budget(None, "NVIDIA B200") == 0
    assert layer_token_budget("1200", "NVIDIA B200") == 1200
    assert layer_token_budget("b200=2400,h200=1200", "NVIDIA B200") == 2400
    assert layer_token_budget("b200=2400,h200=1200", "NVIDIA H200") == 1200
    assert layer_token_budget("b200=2400,h200=1200", "NVIDIA A100-SXM4-40GB") == 0


def test_spread_indices_are_even_and_bounded():
    assert spread_indices(8, 4) == [0, 2, 4, 6]
    assert spread_indices(8, 0) == []
    assert spread_indices(4, 9) == [0, 1, 2, 3]


def test_short_sequences_uncheckpoint_more_layers(monkeypatch):
    monkeypatch.setenv(UNCHECKPOINTED_LAYER_TOKENS_ENV, "300")
    monkeypatch.delenv(CHECKPOINT_ABOVE_TOKENS_ENV, raising=False)
    model = FakeModel(6).train()
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 100)})
    assert states(model) == [False, True, False, True, False, True]
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 50)})
    assert states(model) == [False] * 6
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 400)})
    assert states(model) == [True] * 6


def test_length_threshold_and_fixed_layers_combine(monkeypatch):
    monkeypatch.setenv(UNCHECKPOINTED_LAYER_TOKENS_ENV, "200")
    monkeypatch.setenv(CHECKPOINT_ABOVE_TOKENS_ENV, "50")
    model = FakeModel(4).train()
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 10)})
    assert states(model) == [False] * 4
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 100)})
    assert states(model) == [False, True, False, True]


def test_length_threshold_still_refuses_a_large_model(monkeypatch):
    monkeypatch.setenv(CHECKPOINT_ABOVE_TOKENS_ENV, "50")
    monkeypatch.setattr(trl_trainers, "CHECKPOINT_ABOVE_TOKENS_MAX_PARAMETERS", 1)
    with pytest.raises(ValueError, match="calibrated for Qwen3.5-9B"):
        selective_checkpointing(FakeModel(2).train(), {"input_ids": torch.zeros(1, 10)})


def test_no_variable_leaves_layers_alone(monkeypatch):
    monkeypatch.delenv(UNCHECKPOINTED_LAYER_TOKENS_ENV, raising=False)
    monkeypatch.delenv(CHECKPOINT_ABOVE_TOKENS_ENV, raising=False)
    model = FakeModel(3).train()
    selective_checkpointing(model, {"input_ids": torch.zeros(1, 10)})
    assert states(model) == [True] * 3


def _rank_states(rank, port, lengths, results):
    import os

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE="2", RANK=str(rank))
    os.environ[UNCHECKPOINTED_LAYER_TOKENS_ENV] = "300"
    os.environ[CHECKPOINT_ABOVE_TOKENS_ENV] = "60"
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        model = FakeModel(6).train()
        out = []
        for length in lengths[rank]:
            selective_checkpointing(model, {"input_ids": torch.zeros(1, length)})
            out.append(states(model))
        results[rank] = out
    finally:
        dist.destroy_process_group()


def test_ranks_with_different_lengths_choose_the_same_layers():
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Step 1: 300 // 100 = 3 layers and 300 // 150 = 2 layers alone; both use 150.
    # Step 2: rank 0 is under the threshold alone; both use 100, above it.
    lengths = {0: [100, 50], 1: [150, 100]}
    results = mp.Manager().dict()
    mp.spawn(_rank_states, args=(port, lengths, results), nprocs=2, join=True)
    assert results[0] == results[1]
    assert results[0][0] == [False, True, True, False, True, True]
    assert results[0][1] == [False, True, False, True, False, True]
