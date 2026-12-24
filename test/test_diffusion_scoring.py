"""Tests for the one-step masked-answer scorer of diffusion language models."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tabgym.benchmark.diffusion_scoring import (
    DiffusionFamily,
    block_causal_mask,
    diffusion_family,
    load_diffusion_model,
    score_masked_answer_batch,
)

MASK_ID = 7
VOCAB = ["[PAD]", "[UNK]", "p", "one", "two", "longer", "A", "[MASK]", "B", "AB"]


def _tokenizer():
    vocab = {token: index for index, token in enumerate(VOCAB)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")


def _hidden(input_ids):
    """Hidden states of width len(VOCAB): "A" gets 2 and "B" gets 1 at each mask token."""

    hidden = torch.zeros(*input_ids.shape, len(VOCAB))
    rows, cols = (input_ids == MASK_ID).nonzero(as_tuple=True)
    hidden[rows, cols, VOCAB.index("A")] = 2.0
    hidden[rows, cols, VOCAB.index("B")] = 1.0
    return hidden


class _RecordingHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_shapes = []

    def forward(self, hidden):
        self.seen_shapes.append(tuple(hidden.shape))
        return hidden


class _Backbone(torch.nn.Module):
    """LLaDA2-like backbone: returns the final hidden states first."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask=None, **kw):
        self.calls.append({"input_ids": input_ids, "attention_mask": attention_mask, "kwargs": kw})
        return (_hidden(input_ids),)


class _LmHeadStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.lm_head = _RecordingHead()

    def forward(self, *args, **kw):
        raise AssertionError("the scorer must not make full-sequence logits")


class _LnfBackbone(torch.nn.Module):
    """LLaDA-8B-like backbone: ln_f, then the head, inside one forward."""

    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.ModuleDict({"ln_f": _RecordingHead()})
        self.calls = []

    def forward(self, input_ids, **kw):
        self.calls.append({"input_ids": input_ids, "kwargs": kw})
        x = self.transformer["ln_f"](_hidden(input_ids))
        return type("Out", (), {"logits": x})()


class _LnfStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _LnfBackbone()

    def forward(self, *args, **kw):
        raise AssertionError("the scorer must not make full-sequence logits")


def _softmax(values):
    values = np.asarray(values, dtype=float)
    exp = np.exp(values - values.max())
    return exp / exp.sum()


BLOCK = DiffusionFamily(mask_token_id=MASK_ID, attention="block-causal", block_size=2, head="lm_head")
BIDIRECTIONAL = DiffusionFamily(mask_token_id=MASK_ID, attention="bidirectional", block_size=0, head="ln_f")
TOTAL = np.exp(2.0) + np.exp(1.0)
OPTION_MASS = TOTAL / (TOTAL + len(VOCAB) - 2)


def test_block_causal_mask_shape_and_pattern():
    mask = block_causal_mask(96, 32, "cpu")
    assert mask.shape == (1, 1, 96, 96)
    m = mask[0, 0]
    assert torch.isfinite(m[40, 10]) and torch.isinf(m[10, 40]) and torch.isfinite(m[10, 20])
    assert torch.isfinite(m[0, 31]) and torch.isinf(m[31, 32]) and torch.isfinite(m[95, 0])
    assert set(m.unique().tolist()) == {0.0, float("-inf")}


def test_block_causal_scoring_layout_mask_and_head_at_the_answer_only():
    tok, stub = _tokenizer(), _LmHeadStub()
    prompts = ["p one", "p one two longer p"]
    results = score_masked_answer_batch(stub, tok, prompts, [["A", "B"], ["A", "B"]], "cpu", BLOCK)
    (call,) = stub.model.calls
    # Longest row: 5 prompt tokens + answer mask = 6 = 3 blocks of 2.
    assert call["input_ids"].shape == (2, 6)
    # The tail after each prompt is mask tokens, no pad token.
    assert call["input_ids"][0, 2:].tolist() == [MASK_ID] * 4
    assert (call["input_ids"] != tok.pad_token_id).all()
    assert call["attention_mask"].shape == (2, 1, 6, 6)
    for row in range(2):
        assert torch.equal(call["attention_mask"][row, 0], block_causal_mask(6, 2, "cpu")[0, 0])
    # The head gets one hidden state per row, never the full sequence.
    assert stub.lm_head.seen_shapes == [(2, len(VOCAB))]
    assert [r.prompt_token_count for r in results] == [2, 5]
    for result in results:
        assert np.allclose(result.probabilities, _softmax([2.0, 1.0]))
        assert result.forward_passes == 1
        assert result.option_mass == pytest.approx(OPTION_MASS)


def test_block_causal_answer_reads_the_first_mask():
    tok, stub = _tokenizer(), _LmHeadStub()
    # A stub that marks only the answer position shows which position the scorer reads.
    original = stub.model.forward

    def forward(input_ids, attention_mask=None, **kw):
        (hidden,) = original(input_ids, attention_mask=attention_mask, **kw)
        hidden[:, 4:] = 0.0  # every mask after the answer mask at position 3
        return (hidden,)

    stub.model.forward = forward
    results = score_masked_answer_batch(stub, tok, ["p one two"], [["A", "B"]], "cpu", BLOCK)
    assert np.allclose(results[0].probabilities, _softmax([2.0, 1.0]))


def test_bidirectional_scoring_has_no_pad_and_no_mask_and_groups_by_length():
    tok, stub = _tokenizer(), _LnfStub()
    prompts = ["p one", "p two longer", "p two"]
    results = score_masked_answer_batch(
        stub, tok, prompts, [["A", "B"], ["B", "A"], ["A", "B"]], "cpu", BIDIRECTIONAL,
    )
    calls = stub.model.calls
    # Two lengths, so two passes; each prompt is in exactly one pass.
    assert sorted(tuple(call["input_ids"].shape) for call in calls) == [(1, 4), (2, 3)]
    for call in calls:
        assert call["kwargs"] == {}
        assert (call["input_ids"] != tok.pad_token_id).all()
        assert (call["input_ids"][:, -1] == MASK_ID).all()
    # ln_f gets one hidden state per row and is put back after the call.
    assert sorted(stub.model.transformer["ln_f"].seen_shapes) == [(1, 1, len(VOCAB)), (2, 1, len(VOCAB))]
    assert isinstance(stub.model.transformer["ln_f"], _RecordingHead)
    assert np.allclose(results[0].probabilities, _softmax([2.0, 1.0]))
    assert np.allclose(results[1].probabilities, _softmax([1.0, 2.0]))
    assert [r.prompt_token_count for r in results] == [2, 3, 2]
    assert all(r.forward_passes == 1 for r in results)
    assert results[2].option_mass == pytest.approx(OPTION_MASS)


def test_attention_override_to_bidirectional():
    tok, stub = _tokenizer(), _LmHeadStub()
    score_masked_answer_batch(stub, tok, ["p"], [["B", "A"]], "cpu", BLOCK, attention="bidirectional")
    (call,) = stub.model.calls
    assert call["attention_mask"] is None
    assert call["input_ids"].tolist() == [[VOCAB.index("p"), MASK_ID]]


def test_block_causal_override_refused_for_a_family_without_blocks():
    tok, stub = _tokenizer(), _LnfStub()
    with pytest.raises(ValueError, match="block_size"):
        score_masked_answer_batch(stub, tok, ["p"], [["A"]], "cpu", BIDIRECTIONAL, attention="block-causal")
    assert stub.model.calls == []


def test_multi_token_candidate_refused():
    tok, stub = _tokenizer(), _LmHeadStub()
    with pytest.raises(ValueError, match="single-token"):
        score_masked_answer_batch(stub, tok, ["p"], [["AB longer"]], "cpu", BLOCK)
    assert stub.model.calls == []


def test_family_lookup():
    llada2 = diffusion_family("inclusionAI/LLaDA2.2-mini")
    assert (llada2.mask_token_id, llada2.attention, llada2.block_size, llada2.head) == (
        156895, "block-causal", 32, "lm_head",
    )
    ultra = diffusion_family("relaxe-system-lab/UltraLLaDA")
    assert (ultra.mask_token_id, ultra.attention, ultra.head) == (126336, "bidirectional", "ln_f")
    assert diffusion_family("GSAI-ML/LLaDA-8B-Base").attention == "bidirectional"
    assert diffusion_family("Qwen/Qwen3.5-9B") is None


def test_load_refuses_a_model_outside_the_families():
    with pytest.raises(ValueError):
        load_diffusion_model("Qwen/Qwen3.5-9B", "main", torch.bfloat16)
