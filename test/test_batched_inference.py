"""Batched full-suite inference must preserve the single-example contract."""

from types import SimpleNamespace

import numpy as np
import torch

import pytest

from tabgym.benchmark.task_metrics import (
    _generate_number,
    _generate_numbers_batch,
    _recover_from_oom,
)
from tabgym.core.inference import score_single_token_values_batch, score_values_with_metadata


class Encoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        if text.startswith(" ") and len(text.strip()) == 1:
            return [10 + ord(text.strip()) - ord("A")]
        return [2 + ord(character) % 7 for character in text]

    def __call__(self, prompts, return_tensors="pt", padding=False, add_special_tokens=True, **kwargs):
        single = isinstance(prompts, str)
        values = [prompts] if single else list(prompts)
        rows = [self.encode(value) for value in values]
        width = max(map(len, rows))
        padded, masks = [], []
        for row in rows:
            gap = width - len(row)
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * gap + row)
                masks.append([0] * gap + [1] * len(row))
            else:
                padded.append(row + [self.pad_token_id] * gap)
                masks.append([1] * len(row) + [0] * gap)
        return Encoding(
            input_ids=torch.tensor(padded), attention_mask=torch.tensor(masks),
        )

    def decode(self, token_ids, skip_special_tokens=True):
        return "3.5"


class TinyModel:
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.weight

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask=None, logits_to_keep=None, use_cache=False, return_dict=None):
        assert return_dict is True
        batch = input_ids.shape[0]
        logits = torch.zeros(batch, 1, 32)
        final = input_ids[:, -1].float()
        for token_id in range(32):
            logits[:, 0, token_id] = final * token_id / 50.0
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask=None, **kwargs):
        suffix = torch.full((input_ids.shape[0], 2), 20, dtype=input_ids.dtype)
        return torch.cat([input_ids, suffix], dim=1)


def test_batched_single_token_scoring_matches_independent_scoring():
    tokenizer, model = TinyTokenizer(), TinyModel()
    prompts = ["short", "a much longer prompt", "medium"]
    candidates = [["A", "B"], ["A", "B", "C"], ["B", "C"]]
    expected = [
        score_values_with_metadata(model, tokenizer, prompt, values, torch.device("cpu"))
        for prompt, values in zip(prompts, candidates, strict=True)
    ]
    observed = score_single_token_values_batch(
        model, tokenizer, prompts, candidates, torch.device("cpu")
    )
    for left, right in zip(expected, observed, strict=True):
        np.testing.assert_allclose(left.probabilities, right.probabilities, rtol=1e-6)
        assert left.prompt_token_count == right.prompt_token_count
        assert left.candidate_token_count == right.candidate_token_count
        assert left.option_mass == right.option_mass


def test_batched_numeric_generation_matches_independent_generation():
    tokenizer, model = TinyTokenizer(), TinyModel()
    prompts = ["short", "a longer prompt"]
    expected = [_generate_number(model, tokenizer, prompt, 4) for prompt in prompts]
    observed = _generate_numbers_batch(model, tokenizer, prompts, 4)
    for left, right in zip(expected, observed, strict=True):
        assert left[0] == right[0] == 3.5
        assert left[1] == right[1]
        assert left[2]["prompt_token_count"] == right[2]["prompt_token_count"]
        assert left[2]["generated_token_count"] == right[2]["generated_token_count"]


@pytest.mark.parametrize("message", [
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "unable to find an engine to execute this computation",
    "Expected canUse32BitIndexMath(input) && canUse32BitIndexMath(output) to be true, but got false.",
])
def test_batch_size_failures_get_the_unbatched_retry(message):
    _recover_from_oom(RuntimeError(message))


def test_other_runtime_errors_are_raised():
    with pytest.raises(RuntimeError, match="shape mismatch"):
        _recover_from_oom(RuntimeError("shape mismatch"))
