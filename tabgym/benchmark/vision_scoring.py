"""Forced-choice scoring of rendered prompts that hold image markers.

An image render puts the marker `<image:<sha16>>` in each image cell. This
module replaces each marker with the Qwen vision tokens, gives the cached PNGs
to the model processor and scores the single-token answer candidates at the
last position. The candidate token ids come from the plain formatter, as in
`score_single_token_values_batch`. Thus the image arm and the no-image arm
score the same candidate tokens.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from tabgym.data.images import load_cached_image
from tabgym.core.inference import CandidateScoringResult, score_last_position_batch
from tabgym.prompting.prompt_format import PLAIN_FORMATTER

#: The text of one image before the processor expands the pad token to one
#: token per merged patch (196 for a 448 x 448 image).
VISION_TOKENS = "<|vision_start|><|image_pad|><|vision_end|>"
#: Unanchored form of `tabgym.data.images.IMAGE_REF_PATTERN`, for a search in a prompt.
IMAGE_MARKER = re.compile(r"<image:([0-9a-f]{16})>")


class _PatchConv3d(torch.nn.Conv3d):
    """A Conv3d whose input is one kernel-sized patch per row, computed as a matmul.

    The Qwen vision patch embed is such a convolution. With torch 2.9 and
    bf16, cuDNN takes minutes for it, and a matmul with the same weights takes
    milliseconds. An input of another shape goes to the normal convolution.
    """

    def forward(self, input):  # noqa: A002 - the nn.Module argument name
        if tuple(input.shape[2:]) != tuple(self.kernel_size):
            return super().forward(input)
        # Accumulate in fp32: a bf16 matmul is less accurate than the cuDNN
        # convolution, and fp32 accumulation is at least as accurate.
        flat = input.reshape(input.shape[0], -1).float()
        weight = self.weight.reshape(self.out_channels, -1).float()
        bias = None if self.bias is None else self.bias.float()
        out = torch.nn.functional.linear(flat, weight, bias).to(input.dtype)
        return out.reshape(input.shape[0], self.out_channels, 1, 1, 1)


def linearize_patch_convs(model: Any) -> int:
    """Compute each non-overlapping Conv3d of `model` as a matmul; return the count.

    A Conv3d qualifies when its stride is its kernel size, with no padding,
    no dilation and one group. The weights and their names do not change.
    """

    count = 0
    for module in model.modules():
        if (
            type(module) is torch.nn.Conv3d
            and tuple(module.stride) == tuple(module.kernel_size)
            and tuple(module.padding) == (0, 0, 0)
            and tuple(module.dilation) == (1, 1, 1)
            and module.groups == 1
        ):
            module.__class__ = _PatchConv3d
            count += 1
    return count


def expand_image_markers(prompt: str) -> tuple[str, list[str]]:
    """Replace each image marker with VISION_TOKENS; return the text and the sha16 values in order."""

    shas = IMAGE_MARKER.findall(prompt)
    return IMAGE_MARKER.sub(VISION_TOKENS, prompt), shas


@torch.no_grad()
def score_image_prompts_batch(
    model: Any,
    processor: Any,
    prompts: list[str],
    choice_values: list[list[str]],
    image_root: Path,
    device: Any,
) -> list[CandidateScoringResult]:
    """Score one left-padded batch of image prompts with single-token candidates.

    The function raises ValueError for a multi-token candidate. The prompt
    token count includes the expanded image tokens.
    """

    if not prompts or len(prompts) != len(choice_values):
        raise ValueError("prompts and choice_values must be non-empty and aligned")
    tokenizer = processor.tokenizer
    continuations = [
        [tokenizer.encode(PLAIN_FORMATTER.continuation(str(value)), add_special_tokens=False)
         for value in values]
        for values in choice_values
    ]
    if any(not values for values in continuations):
        raise ValueError("choice_values cannot be empty")
    if any(len(tokens) != 1 for values in continuations for tokens in values):
        raise ValueError("image scoring requires single-token candidates")

    texts: list[str] = []
    images = []
    for prompt in prompts:
        text, shas = expand_image_markers(prompt)
        texts.append(text)
        images.extend(load_cached_image(sha, image_root) for sha in shas)

    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        encoded = processor(
            text=texts, images=images or None, padding=True, return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = original_padding_side
    encoded = {key: value.to(device) for key, value in dict(encoded).items()}
    attention_mask = encoded.get("attention_mask")
    prompt_lengths = (
        attention_mask.sum(dim=1).tolist()
        if attention_mask is not None
        else [encoded["input_ids"].shape[1]] * len(prompts)
    )

    candidate_ids = [[tokens[0] for tokens in values] for values in continuations]
    return score_last_position_batch(model, encoded, candidate_ids, prompt_lengths, device)
