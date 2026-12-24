"""One-step class probabilities for masked diffusion language models.

A masked diffusion model (LLaDA family) does not predict the next token. It
predicts the token under a mask token. This module puts a mask token after
the prompt, runs one forward pass and reads the logits at that mask position.
It keeps only the logits of the candidate answer tokens and normalizes them
again, so the result has the shape of :func:`tabgym.core.inference.score_single_token_values_batch`.

The vocabulary of these models is large (126k to 157k tokens), so the full
(batch, length, vocab) logits of a long prompt do not fit in GPU memory. The
scorer applies the output head only at the mask positions.

The module imports torch only in the functions that use it, so a
`diffusion_family` lookup does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from tabgym.prompting.prompt_format import PLAIN_FORMATTER, PromptFormatter

if TYPE_CHECKING:
    import torch

    from tabgym.core.inference import CandidateScoringResult

DiffusionAttention = Literal["block-causal", "bidirectional"]
#: How the scorer gets logits at the mask positions only.
#: "lm_head": ``model.model`` gives the final hidden states, ``model.lm_head`` gives logits (LLaDA2).
#: "ln_f": ``model.model`` applies ``transformer.ln_f`` and then its head; the scorer
#: replaces ``ln_f`` for one call with a module that keeps only the mask positions (LLaDA-8B).
HeadAccess = Literal["lm_head", "ln_f"]


@dataclass(frozen=True)
class DiffusionFamily:
    #: The token id that the model reads as "unknown, predict this token".
    mask_token_id: int
    #: "block-causal": a block attends to itself and to all earlier blocks.
    #: "bidirectional": each token attends to all tokens.
    attention: DiffusionAttention
    #: Tokens per block for "block-causal"; 0 for "bidirectional".
    block_size: int
    head: HeadAccess = "lm_head"


#: Keys are lowercase substrings of the model name or path.
DIFFUSION_FAMILIES: dict[str, DiffusionFamily] = {
    "llada2": DiffusionFamily(mask_token_id=156895, attention="block-causal", block_size=32, head="lm_head"),
    "ultrallada": DiffusionFamily(mask_token_id=126336, attention="bidirectional", block_size=0, head="ln_f"),
    "llada-8b": DiffusionFamily(mask_token_id=126336, attention="bidirectional", block_size=0, head="ln_f"),
}


def diffusion_family(name_or_path: str) -> DiffusionFamily | None:
    """Return the family of a model name, or None for a model that is not a known diffusion model."""

    name = name_or_path.lower()
    for key, family in DIFFUSION_FAMILIES.items():
        if key in name:
            return family
    return None


def load_diffusion_model(name_or_path: str, revision: str, dtype):
    """Load a diffusion model with its remote modeling code.

    Raises ValueError for a model that is not in DIFFUSION_FAMILIES.
    """

    if diffusion_family(name_or_path) is None:
        raise ValueError(f"{name_or_path!r} is not a known diffusion model family")
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        name_or_path, revision=revision, dtype=dtype, trust_remote_code=True,
    )


def block_causal_mask(length: int, block_size: int, device) -> torch.Tensor:
    """Return the additive block-causal mask, shape (1, 1, length, length).

    Block i attends to blocks 0..i and not to later blocks. A visible pair has
    the value 0 and a hidden pair has -inf. LLaDA2 ``generate`` makes the same
    mask, so the model reads the prompt as it does in training.
    """

    import torch

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    block = torch.arange(length, device=device) // block_size
    visible = block[None, :] <= block[:, None]
    mask = torch.zeros(length, length, device=device)
    mask.masked_fill_(~visible, float("-inf"))
    return mask[None, None]


def _keep_positions(inner: torch.nn.Module, positions: torch.Tensor) -> torch.nn.Module:
    """Return a module that applies `inner` only to the hidden states at one position per row."""

    import torch

    class _KeepPositions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner
            self.positions = positions

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            return self.inner(hidden[rows, self.positions.to(hidden.device)].unsqueeze(1))

    return _KeepPositions()


def _mask_logits(model, family: DiffusionFamily, input_ids, positions, model_kwargs) -> torch.Tensor:
    """Return the logits at ``positions`` (one per row), shape (batch, vocab).

    The function never makes the full (batch, length, vocab) logits.
    """

    import torch

    rows = torch.arange(input_ids.shape[0], device=input_ids.device)
    backbone = getattr(model, "model", None)
    if family.head == "lm_head":
        head = getattr(model, "lm_head", None)
        if backbone is None or head is None:
            raise ValueError("lm_head scoring requires model.model and model.lm_head")
        hidden = backbone(input_ids=input_ids, **model_kwargs)[0]
        return head(hidden[rows, positions.to(hidden.device)])
    if family.head == "ln_f":
        transformer = getattr(backbone, "transformer", None)
        if transformer is None or "ln_f" not in transformer:
            raise ValueError("ln_f scoring requires model.model.transformer['ln_f']")
        final_norm = transformer["ln_f"]
        transformer["ln_f"] = _keep_positions(final_norm, positions)
        try:
            logits = backbone(input_ids=input_ids, **model_kwargs).logits
        finally:
            transformer["ln_f"] = final_norm
        return logits[:, 0]
    raise ValueError(f"unknown head access {family.head!r}")


def score_masked_answer_batch(
    model, tokenizer, prompts: list[str], choice_values: list[list[str]], device,
    family: DiffusionFamily, formatter: PromptFormatter = PLAIN_FORMATTER,
    attention: str | None = None,
) -> list[CandidateScoringResult]:
    """Score single-token candidates at the first mask token after each prompt.

    Each prompt gets one forward pass. The function keeps the logits of the
    row's candidate ids at the answer mask, normalizes them and records the
    mass on the candidates before the normalization. ``attention`` replaces
    the attention type of the family when it is given.

    Block-causal rows are the prompt and then mask tokens up to a multiple of
    the block size, all in one batch. Bidirectional rows have no tail: rows
    of equal length go in one batch, and each other length gets its own pass.
    """

    import torch

    with torch.no_grad():
        return _score_masked_answer_batch(
            model, tokenizer, prompts, choice_values, device, family, formatter, attention,
        )


def _score_masked_answer_batch(
    model, tokenizer, prompts, choice_values, device, family, formatter, attention,
) -> list[CandidateScoringResult]:
    import torch

    from tabgym.core.inference import CandidateScoringResult, _sync_device

    if not prompts or len(prompts) != len(choice_values):
        raise ValueError("prompts and choice_values must be non-empty and aligned")
    mode = attention or family.attention
    if mode not in ("block-causal", "bidirectional"):
        raise ValueError(f"unknown attention type {mode!r}")
    if mode == "block-causal" and family.block_size <= 0:
        raise ValueError("block-causal attention requires a positive block_size")
    continuations = [
        [tokenizer.encode(formatter.continuation(str(value)), add_special_tokens=False) for value in values]
        for values in choice_values
    ]
    if any(not values for values in continuations):
        raise ValueError("choice_values cannot be empty")
    if any(len(tokens) != 1 for values in continuations for tokens in values):
        raise ValueError("masked scoring requires single-token candidates")

    prompt_ids = [
        tokenizer(formatter.wrap(prompt), add_special_tokens=formatter.add_special_tokens)["input_ids"]
        for prompt in prompts
    ]
    # The answer mask is the first token after the prompt.
    answer_positions = [len(ids) for ids in prompt_ids]

    if mode == "block-causal":
        # The tail after the prompt is mask tokens up to the end of the last
        # block. LLaDA2 ``generate`` uses this layout, so the answer mask sees
        # the neighbours that it sees in training. No pad token is necessary.
        length = max(answer_positions) + 1
        length = -(-length // family.block_size) * family.block_size
        dtype = getattr(model, "dtype", torch.float32)
        attention_mask = block_causal_mask(length, family.block_size, device).to(dtype)
        groups = [(list(range(len(prompts))), length, {"attention_mask": attention_mask})]
    else:
        # The LLaDA-8B attention ignores its attention bias, so a pad token is
        # always visible. Rows of equal length thus go in one batch with no pad.
        # A model that gets no mask builds a full bidirectional mask itself.
        order = sorted(range(len(prompts)), key=lambda index: answer_positions[index])
        groups = [
            (list(members), length + 1, {})
            for length, members in groupby(order, key=lambda index: answer_positions[index])
        ]

    _sync_device(device)
    started = perf_counter()
    answer_logits: dict[int, torch.Tensor] = {}
    for members, length, model_kwargs in groups:
        input_ids = torch.full((len(members), length), family.mask_token_id, dtype=torch.long)
        for row, index in enumerate(members):
            input_ids[row, : len(prompt_ids[index])] = torch.tensor(prompt_ids[index], dtype=torch.long)
        if "attention_mask" in model_kwargs:
            model_kwargs = {"attention_mask": model_kwargs["attention_mask"].expand(len(members), -1, -1, -1)}
        positions = torch.tensor([answer_positions[index] for index in members], device=device)
        logits = _mask_logits(model, family, input_ids.to(device), positions, model_kwargs)
        for row, index in enumerate(members):
            answer_logits[index] = logits[row]

    results = []
    for index, values in enumerate(continuations):
        ids = [tokens[0] for tokens in values]
        logp = torch.log_softmax(answer_logits[index].float(), dim=-1)
        selected = logp[ids]
        results.append((
            torch.softmax(selected, dim=-1).detach().cpu().numpy(),
            answer_positions[index], len(ids),
            float(torch.exp(torch.logsumexp(selected, dim=-1)).item()),
        ))
    _sync_device(device)
    elapsed_per_prompt = (perf_counter() - started) / len(prompts)
    return [
        CandidateScoringResult(
            probabilities=probabilities,
            prompt_token_count=prompt_length,
            candidate_token_count=candidate_count,
            forward_passes=1,
            elapsed_seconds=elapsed_per_prompt,
            option_mass=option_mass,
        )
        for probabilities, prompt_length, candidate_count, option_mass in results
    ]
