"""Model wrapper that runs latent chain-of-thought steps before the answer.

A latent step feeds the last hidden state at the final position back into the
model as the next input embedding. The training path replaces the placeholder
positions of a tokenized row with these states. The inference path appends
them to a cached prompt and then appends the answer marker.

The inference path does not ask the model for ``hidden_states``. That option
keeps the output of every layer for the whole prompt, about 43 GB for a
64k-token 27B prompt. A hook on the output head reads the final normed state
of the last position instead.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from collections.abc import Callable, Iterator

import torch


def latent_hidden_source(model: Any) -> Callable[[Any], torch.Tensor]:
    """Return the function that gives the state to feed back from an output.

    The function reads the last entry of ``hidden_states``. A forward call
    must set ``output_hidden_states=True`` to make it available.
    """

    del model
    return lambda outputs: outputs.hidden_states[-1]


@contextmanager
def last_head_input(model: Any) -> Iterator[dict[str, torch.Tensor]]:
    """Record the last position of the output head's input for each forward call.

    The head input is the final normed hidden state, the same state as
    ``hidden_states[-1]``. The dict holds it under ``"state"`` after a call.
    """

    captured: dict[str, torch.Tensor] = {}

    def grab(_module, args):
        captured["state"] = args[0][:, -1:]

    handle = model.get_output_embeddings().register_forward_pre_hook(grab)
    try:
        yield captured
    finally:
        handle.remove()


LATENT_ANSWER_MARKER = " Answer:"


def latent_answer_marker_ids(tokenizer: Any) -> list[int]:
    """The token ids that the wrapper appends after the latent steps.

    The plain formatter strips the leading newline of a completion, so the
    final-stage training text is ``Reasoning:[latent] Answer: X``.
    """

    return list(tokenizer.encode(LATENT_ANSWER_MARKER, add_special_tokens=False))


class LatentWrapper(torch.nn.Module):
    """Run ``latent_steps`` latent positions between the prompt and the answer."""

    def __init__(self, model: Any, *, latent_steps: int, answer_marker_ids: list[int]):
        super().__init__()
        self.model = model
        self.latent_steps = int(latent_steps)
        self.answer_marker_ids = [int(token) for token in answer_marker_ids]
        self._hidden = latent_hidden_source(model)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("model"), name)

    def forward(
        self, input_ids, attention_mask=None, latent_mask=None, logits_to_keep=0,
        use_cache=False, **kwargs,
    ):
        if isinstance(logits_to_keep, (list, tuple)):
            logits_to_keep = torch.tensor(logits_to_keep, dtype=torch.long, device=input_ids.device)
        if latent_mask is not None:
            return self._train_forward(input_ids, attention_mask, latent_mask, logits_to_keep, **kwargs)
        return self._infer_forward(input_ids, attention_mask, **kwargs)

    def _train_forward(self, input_ids, attention_mask, latent_mask, logits_to_keep, **kwargs):
        if input_ids.shape[0] != 1:
            raise ValueError("the latent training forward accepts one row per batch")
        kwargs.pop("return_dict", None)
        positions = torch.nonzero(latent_mask[0], as_tuple=False).flatten()
        steps = int(positions.numel())
        if steps == 0:
            return self.model(
                input_ids=input_ids, attention_mask=attention_mask,
                logits_to_keep=logits_to_keep, use_cache=False, return_dict=True, **kwargs,
            )
        start = int(positions[0])
        if int(positions[-1]) != start + steps - 1:
            raise ValueError("latent positions must be one contiguous block")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        embed = self.model.get_input_embeddings()
        prompt_embeds = embed(input_ids[:, :start])
        tail_embeds = embed(input_ids[:, start + steps:])
        states: list[torch.Tensor] = []
        for _ in range(steps):
            sequence = torch.cat([prompt_embeds, *states], dim=1)
            outputs = self.model(
                inputs_embeds=sequence, attention_mask=attention_mask[:, :sequence.shape[1]],
                output_hidden_states=True, logits_to_keep=1, use_cache=False, return_dict=True,
            )
            states.append(self._hidden(outputs)[:, -1:].to(prompt_embeds.dtype))
        sequence = torch.cat([prompt_embeds, *states, tail_embeds], dim=1)
        return self.model(
            inputs_embeds=sequence, attention_mask=attention_mask,
            logits_to_keep=logits_to_keep, use_cache=False, return_dict=True, **kwargs,
        )

    @torch.no_grad()
    def _infer_forward(self, input_ids, attention_mask, **kwargs):
        kwargs.pop("return_dict", None)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        # Positions count only real tokens, so a left-padded row gets the
        # positions of the same row alone.
        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        kwargs.pop("output_hidden_states", None)
        dtype = self.model.get_input_embeddings().weight.dtype
        batch = input_ids.shape[0]
        with last_head_input(self.model) as captured:
            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                logits_to_keep=1, use_cache=True, return_dict=True, **kwargs,
            )
            cache = outputs.past_key_values
            next_position = position_ids[:, -1:] + 1
            for _ in range(self.latent_steps):
                state = captured.pop("state")
                attention_mask = torch.cat([attention_mask, attention_mask.new_ones((batch, 1))], dim=1)
                outputs = self.model(
                    inputs_embeds=state.to(dtype), attention_mask=attention_mask,
                    position_ids=next_position, past_key_values=cache, logits_to_keep=1,
                    use_cache=True, return_dict=True,
                )
                cache = outputs.past_key_values
                next_position = next_position + 1
        marker = torch.tensor(
            [self.answer_marker_ids] * batch, dtype=input_ids.dtype, device=input_ids.device,
        )
        width = marker.shape[1]
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((batch, width))], dim=1)
        steps = torch.arange(width, device=input_ids.device).unsqueeze(0)
        outputs = self.model(
            input_ids=marker, attention_mask=attention_mask, position_ids=next_position + steps,
            past_key_values=cache, logits_to_keep=1, use_cache=True, return_dict=True,
        )
        outputs.logits = outputs.logits[:, -1:, :]
        return outputs


def batch_loop_difference(model: Any, tokenizer: Any, examples: list[Any], device: Any) -> float:
    """Score the examples in one batch and one at a time.

    Return the maximum absolute difference of the answer probabilities. A
    small value shows that left padding does not change the latent scores.
    """

    import numpy as np

    from tabgym.core.inference import score_single_token_values_batch

    prompts = [example.prompt for example in examples]
    choices = [list(example.answer_choices) for example in examples]
    batched = score_single_token_values_batch(model, tokenizer, prompts, choices, device)
    largest = 0.0
    for prompt, values, together in zip(prompts, choices, batched, strict=True):
        alone = score_single_token_values_batch(model, tokenizer, [prompt], [values], device)[0]
        gap = np.abs(np.asarray(together.probabilities) - np.asarray(alone.probabilities))
        largest = max(largest, float(gap.max()))
    return largest


@torch.no_grad()
def train_infer_difference(model: LatentWrapper, tokenizer: Any, examples: list[Any], device: Any,
                           max_length: int = 1 << 17) -> float:
    """Compare the training path with the cached inference path at the answer position.

    Each example becomes a final-stage training row (``latent_steps``
    placeholders and the answer marker). The training forward gets the
    ``latent_mask`` and keeps the logits at the last marker token. The
    inference forward gets the prompt tokens of the same row. Return the
    maximum absolute difference of the two logit vectors.
    """

    from tabgym.core.targets import TaskType
    from tabgym.post_training.latent import LATENT_MASK_KEY
    from tabgym.post_training.records import SFTRecord

    steps = model.latent_steps
    if steps < 1:
        raise ValueError("the training path has no latent positions at latent_steps=0")
    marker = model.answer_marker_ids
    largest = 0.0
    for example in examples:
        record = SFTRecord(
            episode_id="check", prompt=example.prompt,
            completion="\nAnswer: " + str(list(example.answer_choices)[0]),
            task_type=TaskType.CLASSIFICATION, answer_weighting="answer_mean", latent_steps=steps,
        )
        row = record.tokenized(tokenizer, max_length=max_length)
        ids = list(row["input_ids"])
        at = row[LATENT_MASK_KEY].index(1)
        answer = at + steps + len(marker) - 1
        if ids[at + steps:answer + 1] != marker:
            raise ValueError("the training row does not hold the answer marker after the latent positions")
        def tensor(values):
            return torch.tensor([values], device=device)

        train = model(
            input_ids=tensor(ids), attention_mask=tensor(row["attention_mask"]),
            latent_mask=tensor(row[LATENT_MASK_KEY]),
            logits_to_keep=torch.tensor([answer], device=device),
        ).logits[:, -1].float()
        prompt = tensor(ids[:at])
        infer = model(input_ids=prompt, attention_mask=torch.ones_like(prompt)).logits[:, -1].float()
        largest = max(largest, float((train - infer).abs().max()))
    return largest


def _check_main(argv: list[str] | None = None) -> None:
    """Load a latent adapter and print the batch-against-loop difference."""

    import argparse
    from itertools import islice
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tabgym.benchmark.job import load_exported_adapter
    from tabgym.benchmark.task_metrics import is_latent_prompt
    from tabgym.post_training.materialize import iter_rendered_examples

    parser = argparse.ArgumentParser(prog="python -m tabgym.post_training.latent_model")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="compare batched and one-by-one latent scores")
    check.add_argument("--adapter", required=True, help="adapter directory, for example stage-3/final")
    check.add_argument("--examples", required=True, help="rendered latent corpus directory")
    check.add_argument("--limit", type=int, default=8)
    check.add_argument("--base", default="Qwen/Qwen3.5-9B")
    check.add_argument("--revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    check.add_argument(
        "--latent-steps", type=int, default=None,
        help="latent steps; the default reads stage_record.json next to the adapter",
    )
    check.add_argument(
        "--bare", action="store_true",
        help="score the unwrapped model on plain prompts (prompt + ' Answer:') as the reference",
    )
    check.add_argument(
        "--train-vs-infer", action="store_true",
        help="compare the training-path logits at the answer position with the cached inference path",
    )
    args = parser.parse_args(argv)
    if args.bare and args.train_vs_infer:
        parser.error("--train-vs-infer needs latent steps; it does not go with --bare")

    steps = 0 if args.bare else args.latent_steps
    if steps is None:
        record = Path(args.adapter).parent / "stage_record.json"
        if not record.exists():
            parser.error(f"no --latent-steps and no {record}")
        steps = int(json.loads(record.read_text())["latent_steps"])
    examples = [
        example for example in iter_rendered_examples(args.examples) if is_latent_prompt(example)
    ]
    examples = list(islice(examples, args.limit))
    if not examples:
        parser.error(f"no latent prompts in {args.examples}")
    training = SimpleNamespace(
        base_model_name_or_path=args.base, model_revision=args.revision,
        sft=SimpleNamespace(runtime=SimpleNamespace(bf16=True)), grpo=None,
    )
    model, tokenizer = load_exported_adapter(training, args.adapter, latent_steps=steps)
    if args.bare:
        # The plain prompt is the latent prompt with the answer marker that
        # the wrapper appends, so both modes score the same text.
        examples = [
            SimpleNamespace(prompt=example.prompt + LATENT_ANSWER_MARKER, answer_choices=example.answer_choices)
            for example in examples
        ]
    elif steps == 0:
        # The loader wraps only for positive steps. Stage 0 still scores
        # latent prompts through a wrapper with no latent positions.
        model = LatentWrapper(
            model, latent_steps=0, answer_marker_ids=latent_answer_marker_ids(tokenizer),
        )
    model.eval()
    device = next(model.parameters()).device
    if args.train_vs_infer:
        if steps < 1:
            parser.error("--train-vs-infer needs latent steps above zero")
        difference = train_infer_difference(model, tokenizer, examples, device)
        print(f"mode=train_vs_infer latent_steps={steps} examples={len(examples)} "
              f"max_abs_logit_diff={difference:.3e}")
        return
    difference = batch_loop_difference(model, tokenizer, examples, device)
    mode = "bare" if args.bare else f"latent_steps={steps}"
    print(f"mode={mode} examples={len(examples)} max_abs_prob_diff={difference:.3e}")


if __name__ == "__main__":
    _check_main()
