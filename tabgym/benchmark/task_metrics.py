"""Task metrics evaluated on immutable rendered episodes after training."""

from __future__ import annotations

import functools
import math
import re
from collections import Counter, defaultdict
from time import perf_counter
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np

from tabgym.benchmark.regression_decoding import RegressionDecoding
from tabgym.core.inference import (
    score_single_token_values_batch, score_token_sequences, score_values_with_metadata,
)
from tabgym.prompting.prompt_format import PLAIN_FORMATTER, PromptFormatter
from tabgym.core.targets import BIN_COUNT, AnswerTransform, TaskType, bin_centres, is_bin_transform
from tabgym.post_training.records import ANSWER_MARKER, REASONING_MARKER, RenderedTrainingExample
from tabgym.post_training.rewards import extract_final_answer


#: Leading whitespace of any kind: a generating model often opens with a blank
#: line ("\n\n47"), and refusing that scored 85% of an untrained base model's
#: regression answers as parse failures. Prose before the number still fails.
_NUMBER = re.compile(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")


_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>", re.S)


def parse_number(text: str) -> float | None:
    """Parse the number that opens the text after the final Answer marker.

    A closed ``<think>...</think>`` block at the start is the model's own
    reasoning and is skipped; the number must open what follows. An unclosed
    block means the budget ran out before an answer, which is a parse failure.
    """

    text = _THINK_BLOCK.sub("", text, count=1)
    candidate = text.rsplit("Answer:", 1)[-1]
    match = _NUMBER.match(candidate)
    if match is None:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def _model_device(model: Any):
    import torch

    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


def _split_generated(
    tokenizer: Any, generated_ids: Any,
) -> tuple[str, int, bool]:
    """Decode one completion and report its real length and whether it ended.

    Batched generation pads finished sequences out to the longest one, so the
    raw slice length overstates how much was generated. A completion that never
    produced EOS hit the token budget: for a rationale that means the answer line
    was cut off, which must be reported as truncation rather than scored as a
    wrong answer.
    """

    ids = generated_ids.tolist()
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and eos in ids:
        count = ids.index(eos) + 1
        truncated = False
    else:
        count = len(ids)
        truncated = True
    text = tokenizer.decode(generated_ids[:count], skip_special_tokens=True)
    return text, count, truncated


def _timed_generate(
    model: Any, tokenizer: Any, inputs: dict[str, Any], device: Any, max_new_tokens: int,
) -> tuple[Any, float]:
    """Greedy `model.generate`, timed with CUDA synchronized on both sides."""

    import torch

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.synchronize(device)
    return output, perf_counter() - started


def _generation_runtime(
    prompt_token_count: int, generated_token_count: int, truncated: bool, seconds: float,
) -> dict[str, Any]:
    return {
        "prompt_token_count": int(prompt_token_count),
        "generated_token_count": generated_token_count,
        "truncated": truncated,
        "inference_seconds": seconds,
        "inference_forward_passes": 1,
    }


def _generate_text(
    model: Any, tokenizer: Any, prompt: str, max_new_tokens: int,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> tuple[str, dict[str, Any]]:
    inputs = tokenizer(
        formatter.wrap(prompt), return_tensors="pt", add_special_tokens=formatter.add_special_tokens,
    )
    device = _model_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    output, elapsed = _timed_generate(model, tokenizer, inputs, device, max_new_tokens)
    prompt_length = inputs["input_ids"].shape[1]
    generated, count, truncated = _split_generated(tokenizer, output[0, prompt_length:])
    return generated, _generation_runtime(prompt_length, count, truncated, elapsed)


def _generate_texts_batch(
    model: Any, tokenizer: Any, prompts: Sequence[str], max_new_tokens: int,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> list[tuple[str, dict[str, Any]]]:
    """Greedily decode a left-padded prompt batch."""

    if not prompts:
        return []
    device = _model_device(model)
    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(
            [formatter.wrap(prompt) for prompt in prompts], return_tensors="pt", padding=True,
            add_special_tokens=formatter.add_special_tokens,
        )
    finally:
        tokenizer.padding_side = original_padding_side
    inputs = {key: value.to(device) for key, value in inputs.items()}
    attention_mask = inputs.get("attention_mask")
    prompt_lengths = (
        attention_mask.sum(dim=1).tolist()
        if attention_mask is not None
        else [inputs["input_ids"].shape[1]] * len(prompts)
    )
    input_width = int(inputs["input_ids"].shape[1])
    output, elapsed = _timed_generate(model, tokenizer, inputs, device, max_new_tokens)
    elapsed_per_prompt = elapsed / len(prompts)
    results = []
    for index, prompt_length in enumerate(prompt_lengths):
        generated, count, truncated = _split_generated(tokenizer, output[index, input_width:])
        results.append((
            generated,
            _generation_runtime(prompt_length, count, truncated, elapsed_per_prompt),
        ))
    return results


def _generate_number(
    model: Any, tokenizer: Any, prompt: str, max_new_tokens: int,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> tuple[float | None, str, dict[str, Any]]:
    generated, runtime = _generate_text(model, tokenizer, prompt, max_new_tokens, formatter=formatter)
    return parse_number(generated), generated, runtime


def _generate_numbers_batch(
    model: Any, tokenizer: Any, prompts: Sequence[str], max_new_tokens: int,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> list[tuple[float | None, str, dict[str, Any]]]:
    """Greedily generate numeric answers for a left-padded prompt batch."""

    return [
        (parse_number(generated), generated, runtime)
        for generated, runtime in _generate_texts_batch(
            model, tokenizer, prompts, max_new_tokens, formatter=formatter,
        )
    ]


def is_reasoning_prompt(example: RenderedTrainingExample) -> bool:
    """A prompt ending at the reasoning marker is evaluated by decoding."""

    return example.prompt.endswith(REASONING_MARKER)


LATENT_QUERY_MARKER = "[Query row]\n"


def latent_steps_of(model: Any) -> int | None:
    """The number of latent steps of a latent wrapper, None for any other model.

    A wrapper with 0 steps is still a wrapper: the stage 0 of the curriculum
    scores latent prompts with it.
    """

    steps = getattr(model, "latent_steps", None)
    return None if steps is None else int(steps)


def is_latent_prompt(example: RenderedTrainingExample) -> bool:
    """A natural-v2 prompt that ends at the reasoning marker is a latent prompt.

    The row-causal CoT prompt also ends at the marker but has no query row
    block. The prompt text is the only local evidence of the template.
    """

    return is_reasoning_prompt(example) and LATENT_QUERY_MARKER in example.prompt


def _uses_latent_path(model: Any, example: RenderedTrainingExample) -> bool:
    """True when the example goes through the latent scorer.

    A latent prompt needs a latent wrapper (any step count). Any other prompt
    needs a model that is not a wrapper. Regression is not available on a
    wrapper.
    """

    is_wrapper = latent_steps_of(model) is not None
    if is_latent_prompt(example) != is_wrapper:
        raise ValueError("latent render and model disagree")
    if is_wrapper and example.source_episode.task_type != TaskType.CLASSIFICATION:
        raise ValueError("latent render and model disagree: regression is not supported")
    return is_wrapper


def _score_latent(model, tokenizer, pairs, device, formatter) -> list[dict[str, Any]]:
    """Score latent prompts in one batch, with the pass count of the latent steps.

    The scorer is single-token only. A render with multi-token answer choices
    raises a ValueError.
    """

    try:
        scores = score_single_token_values_batch(
            model, tokenizer, [example.prompt for example in pairs],
            [_answer_symbols(example) for example in pairs], device, formatter=formatter,
        )
    except ValueError as error:
        if "single-token" not in str(error):
            # Another fault, for example a CPU tensor in a GPU kernel.
            raise
        raise ValueError(
            "latent scoring needs single-token answers; "
            "this render has multi-token answer choices"
        ) from error
    rows = []
    for example, scoring in zip(pairs, scores, strict=True):
        row = _classification_prediction(example, scoring)
        row["inference_forward_passes"] = latent_steps_of(model) + 2
        rows.append(row)
    return rows


_GENERATED_ANSWER_LINE = re.compile(r"(?m)^[\t ]*Answer[\t ]*:")


def _rationale_prefix(prompt: str, generated: str) -> str:
    """The prompt plus the model's own rationale, re-ended at the answer marker.

    Scoring the class symbols here conditions on what the model actually wrote,
    so ROC AUC and log loss describe the CoT policy rather than a continuation
    it was never trained to produce.
    """

    matches = list(_GENERATED_ANSWER_LINE.finditer(generated))
    rationale = generated[: matches[-1].start()] if matches else generated
    return prompt + rationale.rstrip() + ANSWER_MARKER


def _answer_symbols(example: RenderedTrainingExample) -> list[str]:
    """The answer strings this rendering wrote, in `class_choices` order.

    Read from the rendered example, never from `source.label_to_symbol`: a
    name-encoded corpus answers with class values, and scoring its letters would
    measure a continuation the prompt never offered.
    """

    return example.answer_choices


def _reasoning_classification_prediction(
    model: Any,
    tokenizer: Any,
    example: RenderedTrainingExample,
    generated: tuple[str, dict[str, Any]],
    device: Any,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> dict[str, Any]:
    if formatter.format != "plain":
        raise ValueError("reasoning (CoT) evaluation is only supported with the plain prompt format")
    text, runtime = generated
    source = example.source_episode
    symbols = _answer_symbols(example)
    # The reward grammar accepts a bare one-line completion for the direct arm.
    # A rationale must name its answer explicitly, so only an `Answer:` line
    # counts here; a rationale cut off before it is a parse failure.
    answer = extract_final_answer(text) if _GENERATED_ANSWER_LINE.search(text) else None
    # Refused above under a chat formatter: the rationale would otherwise be
    # re-wrapped into the user turn instead of continuing the assistant turn.
    scoring = score_values_with_metadata(
        model, tokenizer, _rationale_prefix(example.prompt, text), symbols, device,
        formatter=formatter,
    )
    row = _classification_prediction(example, scoring)
    parsed = answer is not None and answer in symbols
    if parsed:
        predicted = symbols.index(answer)
        row["prediction"] = symbols[predicted]
        row["predicted_label"] = source.class_choices[predicted]
    row.update({
        "generated_answer": answer,
        "parsed": parsed,
        "truncated": bool(runtime["truncated"]),
        "raw_completion": text,
        "generated_token_count": runtime["generated_token_count"],
        "inference_forward_passes": scoring.forward_passes + runtime["inference_forward_passes"],
        "inference_seconds": scoring.elapsed_seconds + runtime["inference_seconds"],
    })
    return row


def _classification_prediction(example, scoring) -> dict[str, Any]:
    source = example.source_episode
    symbols = _answer_symbols(example)
    probabilities = scoring.probabilities
    gold = symbols.index(example.gold_answer)
    predicted = int(np.argmax(probabilities))
    support_counts = Counter(source.support_targets)
    support_metadata_available = bool(source.support_targets)
    probabilities_by_label = {
        label: float(probability)
        for label, probability in zip(source.class_choices, probabilities, strict=True)
    }
    return {
        "episode_id": source.episode_id,
        "table_id": source.table_id,
        "source_family_id": source.source_family_id,
        "task_type": source.task_type.value,
        "query_row_id": source.query_row_id,
        "support_row_ids": list(source.support_row_ids),
        "support_set_seed": getattr(source, "episode_seed", None),
        "support_size": len(source.support_row_ids),
        "class_choices": list(source.class_choices),
        "label_to_symbol": dict(source.label_to_symbol),
        "label_to_answer": example.answer_by_label,
        "gold_label": source.query_target,
        "predicted_label": source.class_choices[predicted],
        "gold": symbols[gold],
        "prediction": symbols[predicted],
        "probabilities": {
            symbol: float(probability)
            for symbol, probability in zip(symbols, probabilities, strict=True)
        },
        "probabilities_by_label": probabilities_by_label,
        "support_label_metadata_available": support_metadata_available,
        "support_class_counts": (
            {label: support_counts.get(label, 0) for label in source.class_choices}
            if support_metadata_available else None
        ),
        "represented_class_count": (
            len(support_counts) if support_metadata_available else None
        ),
        "missing_classes": (
            [
                label for label in source.class_choices
                if support_counts.get(label, 0) == 0
            ]
            if support_metadata_available else None
        ),
        "prompt_token_count": scoring.prompt_token_count,
        "candidate_token_count": scoring.candidate_token_count,
        "inference_forward_passes": scoring.forward_passes,
        "inference_seconds": scoring.elapsed_seconds,
        # Mass on the declared options before renormalizing. Low values mean
        # the model was not answering in the required format, which the
        # renormalized probability vector would otherwise hide.
        "option_mass": scoring.option_mass,
    }


def _regression_prediction(example, generated, *, prediction: float | None = None) -> dict[str, Any]:
    source = example.source_episode
    transformed, raw, runtime = generated
    gold = float(source.query_target)
    # The parsed answer is in the rendering's answer space (raw, support units,
    # a bin index or a mantissa); the prediction is in target units. A caller
    # that already holds the target-unit value (the expected-bin readout, whose
    # answer-space value is a continuous z and not an index) passes it.
    if prediction is None and transformed is not None:
        prediction = AnswerTransform(getattr(example, "answer_transform", "")).invert(
            transformed, loc=source.regression_fallback, scale=source.regression_scale,
        )
    # The frozen support median is the declared fallback for unparseable output.
    effective = float(source.regression_fallback) if prediction is None else prediction
    return {
        "episode_id": source.episode_id,
        "table_id": source.table_id,
        "source_family_id": source.source_family_id,
        "task_type": source.task_type.value,
        "query_row_id": source.query_row_id,
        "support_row_ids": list(source.support_row_ids),
        "support_set_seed": getattr(source, "episode_seed", None),
        "support_size": len(source.support_row_ids),
        "gold": gold,
        "prediction": prediction,
        "effective_prediction": effective,
        "parsed": prediction is not None,
        "raw_completion": raw,
        "answer_transform": getattr(example, "answer_transform", ""),
        "transformed_prediction": transformed,
        "regression_scale": float(source.regression_scale),
        "regression_fallback": float(source.regression_fallback),
        **runtime,
    }


#: The answer strings of the bins100 transform, in the order of the bin centres.
BIN_STRINGS = tuple(f"{index:02d}" for index in range(BIN_COUNT))


def _reads_expected_bin(example: RenderedTrainingExample, decoding: RegressionDecoding | None) -> bool:
    """True if this regression example gets the expected-bin readout.

    A corpus can hold bins100 examples and other regression examples. Only the
    bins100 examples have a distribution over bin strings, so the other
    examples keep the greedy answer.
    """

    if decoding is None or decoding.is_greedy:
        return False
    if decoding.mode != "expected_bin":
        raise ValueError(
            f"the transformers engine reads greedy or expected_bin, not {decoding.mode}; "
            "score a sampled readout with vLLM"
        )
    return is_bin_transform(getattr(example, "answer_transform", ""))


def _expected_bin_prediction(example: RenderedTrainingExample, scoring) -> dict[str, Any]:
    """The prediction row of one bins100 example from the probabilities of the 100 bin strings.

    The row has the fields of the vLLM expected-bin row, and ``mode_prediction``:
    the centre of the most probable bin in target units, which is the answer
    that the greedy readout gives when the model writes a bin string.
    """

    probabilities = np.asarray(scoring.probabilities, dtype=np.float64)
    centres = bin_centres(example.answer_transform)
    expected_z = float(np.dot(probabilities, centres))
    mode = int(np.argmax(probabilities))
    source = example.source_episode
    scale, fallback = float(source.regression_scale), float(source.regression_fallback)
    runtime = _generation_runtime(
        scoring.prompt_token_count, scoring.candidate_token_count // len(BIN_STRINGS), False,
        scoring.elapsed_seconds,
    )
    runtime.update({
        "decoding": "expected_bin",
        "inference_forward_passes": scoring.forward_passes,
        "option_mass": scoring.option_mass,
        "bin_probabilities": [float(p) for p in probabilities],
        "expected_z": expected_z,
        "mode_prediction": float(centres[mode]) * scale + fallback,
    })
    return _regression_prediction(
        example, (expected_z, BIN_STRINGS[mode], runtime), prediction=expected_z * scale + fallback,
    )


def _score_bin_strings(model, tokenizer, example, device, formatter: PromptFormatter):
    """Score the 100 bin strings of one example; a bin string can have several tokens."""

    prompt_ids = tokenizer(
        formatter.wrap(example.prompt), add_special_tokens=formatter.add_special_tokens,
    ).input_ids
    sequences = [
        tuple(tokenizer.encode(formatter.continuation(text), add_special_tokens=False))
        for text in BIN_STRINGS
    ]
    try:
        return score_token_sequences(model, prompt_ids, sequences, device)
    except RuntimeError as error:
        # Out of memory with the copies of the prompt cache: read each prefix
        # with a full forward pass.
        _recover_from_oom(error, model)
        return score_token_sequences(model, prompt_ids, sequences, device, reuse_cache=False)


def _predict_expected_bins(
    model, tokenizer, examples: Sequence[RenderedTrainingExample], device,
    formatter: PromptFormatter, *, batched: bool,
) -> list[dict[str, Any]]:
    """Expected-bin rows of bins100 examples.

    With ``batched`` and one-token bin strings, one forward pass scores the
    batch. Bin strings of several tokens, and a batch that does not fit in
    memory, go one example at a time.
    """

    def one_at_a_time():
        return [_score_bin_strings(model, tokenizer, example, device, formatter) for example in examples]

    if batched and len(examples) > 1:
        try:
            scores = score_single_token_values_batch(
                model, tokenizer, [example.prompt for example in examples],
                [list(BIN_STRINGS)] * len(examples), device, formatter=formatter,
            )
        except ValueError:
            scores = one_at_a_time()
        except RuntimeError as error:
            _recover_from_oom(error, model)
            scores = one_at_a_time()
    else:
        scores = one_at_a_time()
    return [_expected_bin_prediction(example, scoring) for example, scoring in zip(examples, scores, strict=True)]


def _refuse_image_markers(examples: Sequence[RenderedTrainingExample]) -> None:
    """Refuse a prompt with an image marker. The text scorer must not read a marker as text."""

    for example in examples:
        if "<image:" in example.prompt:
            raise ValueError(
                f"episode {example.source_episode.episode_id} has an image marker; "
                "score image renders with image_root set"
            )


def _predict_image_examples(
    model: Any,
    processor: Any,
    examples: Sequence[RenderedTrainingExample],
    *,
    batch_size: int,
    image_root: Path,
) -> list[dict[str, Any]]:
    """Score plain classification examples with images through the model processor."""

    from tabgym.benchmark.vision_scoring import score_image_prompts_batch

    for example in examples:
        if example.source_episode.task_type != TaskType.CLASSIFICATION or is_reasoning_prompt(example):
            raise ValueError(
                f"episode {example.source_episode.episode_id}: image scoring supports "
                "plain classification only"
            )
    model.eval()
    device = _model_device(model)
    # The same length order as the text path keeps the padding small.
    order = sorted(range(len(examples)), key=lambda index: len(examples[index].prompt))
    ordered: list[dict[str, Any] | None] = [None] * len(examples)
    for start in range(0, len(order), batch_size):
        chunk_indices = order[start : start + batch_size]
        chunk = [examples[index] for index in chunk_indices]
        prompts = [example.prompt for example in chunk]
        values = [_answer_symbols(example) for example in chunk]
        try:
            scores = score_image_prompts_batch(model, processor, prompts, values, image_root, device)
        except RuntimeError as error:
            _recover_from_oom(error, model)
            scores = [
                score_image_prompts_batch(model, processor, [prompt], [candidates], image_root, device)[0]
                for prompt, candidates in zip(prompts, values, strict=True)
            ]
        for index, example, scoring in zip(chunk_indices, chunk, scores, strict=True):
            ordered[index] = _classification_prediction(example, scoring)
    return ordered  # type: ignore[return-value]


def refuse_non_diffusion_examples(examples: Sequence[RenderedTrainingExample]) -> None:
    """Refuse a regression or reasoning example. The diffusion scorer reads one masked answer token."""

    for example in examples:
        source = example.source_episode
        if source.task_type != TaskType.CLASSIFICATION or is_reasoning_prompt(example):
            raise ValueError(f"{source.table_id}: diffusion scoring supports plain classification only")


def _predict_diffusion_examples(
    model: Any,
    tokenizer: Any,
    examples: Sequence[RenderedTrainingExample],
    *,
    batch_size: int,
    family: Any,
    attention: str | None,
    formatter: PromptFormatter,
) -> list[dict[str, Any]]:
    """Score plain classification examples at one masked answer token of a diffusion model."""

    from tabgym.benchmark import diffusion_scoring

    refuse_non_diffusion_examples(examples)
    _refuse_image_markers(examples)
    model.eval()
    device = _model_device(model)
    # The same length order as the text path. Rows of equal length go in one
    # forward pass for the bidirectional family.
    order = sorted(range(len(examples)), key=lambda index: len(examples[index].prompt))
    ordered: list[dict[str, Any] | None] = [None] * len(examples)
    for start in range(0, len(order), batch_size):
        chunk_indices = order[start : start + batch_size]
        chunk = [examples[index] for index in chunk_indices]
        prompts = [example.prompt for example in chunk]
        values = [_answer_symbols(example) for example in chunk]
        try:
            scores = diffusion_scoring.score_masked_answer_batch(
                model, tokenizer, prompts, values, device, family, formatter, attention=attention,
            )
        except RuntimeError as error:
            _recover_from_oom(error, model)
            scores = [
                diffusion_scoring.score_masked_answer_batch(
                    model, tokenizer, [prompt], [candidates], device, family, formatter,
                    attention=attention,
                )[0]
                for prompt, candidates in zip(prompts, values, strict=True)
            ]
        for index, example, scoring in zip(chunk_indices, chunk, scores, strict=True):
            ordered[index] = _classification_prediction(example, scoring)
    return ordered  # type: ignore[return-value]


def _autocast_float32_weights(function):
    """Score a model with float32 weights on CUDA under bf16 autocast.

    A run with ``model_dtype: float32`` trains under bf16 autocast, so its task
    evaluation uses the same numerics. Without autocast, SDPA in float32 takes
    the math path and builds the full attention matrix of a long prompt.
    """

    @functools.wraps(function)
    def wrapper(model, *args, **kwargs):
        import contextlib

        import torch

        parameter = next(model.parameters(), None) if hasattr(model, "parameters") else None
        float32_cuda = (
            parameter is not None and parameter.dtype == torch.float32 and parameter.device.type == "cuda"
        )
        context = torch.autocast("cuda", dtype=torch.bfloat16) if float32_cuda else contextlib.nullcontext()
        with context:
            return function(model, *args, **kwargs)

    return wrapper


@_autocast_float32_weights
def predict_rendered_examples(
    model: Any,
    tokenizer: Any,
    examples: Sequence[RenderedTrainingExample],
    *,
    max_regression_new_tokens: int = 16,
    max_reasoning_new_tokens: int = 1024,
    formatter: PromptFormatter = PLAIN_FORMATTER,
    regression_decoding: RegressionDecoding | None = None,
) -> list[dict[str, Any]]:
    """Run inference and return self-contained, auditable prediction rows.

    ``regression_decoding`` is the readout of the regression examples: greedy
    (the default) or ``expected_bin``, which applies to the bins100 examples.
    """

    _refuse_image_markers(examples)
    model.eval()
    device = _model_device(model)
    predictions: list[dict[str, Any]] = []

    for example in examples:
        source = example.source_episode
        if _uses_latent_path(model, example):
            predictions.extend(_score_latent(model, tokenizer, [example], device, formatter))
        elif source.task_type == TaskType.CLASSIFICATION and is_reasoning_prompt(example):
            generated = _generate_text(
                model, tokenizer, example.prompt, max_reasoning_new_tokens, formatter=formatter,
            )
            predictions.append(
                _reasoning_classification_prediction(
                    model, tokenizer, example, generated, device, formatter=formatter,
                )
            )
        elif source.task_type == TaskType.CLASSIFICATION:
            # The rendered prompt already ends at ANSWER_MARKER, so the scored
            # continuation is exactly the completion the model was trained on.
            scoring = score_values_with_metadata(
                model, tokenizer, example.prompt, _answer_symbols(example), device,
                formatter=formatter,
            )
            predictions.append(_classification_prediction(example, scoring))
        elif _reads_expected_bin(example, regression_decoding):
            predictions.extend(_predict_expected_bins(
                model, tokenizer, [example], device, formatter, batched=False,
            ))
        else:
            generated = _generate_number(
                model, tokenizer, example.prompt, max_regression_new_tokens, formatter=formatter,
            )
            predictions.append(_regression_prediction(example, generated))

    return predictions


def _recover_from_oom(error: RuntimeError, model: Any = None) -> None:
    """Re-raise anything but a CUDA OOM; on OOM free the cache so the caller can retry unbatched.

    With more than one process and an FSDP model, the function re-raises an OOM
    too. A model with no FSDP module (the rank-0 step-0 evaluation) gets the
    retry. Without a model, the function treats the model as an FSDP model.

    cuDNN reports a failed workspace allocation as "unable to find an engine", so
    that message is also an OOM here. A batch of long prompts can also make a
    tensor too large for 32-bit indexing (the Qwen3.5 DeltaNet convolution at
    batch 4 and 64k tokens raises "canUse32BitIndexMath"). One prompt at a time
    stays under that limit, so this error also gets the unbatched retry.
    """

    message = str(error).lower()
    retryable = ("out of memory", "unable to find an engine", "canuse32bitindexmath")
    if not any(marker in message for marker in retryable):
        raise error
    from tabgym.post_training.distributed import holds_fsdp, world_size

    if world_size() > 1 and (model is None or holds_fsdp(model)):
        # Under FSDP each forward pass is collective. A retry on one rank only
        # changes the count of forward passes on that rank and stops the job.
        raise error
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@_autocast_float32_weights
def predict_rendered_examples_batched(
    model: Any,
    tokenizer: Any,
    examples: Sequence[RenderedTrainingExample],
    *,
    batch_size: int = 2,
    max_regression_new_tokens: int = 16,
    max_reasoning_new_tokens: int = 1024,
    formatter: PromptFormatter = PLAIN_FORMATTER,
    processor: Any = None,
    image_root: Path | None = None,
    diffusion_family: Any = None,
    attention: str | None = None,
    regression_decoding: RegressionDecoding | None = None,
) -> list[dict[str, Any]]:
    """Exact ordered inference with small task-homogeneous GPU batches.

    ``regression_decoding`` is the readout of the regression examples: greedy
    (the default) or ``expected_bin``, which applies to the bins100 examples.

    With `image_root` set, all examples go to the image scorer, which reads the
    images from `image_root` through `processor`. It accepts plain
    classification only.

    With `diffusion_family` set, all examples go to the masked-answer scorer of
    a diffusion model (tabgym.benchmark.diffusion_scoring). `attention`
    replaces the attention type of the family when it is given. This scorer
    also accepts plain classification only.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if diffusion_family is not None:
        if image_root is not None:
            raise ValueError("diffusion scoring does not read images")
        return _predict_diffusion_examples(
            model, tokenizer, examples, batch_size=batch_size, family=diffusion_family,
            attention=attention, formatter=formatter,
        )
    if image_root is not None:
        if processor is None:
            raise ValueError("image_root needs a processor")
        if formatter.format != "plain":
            raise ValueError("image scoring supports prompt_format 'plain' only")
        return _predict_image_examples(
            model, processor, examples, batch_size=batch_size, image_root=Path(image_root),
        )
    _refuse_image_markers(examples)
    if batch_size == 1:
        return predict_rendered_examples(
            model, tokenizer, examples,
            max_regression_new_tokens=max_regression_new_tokens,
            max_reasoning_new_tokens=max_reasoning_new_tokens,
            formatter=formatter,
            regression_decoding=regression_decoding,
        )
    model.eval()
    device = _model_device(model)
    latent_flags = [_uses_latent_path(model, example) for example in examples]
    # Batches are formed over examples ordered by task, prompt kind and prompt
    # length, so a batch holds prompts of similar length and padding stays
    # small; a 2k-token k=4 prompt padded to a 12k-token neighbour would cost
    # six forward passes' worth of compute for one. Results are written back
    # in the caller's order, so the artifact is unchanged by the ordering.
    order = sorted(
        range(len(examples)),
        key=lambda index: (
            str(examples[index].source_episode.task_type),
            is_reasoning_prompt(examples[index]),
            latent_flags[index],
            len(examples[index].prompt),
        ),
    )
    ordered_predictions: list[dict[str, Any] | None] = [None] * len(examples)
    for start in range(0, len(order), batch_size):
        chunk_indices = order[start : start + batch_size]
        chunk = [examples[index] for index in chunk_indices]
        chunk_predictions: list[dict[str, Any] | None] = [None] * len(chunk)
        latent = [
            (index, example) for index, example in enumerate(chunk)
            if latent_flags[chunk_indices[index]]
        ]
        if latent:
            try:
                latent_rows = _score_latent(
                    model, tokenizer, [example for _, example in latent], device, formatter,
                )
            except RuntimeError as error:
                _recover_from_oom(error, model)
                latent_rows = [
                    _score_latent(model, tokenizer, [example], device, formatter)[0]
                    for _, example in latent
                ]
            for (index, _), row in zip(latent, latent_rows, strict=True):
                chunk_predictions[index] = row
        reasoning = [
            (index, example) for index, example in enumerate(chunk)
            if example.source_episode.task_type == TaskType.CLASSIFICATION
            and is_reasoning_prompt(example) and not latent_flags[chunk_indices[index]]
        ]
        if reasoning:
            try:
                generated = _generate_texts_batch(
                    model, tokenizer, [example.prompt for _, example in reasoning],
                    max_reasoning_new_tokens, formatter=formatter,
                )
            except RuntimeError as error:
                _recover_from_oom(error, model)
                generated = [
                    _generate_text(
                        model, tokenizer, example.prompt, max_reasoning_new_tokens,
                        formatter=formatter,
                    )
                    for _, example in reasoning
                ]
            for (index, example), result in zip(reasoning, generated, strict=True):
                chunk_predictions[index] = _reasoning_classification_prediction(
                    model, tokenizer, example, result, device, formatter=formatter,
                )
        classification = [
            (index, example) for index, example in enumerate(chunk)
            if example.source_episode.task_type == TaskType.CLASSIFICATION
            and not is_reasoning_prompt(example)
        ]
        if classification:
            values = [_answer_symbols(example) for _, example in classification]

            def score_one_at_a_time() -> list[Any]:
                return [
                    score_values_with_metadata(
                        model, tokenizer, example.prompt, candidates, device,
                        formatter=formatter,
                    )
                    for (_, example), candidates in zip(classification, values, strict=True)
                ]

            try:
                scores = score_single_token_values_batch(
                    model, tokenizer,
                    [example.prompt for _, example in classification], values, device,
                    formatter=formatter,
                )
            except ValueError:
                scores = score_one_at_a_time()
            except RuntimeError as error:
                _recover_from_oom(error, model)
                scores = score_one_at_a_time()
            for (index, example), scoring in zip(classification, scores, strict=True):
                chunk_predictions[index] = _classification_prediction(example, scoring)

        binned = [
            (index, example) for index, example in enumerate(chunk)
            if example.source_episode.task_type == TaskType.REGRESSION
            and _reads_expected_bin(example, regression_decoding)
        ]
        if binned:
            rows = _predict_expected_bins(
                model, tokenizer, [example for _, example in binned], device, formatter, batched=True,
            )
            for (index, _), row in zip(binned, rows, strict=True):
                chunk_predictions[index] = row
        regression = [
            (index, example) for index, example in enumerate(chunk)
            if example.source_episode.task_type == TaskType.REGRESSION
            and chunk_predictions[index] is None
        ]
        if regression:
            try:
                generated = _generate_numbers_batch(
                    model, tokenizer, [example.prompt for _, example in regression],
                    max_regression_new_tokens, formatter=formatter,
                )
            except RuntimeError as error:
                _recover_from_oom(error, model)
                generated = [
                    _generate_number(
                        model, tokenizer, example.prompt, max_regression_new_tokens,
                        formatter=formatter,
                    )
                    for _, example in regression
                ]
            for (index, example), result in zip(regression, generated, strict=True):
                chunk_predictions[index] = _regression_prediction(example, result)
        if any(row is None for row in chunk_predictions):
            raise RuntimeError("batched prediction did not cover every example")
        for index, row in zip(chunk_indices, chunk_predictions, strict=True):
            ordered_predictions[index] = row
    return ordered_predictions  # type: ignore[return-value]


def has_shared_support_sets(rows: Sequence[dict[str, Any]]) -> bool:
    """True when two or more rows of one table share a ``support_set_seed``."""

    seeds = [row.get("support_set_seed") for row in rows]
    return not any(seed is None for seed in seeds) and len(set(seeds)) < len(seeds)


def per_support_set(rows: Sequence[dict[str, Any]], score) -> float | None:
    """``score`` inside each shared support set of one table, averaged over the sets.

    A corpus with shared support sets (``EvaluationSamplingConfig.shared_support_sets``)
    gives every episode of one set the same ``support_set_seed``. Inside one set,
    every score comes from one context, so a ranking metric does not mix the
    offsets of different contexts. This per-set form is higher than the pooled
    form, by an amount that changes with the model, so it is comparable only
    between cells scored on the same shared corpus. In every other corpus, each
    episode of a table has its own seed, and the function gives ``score`` of
    all the rows. Rows without the field (scored before the field existed)
    also get ``score`` of all the rows. A set with no defined score is not part
    of the mean.
    """

    if not has_shared_support_sets(rows):
        return score(rows)
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["support_set_seed"]].append(row)
    values = [value for group in groups.values() if (value := score(group)) is not None]
    return float(np.mean(values)) if values else None


def cross_set_auc(truth: Sequence[int], scores: Sequence[float], sets: Sequence[Any]) -> float | None:
    """Binary ROC AUC over the (positive, negative) pairs whose two rows come
    from different support sets, or None when there is no such pair.

    In a plain cell every query has its own support draw, so every pair of its
    AUC compares two independent contexts. In a shared-support cell, the pairs
    inside one set share a context and rank higher; pooling all rows would mix
    about 1/S of such pairs in. The cross-set pairs are exactly the plain kind,
    so this is an unbiased estimate of the AUC that a plain cell measures. It
    is the pooled count of concordant pairs minus the counts inside each set,
    ties at one half, as roc_auc_score counts them.
    """

    from sklearn.metrics import roc_auc_score

    truth = np.asarray(truth, dtype=int)
    scores = np.asarray(scores, dtype=float)
    sets = np.asarray(sets, dtype=object)

    def counts(mask) -> tuple[float, float]:
        y, x = truth[mask], scores[mask]
        positives, negatives = int(y.sum()), int(len(y) - y.sum())
        if not positives or not negatives:
            return 0.0, 0.0
        return float(roc_auc_score(y, x)) * positives * negatives, float(positives * negatives)

    concordant, pairs = counts(np.ones(len(truth), dtype=bool))
    for seed in set(sets.tolist()):
        within, within_pairs = counts(sets == seed)
        concordant -= within
        pairs -= within_pairs
    return concordant / pairs if pairs > 0 else None


def cross_set_table_roc_auc(
    gold: Sequence[str], probabilities: Sequence[dict[str, float]], sets: Sequence[Any],
) -> float | None:
    """The table's ROC AUC over cross-set pairs: the positive class of a binary
    table, the macro mean of one-vs-rest over the gold classes otherwise (each
    row renormalized over those classes)."""

    present = sorted(set(gold))
    if len(present) < 2:
        return None
    if len(present) == 2:
        positive = present[1]
        return cross_set_auc([g == positive for g in gold],
                             [float(p.get(positive, 0.0)) for p in probabilities], sets)
    values = []
    for label in present:
        scores = []
        for p in probabilities:
            total = sum(float(p.get(c, 0.0)) for c in present)
            scores.append(float(p.get(label, 0.0)) / total if total > 0 else 1.0 / len(present))
        value = cross_set_auc([g == label for g in gold], scores, sets)
        if value is None:
            return None
        values.append(value)
    return float(np.mean(values))


def table_roc_auc(rows: Sequence[dict[str, Any]]) -> float | None:
    """ROC AUC over one table's query episodes, or None when undefined.

    Within a table, never across tables: the answer symbols are permuted per
    episode, so probabilities are only comparable once mapped back to labels,
    and a query row from another table is a different problem entirely. A
    plain cell (one support draw per query) pools every episode of the table.
    A shared-support cell counts only the pairs whose rows come from different
    support sets (``cross_set_auc``), which is the quantity a plain cell
    measures, so the two enter one Elo fit; with one set it has no such pair
    and no AUC. ``table_roc_auc_per_set`` gives the per-set form for a fit in
    which every player read the same shared corpus.

    Binary tables rank on the positive class; wider ones use macro one-vs-rest.
    A table whose queries all carry the same gold class has no AUC.
    """

    if not has_shared_support_sets(rows):
        return _pooled_table_roc_auc(rows)
    probabilities = [row.get("probabilities_by_label") for row in rows]
    if any(p is None for p in probabilities):
        return None
    try:
        return _nan_to_none(cross_set_table_roc_auc(
            [str(row.get("gold_label")) for row in rows], probabilities,
            [row["support_set_seed"] for row in rows]))
    except ValueError:
        return None


def table_roc_auc_per_set(rows: Sequence[dict[str, Any]]) -> float | None:
    """ROC AUC inside each shared support set of one table, averaged over the sets
    (``per_support_set``); the pooled AUC for a table without shared sets."""

    return per_support_set(rows, _pooled_table_roc_auc)


def _pooled_table_roc_auc(rows: Sequence[dict[str, Any]]) -> float | None:
    probabilities = [row.get("probabilities_by_label") for row in rows]
    if any(p is None for p in probabilities):
        return None
    gold = [str(row.get("gold_label")) for row in rows]
    classes = sorted({c for p in probabilities for c in p})
    if len(set(gold)) < 2 or len(classes) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None

    def binary_auc(positive: str) -> float | None:
        scores = [float(p.get(positive, 0.0)) for p in probabilities]
        truth = [1 if g == positive else 0 for g in gold]
        return _nan_to_none(float(roc_auc_score(truth, scores)))

    try:
        if len(classes) == 2:
            return binary_auc(classes[1])
        # One-vs-rest is undefined for a class that never appears among the
        # gold values, and sklearn returns NaN for that sub-score, which makes
        # the macro average NaN. Restrict to classes actually present and
        # renormalize, so the score covers what was actually asked.
        present = [c for c in classes if c in set(gold)]
        if len(present) < 2:
            return None
        if len(present) == 2:
            # sklearn rejects a binary problem passed with multi_class="ovr".
            return binary_auc(present[1])
        matrix = []
        for p in probabilities:
            row = [float(p.get(c, 0.0)) for c in present]
            total = sum(row)
            matrix.append([v / total for v in row] if total > 0
                          else [1.0 / len(present)] * len(present))
        return _nan_to_none(float(roc_auc_score(
            gold, matrix, multi_class="ovr", average="macro", labels=present,
        )))
    except Exception:
        return None


def _nan_to_none(score: float | None) -> float | None:
    return None if score is None or score != score else score


def table_log_loss(rows: Sequence[dict[str, Any]]) -> float | None:
    """Log loss over one table's query episodes, BeyondArena's multiclass metric.

    Unlike ROC AUC this stays defined when a class appears on a single query row,
    which is common once a table is split temporally or by group. Probabilities
    are renormalized over the labels the table actually declares, because the
    scorer's mass sits on the answer options before renormalization and a
    missing option would otherwise be read as certainty.
    """

    probabilities = [row.get("probabilities_by_label") for row in rows]
    if not rows or any(p is None for p in probabilities):
        return None
    gold = [str(row.get("gold_label")) for row in rows]
    labels = sorted({c for p in probabilities for c in p} | set(gold))
    if len(labels) < 2:
        return None
    try:
        from sklearn.metrics import log_loss
    except ImportError:
        return None
    matrix = []
    for p in probabilities:
        row = np.asarray([float(p.get(c, 0.0)) for c in labels], dtype=float)
        total = row.sum()
        matrix.append(row / total if total > 0 else np.full(len(labels), 1.0 / len(labels)))
    try:
        score = float(log_loss(gold, np.asarray(matrix), labels=labels))
    except Exception:
        return None
    return _nan_to_none(score)


def table_normalized_rmse(rows: Sequence[dict[str, Any]]) -> float | None:
    """Root mean square of each query's error over its own frozen support scale.

    BeyondArena scores regression by raw RMSE, which is only meaningful within a
    task -- a table measured in dollars and one measured in millimetres cannot be
    averaged. Each row's error is divided by its episode's support scale before
    the mean. The aggregation (``aggregate._regression_metrics``), the reference
    pools and ``eval_rating_elo`` use this form. The reports do not:
    ``load_results`` replaces it with the table RMSE over one scale per task
    (``tabgym.benchmark.table_scales``), because a support with k equal targets
    has a scale of 1e-8, and one such row sets the table near 1e10.
    """

    if not rows:
        return None
    try:
        # effective_prediction, not prediction: an unparsed answer is scored
        # against the declared fallback, which is how the row-weighted aggregate
        # already treats it. Reading the raw field would return None for the
        # whole table the moment one query failed to parse.
        errors = np.asarray(
            [float(row["effective_prediction"]) - float(row["gold"]) for row in rows],
            dtype=float,
        )
        scales = np.asarray([float(row["regression_scale"]) for row in rows], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(scales).all() or (scales <= 0).any():
        return None
    return _nan_to_none(float(np.sqrt(np.mean((errors / scales) ** 2))))


def table_r2(rows: Sequence[dict[str, Any]]) -> float | None:
    """Coefficient of determination over one table's query episodes.

    R² is scale-free within a table and so needs no normalization to be
    averaged across tables. No suite protocol uses it. Undefined
    when the gold values have no variance, since the mean predictor's error is
    then zero and the ratio is not a number.
    """

    if not rows:
        return None
    try:
        predictions = np.asarray([float(row["effective_prediction"]) for row in rows], dtype=float)
        gold = np.asarray([float(row["gold"]) for row in rows], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    total = float(np.sum((gold - gold.mean()) ** 2))
    if not np.isfinite(total) or total <= 0:
        return None
    residual = float(np.sum((gold - predictions) ** 2))
    return _nan_to_none(1.0 - residual / total)


#: Every reported suite's scoring metric, mapped to our table scorers.
#: BeyondArena, STRABLE and MulTaBench. The metrics are not interchangeable:
#: swapping log loss for accuracy on a multiclass task, or ROC AUC for log loss
#: on a binary one, silently reports a different benchmark.
TABLE_METRICS = {
    "roc_auc": table_roc_auc,
    "roc_auc_per_set": table_roc_auc_per_set,
    "log_loss": table_log_loss,
    "root_mean_squared_error": table_normalized_rmse,
    "r2": table_r2,
}


def table_metric(rows: Sequence[dict[str, Any]], eval_metric: str) -> float | None:
    """Score one table with the metric its benchmark assigns it."""

    scorer = TABLE_METRICS.get(eval_metric)
    if scorer is None:
        raise ValueError(f"unknown evaluation metric {eval_metric!r}")
    return scorer(rows)


def _classification_monitoring_metrics(
    cls_rows: Sequence[dict[str, Any]], metric_prefix: str,
) -> dict[str, float]:
    def gold_of(row: dict[str, Any]) -> Any:
        return row.get("gold_label", row["gold"])

    def predicted_of(row: dict[str, Any]) -> Any:
        return row.get("predicted_label", row["prediction"])

    correct = np.asarray([predicted_of(row) == gold_of(row) for row in cls_rows])
    labels = sorted({gold_of(row) for row in cls_rows})
    recalls = [
        float(np.mean([
            predicted_of(row) == gold_of(row) for row in cls_rows if gold_of(row) == label
        ])) for label in labels
    ]
    gold_probabilities = []
    missing_gold = 0
    for row in cls_rows:
        gold_label = row.get("gold_label")
        probability_map = row.get("probabilities_by_label", row["probabilities"])
        gold_key = gold_label if gold_label is not None else row["gold"]
        # A gold class absent from the support set has no candidate and so no
        # probability. That is a real outcome at low K with many classes (the
        # T4 training boundary allows up to ten) and is scored as an
        # unreachable answer rather than crashing the evaluation.
        if gold_key in probability_map:
            gold_probabilities.append(float(probability_map[gold_key]))
        else:
            missing_gold += 1
            gold_probabilities.append(0.0)
    metrics = {
        f"{metric_prefix}/classification_num_examples": float(len(cls_rows)),
        f"{metric_prefix}/classification_accuracy": float(np.mean(correct)),
        f"{metric_prefix}/classification_balanced_accuracy": float(np.mean(recalls)),
        f"{metric_prefix}/classification_log_loss": float(
            -np.mean(np.log(np.clip(gold_probabilities, 1e-12, 1.0)))
        ),
        # Non-zero means some queries had a gold class the support set never
        # showed, so the model could not have answered correctly.
        f"{metric_prefix}/classification_unreachable_gold": float(missing_gold),
    }
    # ROC AUC is the headline metric on every suite we evaluate against, so a
    # run that never logs it optimises for one quantity and is reported on
    # another. Averaged within a table, then within a dataset, so neither a
    # table with more query rows nor a dataset run over more splits outweighs a
    # small one; BeyondArena gives its smallest datasets the most splits.
    by_dataset: dict[str, list[float]] = defaultdict(list)
    rows_by_table: dict[str, list[dict]] = defaultdict(list)
    for row in cls_rows:
        rows_by_table[row["table_id"]].append(row)
    for table in sorted(rows_by_table):
        table_rows = rows_by_table[table]
        table_auc = table_roc_auc(table_rows)
        if table_auc is not None:
            by_dataset[table_rows[0].get("source_family_id", table)].append(table_auc)
    dataset_aucs = [float(np.mean(values)) for _, values in sorted(by_dataset.items())]
    if dataset_aucs:
        metrics[f"{metric_prefix}/classification_roc_auc"] = float(np.mean(dataset_aucs))
        metrics[f"{metric_prefix}/classification_roc_auc_tables"] = float(
            sum(len(values) for values in by_dataset.values())
        )
        metrics[f"{metric_prefix}/classification_roc_auc_datasets"] = float(len(dataset_aucs))
    # Renormalizing over the declared options is correct but lossy: it makes a
    # model that barely answers in the required format indistinguishable from
    # one that does. The pre-renormalization mass tells them apart.
    option_masses = [
        float(row["option_mass"]) for row in cls_rows
        if row.get("option_mass") is not None
    ]
    if option_masses:
        metrics[f"{metric_prefix}/classification_option_mass"] = float(np.mean(option_masses))
    # Decoded (CoT) rows. A rationale that never reached its answer line is a
    # different failure from a wrong answer, and a climbing truncation rate
    # asks for a longer budget rather than a better policy.
    generated_rows = [row for row in cls_rows if "parsed" in row]
    if generated_rows:
        metrics.update({
            f"{metric_prefix}/classification_parse_rate": float(
                np.mean([bool(row["parsed"]) for row in generated_rows])
            ),
            f"{metric_prefix}/classification_truncation_rate": float(
                np.mean([bool(row.get("truncated")) for row in generated_rows])
            ),
            f"{metric_prefix}/classification_generated_tokens_mean": float(
                np.mean([row["generated_token_count"] for row in generated_rows])
            ),
        })
    return metrics


def _regression_monitoring_metrics(
    reg_rows: Sequence[dict[str, Any]], metric_prefix: str,
) -> dict[str, float]:
    gold = np.asarray([row["gold"] for row in reg_rows], dtype=float)
    pred = np.asarray([row["effective_prediction"] for row in reg_rows], dtype=float)
    scales = np.asarray([row["regression_scale"] for row in reg_rows], dtype=float)
    errors = pred - gold

    # R-squared is computed within a table and then averaged. Pooling rows
    # across tables puts targets of different scales into one variance term, so
    # a single large-scale table dominates the denominator and the score
    # approaches 1 regardless of accuracy: an untrained model scored 0.991 this
    # way while its normalized MAE was 0.638.
    per_table: dict[str, list[int]] = {}
    for index, row in enumerate(reg_rows):
        per_table.setdefault(str(row.get("table_id", "?")), []).append(index)
    table_r2 = []
    for indices in per_table.values():
        table_gold = gold[indices]
        denom = float(np.sum((table_gold - np.mean(table_gold)) ** 2))
        if denom > 0:
            table_r2.append(1.0 - float(np.sum(errors[indices] ** 2)) / denom)
    normalized = np.abs(errors) / scales
    table_normalized_rmse = [
        float(np.sqrt(np.mean((errors[indices] / scales[indices]) ** 2)))
        for indices in per_table.values()
    ]
    # A scale far below the magnitude it is meant to normalize cannot be a
    # spread of that target; the support rows clustered somewhere the query is not.
    degenerate_scale = int(np.sum(scales < 1e-3 * np.abs(gold)))
    return {
        f"{metric_prefix}/regression_num_examples": float(len(reg_rows)),
        f"{metric_prefix}/regression_parse_rate": float(np.mean([row["parsed"] for row in reg_rows])),
        # A completion that never produced EOS within max_regression_new_tokens
        # is a budget failure, reported beside the parse rate and never folded
        # into the error.
        f"{metric_prefix}/regression_truncation_rate": float(
            np.mean([bool(row.get("truncated", False)) for row in reg_rows])
        ),
        f"{metric_prefix}/regression_mae": float(np.mean(np.abs(errors))),
        f"{metric_prefix}/regression_rmse": float(np.sqrt(np.mean(errors ** 2))),
        # Mean of an unbounded ratio: kept for continuity, but dominated by
        # episodes whose scale is pathological rather than by the model. One
        # episode predicting 4.289e6 against a gold of 4.312e6 (a 0.5% error)
        # contributed 11,040 to this mean, because its support IQR was 2.04 for
        # a target in the millions.
        f"{metric_prefix}/regression_normalized_mae": float(np.mean(normalized)),
        # The scale is a support-set IQR, so a tightly clustered support yields a
        # divisor unrelated to the query's magnitude; the median and a tail
        # quantile describe the model, the mean describes the worst normalizer.
        f"{metric_prefix}/regression_normalized_mae_median": float(np.median(normalized)),
        f"{metric_prefix}/regression_normalized_mae_p90": float(
            np.percentile(normalized, 90)
        ),
        # BeyondArena's regression endpoint is RMSE. Computed within each table
        # after scale normalization, then one vote per table; pooling rows would
        # overweight tables with more validation episodes.
        f"{metric_prefix}/regression_normalized_rmse": float(
            np.mean(table_normalized_rmse)
        ),
        f"{metric_prefix}/regression_normalized_rmse_median": float(
            np.median(table_normalized_rmse)
        ),
        # Bounded in [0, 1], with perfect prediction at 1 and normalized RMSE=1
        # at 0.5, so regression can carry equal numerical weight with ROC AUC
        # without clipping severe failures or using test data.
        f"{metric_prefix}/regression_skill": float(np.mean([
            1.0 / (1.0 + value) for value in table_normalized_rmse
        ])),
        # Episodes where the frozen scale is implausibly small next to the
        # target it normalizes. Non-zero means the mean above is untrustworthy.
        f"{metric_prefix}/regression_degenerate_scale": float(degenerate_scale),
        f"{metric_prefix}/regression_r2": (
            float(np.mean(table_r2)) if table_r2 else float("nan")
        ),
        f"{metric_prefix}/regression_r2_tables": float(len(table_r2)),
    }


def aggregate_prediction_rows(
    predictions: Sequence[dict[str, Any]], *, metric_prefix: str = "evaluation"
) -> dict[str, float]:
    """Compute row-weighted monitoring metrics; paper metrics aggregate by dataset.

    ROC AUC is the exception and is clustered like the paper metric -- per table,
    then per dataset -- because a run is selected on what it logs.
    """

    cls_rows = [row for row in predictions if row["task_type"] == "classification"]
    reg_rows = [row for row in predictions if row["task_type"] == "regression"]
    metrics: dict[str, float] = {f"{metric_prefix}/num_examples": float(len(predictions))}
    if cls_rows:
        metrics.update(_classification_monitoring_metrics(cls_rows, metric_prefix))
    if reg_rows:
        metrics.update(_regression_monitoring_metrics(reg_rows, metric_prefix))
    classification_auc = metrics.get(f"{metric_prefix}/classification_roc_auc")
    regression_skill = metrics.get(f"{metric_prefix}/regression_skill")
    if classification_auc is not None and regression_skill is not None:
        # Checkpoint selection must represent both halves of the mixed-task
        # corpus. The two bounded components receive equal weight and remain
        # logged separately, so a tradeoff cannot hide behind the composite.
        metrics[f"{metric_prefix}/task_balanced_score"] = float(
            (classification_auc + regression_skill) / 2.0
        )
    return metrics


def evaluate_rendered_examples(
    model: Any,
    tokenizer: Any,
    examples: Sequence[RenderedTrainingExample],
    *,
    max_regression_new_tokens: int = 16,
    max_reasoning_new_tokens: int = 1024,
    inference_batch_size: int = 1,
    formatter: PromptFormatter = PLAIN_FORMATTER,
    regression_decoding: RegressionDecoding | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compatibility wrapper returning monitoring metrics and prediction rows."""

    predictor = (
        predict_rendered_examples_batched
        if inference_batch_size > 1 else predict_rendered_examples
    )
    predictions = predictor(
        model, tokenizer, examples,
        max_regression_new_tokens=max_regression_new_tokens,
        max_reasoning_new_tokens=max_reasoning_new_tokens,
        formatter=formatter,
        regression_decoding=regression_decoding,
        **({"batch_size": inference_batch_size} if inference_batch_size > 1 else {}),
    )
    return aggregate_prediction_rows(predictions), predictions
