"""Curriculum completions for latent chain-of-thought training."""

from __future__ import annotations

import re

from tabgym.post_training.rewards import ANSWER_LINE as _ANSWER_LINE, extract_final_answer

LATENT_MASK_KEY = "latent_mask"

_SENTENCE_BREAK = re.compile(r"(?<=\.)(?: |\n)\s*")


def split_sentences(body: str) -> list[str]:
    """Split a rationale body after each period that ends a sentence."""

    return [part.strip() for part in _SENTENCE_BREAK.split(body.strip()) if part.strip()]


def curriculum_completion(reasoning_completion: str, stage: int) -> tuple[int, str]:
    """Return the latent step count and the completion text for a stage.

    The first ``stage`` sentences of the rationale move into latent positions.
    The remaining sentences and the answer line stay as text. Stage 0 returns
    the completion unchanged.
    """

    if stage <= 0:
        return 0, reasoning_completion
    answer = extract_final_answer(reasoning_completion)
    if answer is None:
        raise ValueError("completion has no terminal answer line")
    body = _ANSWER_LINE.split(reasoning_completion.strip(), maxsplit=1)[0]
    sentences = split_sentences(body)
    steps = min(stage, len(sentences))
    rest = sentences[steps:]
    tail = f"\nAnswer: {answer}"
    return steps, (" " + " ".join(rest) + tail) if rest else tail
