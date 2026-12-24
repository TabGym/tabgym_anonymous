"""Shared GRPO completion grammar and task-specific rewards."""

from __future__ import annotations

import math
import re
from typing import Any
from collections.abc import Sequence

from tabgym.core.targets import TaskType, parse_numeric

#: An answer line of a completion: the word Answer, a colon, then the answer.
ANSWER_LINE = re.compile(r"(?im)^[\t ]*Answer[\t ]*:[\t ]*")


_FINAL_ANSWER = re.compile(r"^Answer:[\t ]*([^\r\n]+?)[\t ]*$", re.MULTILINE)


def completion_text(completion: Any) -> str:
    """Normalize TRL standard or conversational completions to plain text."""

    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            return last["content"]
    raise ValueError("unsupported completion representation")


def extract_final_answer(completion: Any) -> str | None:
    text = completion_text(completion).strip()
    matches = list(_FINAL_ANSWER.finditer(text))
    if matches:
        if len(matches) != 1 or matches[0].end() != len(text):
            return None
        return matches[0].group(1).strip()
    if not text or "\n" in text or "\r" in text:
        return None
    return text


def answer_reward(
    completions: Sequence[Any],
    gold_answer: Sequence[str],
    task_type: Sequence[str],
    regression_scale: Sequence[float | None],
    **_: Any,
) -> list[float]:
    """Exact classification reward or bounded normalized regression reward."""

    if not (len(completions) == len(gold_answer) == len(task_type) == len(regression_scale)):
        raise ValueError("reward inputs must have equal lengths")
    rewards: list[float] = []
    for completion, gold, task, scale in zip(
        completions, gold_answer, task_type, regression_scale, strict=True
    ):
        predicted = extract_final_answer(completion)
        resolved_task = TaskType(task)
        if predicted is None:
            rewards.append(0.0)
        elif resolved_task == TaskType.CLASSIFICATION:
            rewards.append(float(predicted == gold))
        else:
            parsed_prediction = parse_numeric(predicted)
            parsed_gold = parse_numeric(str(gold))
            if (
                not parsed_prediction.valid
                or parsed_prediction.value is None
                or not parsed_gold.valid
                or parsed_gold.value is None
                or scale is None
                or not math.isfinite(float(scale))
                or float(scale) <= 0
            ):
                rewards.append(0.0)
            else:
                error = abs(parsed_prediction.value - parsed_gold.value) / float(scale)
                rewards.append(float(math.exp(-error)))
    return rewards


def format_reward(
    completions: Sequence[Any],
    task_type: Sequence[str],
    **_: Any,
) -> list[float]:
    """Reward exactly one parseable final answer under the declared task grammar."""

    if len(completions) != len(task_type):
        raise ValueError("reward inputs must have equal lengths")
    rewards: list[float] = []
    for completion, task in zip(completions, task_type, strict=True):
        answer = extract_final_answer(completion)
        if answer is None:
            rewards.append(0.0)
        elif TaskType(task) == TaskType.REGRESSION:
            rewards.append(float(parse_numeric(answer).valid))
        else:
            # Membership in the permuted answer set is covered by answer reward;
            # format reward only requires a non-whitespace single-line answer.
            rewards.append(float(bool(answer.strip())))
    return rewards
