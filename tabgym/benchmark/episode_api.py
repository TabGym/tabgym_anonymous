#!/usr/bin/env python
"""Score a remote generative model on frozen classification or regression episodes.

Remote APIs do not necessarily expose the next-token logits used by
``episode_llm.py``.  For classification this scorer asks the model to emit a
probability vector as JSON, validates and normalizes that vector, and records
the method explicitly as ``elicited_json``.  For regression (``--task-type
regression``) it asks for the predicted value as one JSON number and records
the method as ``generated_number``; an answer that is not a finite number
scores as the episode's frozen support-median fallback, as the local scorer
does.  Consumers can therefore keep these forecasts separate from logit-scored
models while using the same episode and table-metric machinery.

``--api gemini`` sends Gemini ``generateContent`` requests; ``--api openai``
sends OpenAI-compatible Chat Completions requests (for example sandbase.ai).
``--batch-queries N`` (classification) puts up to N query rows that share one
prompt prefix (one support draw of a task, ``--support-sets`` keeps draws
0..S-1) in one request, with the prefix one time, and asks for one vector per
row. The rows record the method ``elicited_json_batch``. At k=0,
``--one-symbol-map`` gives every query of a task the answer symbols of its
first episode, so that one request holds the queries of a multiclass task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import requests
from dotenv import load_dotenv

from tabgym.benchmark.episode_tracking import EpisodeTracker, add_tracking_arguments


PROBABILITY_METHOD = "elicited_json"
BATCH_METHOD = "elicited_json_batch"
REGRESSION_METHOD = "generated_number"
METHODS = {"classification": PROBABILITY_METHOD, "regression": REGRESSION_METHOD}
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_BASE_URLS = {"gemini": DEFAULT_BASE_URL, "openai": "https://api.sandbase.ai/v1"}
_THREAD_LOCAL = threading.local()


def probability_prompt(prompt: str, answer_choices: Sequence[str]) -> str:
    """Turn a frozen answer prompt into an explicit probability forecast."""

    if not prompt.endswith("Answer:"):
        raise ValueError("elicited probability scoring requires a prompt ending in Answer:")
    order = json.dumps(list(answer_choices), ensure_ascii=False, separators=(",", ":"))
    return (
        prompt.removesuffix("Answer:").rstrip()
        + "\n\nProbability forecast:\n"
        + "Estimate the probability of every allowed answer for the query row. "
          "Return only a JSON array of finite numbers between 0 and 1 in this exact "
          f"answer order: {order}. The numbers must sum to 1."
    )


def value_prompt(prompt: str) -> str:
    """Turn a frozen regression answer prompt into a single-number request."""

    if not prompt.endswith("Answer:"):
        raise ValueError("generated value scoring requires a prompt ending in Answer:")
    return (
        prompt.removesuffix("Answer:").rstrip()
        + "\n\nValue forecast:\n"
        + "Predict the target value of the query row. Return only one finite JSON "
          "number, in the same units as the answers above."
    )


def parse_value(text: str) -> float:
    """Parse one finite JSON number; anything else is a parse failure."""

    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        candidate = "\n".join(lines[1:-1]).strip() if len(lines) >= 3 else candidate
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("response is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("response is not finite")
    return number


def parse_probability_vector(text: str, expected_size: int) -> tuple[list[float], float]:
    """Validate a JSON probability vector and return its normalized form."""

    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        candidate = "\n".join(lines[1:-1]).strip() if len(lines) >= 3 else candidate
    if not candidate.startswith("[") and "[" in candidate and "]" in candidate:
        candidate = candidate[candidate.index("[") : candidate.rindex("]") + 1]
    try:
        values = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if not isinstance(values, list) or len(values) != expected_size:
        raise ValueError(
            f"expected a JSON array of length {expected_size}, got "
            f"{type(values).__name__} of length "
            f"{len(values) if isinstance(values, list) else 'n/a'}"
        )
    probabilities = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("probability array contains a non-number")
        number = float(value)
        if not math.isfinite(number) or number < 0 or number > 1:
            raise ValueError("probability array contains a value outside [0, 1]")
        probabilities.append(number)
    total = sum(probabilities)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("probability array has no positive mass")
    return [value / total for value in probabilities], total


def _session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _THREAD_LOCAL.session = session
    return session


class BlockedPrompt(RuntimeError):
    """The safety filter refused the prompt itself, so no answer can be had.

    ``safetySettings`` are already BLOCK_NONE, so this is the non-configurable
    filter and retrying only repeats it. The episode is dropped from the scored
    set and counted in the output, rather than aborting the suite or being
    charged to the model as a prior-level guess for a prompt it never saw.
    """

    def __init__(self, reason: str, feedback: dict[str, Any]) -> None:
        super().__init__(f"prompt blocked by the API safety filter: {reason}")
        self.reason = reason
        self.feedback = feedback


def _response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        feedback = payload.get("promptFeedback") or {}
        reason = feedback.get("blockReason")
        if reason:
            raise BlockedPrompt(str(reason), dict(feedback))
        raise ValueError(f"API response has no candidate: {feedback}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(part.get("text", "")) for part in parts)
    if not text.strip():
        raise ValueError(
            f"API response has no text; finishReason={candidates[0].get('finishReason')}"
        )
    return text.strip()


class Truncated(ValueError):
    """The response ended at the output-token limit before the answer was complete."""


def _sleep_until_utc_midnight() -> None:
    now = time.time()
    wait = 86400 - (now % 86400) + 60
    print(f"daily request limit reached; waiting {wait / 3600:.1f} h for 00:00 UTC", flush=True)
    time.sleep(wait)


def _gemini_generate(
    *, text: str, schema: dict[str, Any], model: str, base_url: str, api_key: str,
    timeout: float, max_output_tokens: int,
) -> requests.Response | dict[str, Any]:
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            # Low thinking commonly consumes 100-500 hidden tokens. Truncated
            # responses increase this budget instead of making twelve
            # identical requests that can never reach the JSON answer.
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
            "thinkingConfig": {"thinkingLevel": "low"},
        },
        "safetySettings": [
            {"category": category, "threshold": "BLOCK_NONE"}
            for category in (
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
            )
        ],
    }
    response = _session().post(
        f"{base_url.rstrip('/')}/models/{model}:generateContent",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json=body, timeout=timeout,
    )
    if response.status_code == 429 or response.status_code >= 400:
        return response
    payload = response.json()
    raw = _response_text(payload)
    candidate = (payload.get("candidates") or [{}])[0]
    usage = payload.get("usageMetadata") or {}
    return {
        "raw": raw,
        "truncated": candidate.get("finishReason") == "MAX_TOKENS",
        "finish_reason": candidate.get("finishReason"),
        "meta": {
            "model_version": payload.get("modelVersion"),
            "response_id": payload.get("responseId"),
            "prompt_token_count": usage.get("promptTokenCount"),
            "candidate_token_count": usage.get("candidatesTokenCount"),
            "thoughts_token_count": usage.get("thoughtsTokenCount"),
            "total_token_count": usage.get("totalTokenCount"),
        },
    }


def _openai_generate(
    *, text: str, model: str, base_url: str, api_key: str, timeout: float,
    max_output_tokens: int, json_mode: bool, reasoning: str = "",
) -> requests.Response | dict[str, Any]:
    """One OpenAI-compatible Chat Completions request (for example sandbase.ai).

    ``reasoning`` "off" sends ``thinking: {"type": "disabled"}`` (DeepSeek);
    another value goes as ``reasoning_effort``; "" sends neither."""

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_output_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if reasoning == "off":
        body["thinking"] = {"type": "disabled"}
    elif reasoning:
        body["reasoning_effort"] = reasoning
    response = _session().post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body, timeout=timeout,
    )
    if response.status_code == 429 or response.status_code >= 400:
        return response
    payload = response.json()
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError(f"API response has no choice: {str(payload)[:300]}")
    message = choices[0].get("message") or {}
    raw = str(message.get("content") or "").strip()
    finish = choices[0].get("finish_reason")
    if not raw:
        raise Truncated(f"API response has no text; finish_reason={finish}") if finish == "length" \
            else ValueError(f"API response has no text; finish_reason={finish}")
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    return {
        "raw": raw,
        "truncated": finish == "length",
        "finish_reason": finish,
        "meta": {
            "model_version": payload.get("model"),
            "response_id": payload.get("id"),
            "prompt_token_count": usage.get("prompt_tokens"),
            "candidate_token_count": usage.get("completion_tokens"),
            "thoughts_token_count": details.get("reasoning_tokens"),
            "cached_prompt_token_count": prompt_details.get(
                "cached_tokens", usage.get("prompt_cache_hit_tokens")),
            "total_token_count": usage.get("total_tokens"),
        },
    }


def generate_json(
    *, text: str, schema: dict[str, Any], parse, api: str, model: str, base_url: str,
    api_key: str, timeout: float, max_attempts: int, max_output_tokens: int,
    max_output_cap: int, parse_failure_ok: bool = False, reasoning: str = "",
) -> dict[str, Any]:
    """Send ``text`` and return ``parse(raw)`` with the response metadata.

    The call retries transient quota and server failures, and doubles the
    output-token budget (up to ``max_output_cap``) after a truncated answer.
    A daily quota response waits for 00:00 UTC and does not use an attempt.
    With ``parse_failure_ok``, an answer that never parses returns
    ``{"parsed": None, "parse_error": ...}`` in place of an exception."""

    started = time.perf_counter()
    last_error: Exception | None = None
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        try:
            if api == "gemini":
                result = _gemini_generate(
                    text=text, schema=schema, model=model, base_url=base_url, api_key=api_key,
                    timeout=timeout, max_output_tokens=max_output_tokens,
                )
            else:
                result = _openai_generate(
                    text=text, model=model, base_url=base_url, api_key=api_key, timeout=timeout,
                    max_output_tokens=max_output_tokens, json_mode=True, reasoning=reasoning,
                )
        except Truncated as error:
            last_error = error
            max_output_tokens = min(max_output_cap, max_output_tokens * 2)
            continue
        except (requests.RequestException, ValueError) as error:
            last_error = error
            time.sleep(min(60.0, 2.0 ** attempt) + random.random())
            continue
        if not isinstance(result, dict):
            response = result
            if response.status_code == 429 and "daily" in response.text.lower():
                _sleep_until_utc_midnight()
                attempt -= 1
                continue
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else min(60.0, 2.0 ** attempt)
                except ValueError:
                    delay = min(60.0, 2.0 ** attempt)
                last_error = RuntimeError(
                    f"transient API response {response.status_code}: {response.text[:500]}"
                )
                time.sleep(delay + random.random())
                continue
            raise RuntimeError(
                f"non-retryable API response {response.status_code}: {response.text[:1000]}"
            )
        try:
            parsed = parse(result["raw"])
        except ValueError as error:
            if result["truncated"]:
                max_output_tokens = min(max_output_cap, max_output_tokens * 2)
            last_error = ValueError(
                f"{error}; finish_reason={result['finish_reason']}; "
                f"max_output_tokens={max_output_tokens}; response={result['raw'][:200]!r}"
            )
            if attempt < max_attempts:
                time.sleep(min(60.0, 2.0 ** attempt) + random.random())
                continue
            if parse_failure_ok:
                return {"parsed": None, "parse_error": str(last_error),
                        "raw_completion": result["raw"], **result["meta"],
                        "inference_seconds": time.perf_counter() - started}
            break
        return {"parsed": parsed, "raw_completion": result["raw"], **result["meta"],
                "inference_seconds": time.perf_counter() - started}
    raise RuntimeError(f"API request failed after {max_attempts} attempts: {last_error}")


def request_probabilities(
    *, prompt: str, answer_choices: Sequence[str], model: str, base_url: str,
    api_key: str, timeout: float, max_attempts: int,
    max_output_tokens: int = 512, max_output_cap: int = 8192,
    task_type: str = "classification", api: str = "gemini", reasoning: str = "",
) -> dict[str, Any]:
    """Request one structured forecast for one query.

    A classification request returns ``probabilities``; a regression request
    returns ``value`` (None when the model never produced a finite number, in
    which case ``parse_error`` says why)."""

    if task_type == "regression":
        result = generate_json(
            text=value_prompt(prompt), schema={"type": "number"}, parse=parse_value, api=api,
            model=model, base_url=base_url, api_key=api_key, timeout=timeout,
            max_attempts=max_attempts, max_output_tokens=max_output_tokens,
            max_output_cap=max_output_cap, parse_failure_ok=True, reasoning=reasoning,
        )
        return {"value": result.pop("parsed"), **result}
    size = len(answer_choices)
    schema = {
        "type": "array",
        "items": {"type": "number", "minimum": 0, "maximum": 1},
        "minItems": size,
        "maxItems": size,
    }
    result = generate_json(
        text=probability_prompt(prompt, answer_choices), schema=schema,
        parse=lambda raw: parse_probability_vector(raw, size), api=api, model=model,
        base_url=base_url, api_key=api_key, timeout=timeout, max_attempts=max_attempts,
        max_output_tokens=max_output_tokens, max_output_cap=max_output_cap, reasoning=reasoning,
    )
    probabilities, reported_sum = result.pop("parsed")
    return {"probabilities": probabilities, "reported_probability_sum": reported_sum, **result}


QUERY_MARKER = "[Query row]"


def shuffled_group(group: Sequence[Any]) -> list[Any]:
    """The queries of one batch group in a fixed order that does not follow the class."""

    import hashlib

    seed = int.from_bytes(hashlib.sha256(
        "|".join(sorted(e.source_episode.episode_id for e in group)).encode()).digest()[:8], "big")
    order = sorted(group, key=lambda e: e.source_episode.episode_id)
    random.Random(seed).shuffle(order)
    return order


def split_query(prompt: str) -> tuple[str, str]:
    """Split a rendered prompt into its shared prefix and its query-row block."""

    if not prompt.endswith("Answer:"):
        raise ValueError("batched elicitation requires a prompt ending in Answer:")
    index = prompt.rindex(QUERY_MARKER)
    body = prompt[index + len(QUERY_MARKER):].removesuffix("Answer:").strip()
    return prompt[:index].rstrip(), body


def batch_prompt(prefix: str, bodies: Sequence[str], answer_choices: Sequence[str]) -> tuple[str, list[str]]:
    """One request for many query rows that share one prefix (one support draw)."""

    ids = [f"q{i + 1}" for i in range(len(bodies))]
    rows = "\n\n".join(f"[Query row {qid}]\n{body}" for qid, body in zip(ids, bodies, strict=True))
    order = json.dumps(list(answer_choices), ensure_ascii=False, separators=(",", ":"))
    text = (
        prefix
        + f"\n\nQuery rows ({len(ids)}, each one predicted on its own from the information above):\n\n"
        + rows
        + "\n\nProbability forecast:\n"
        + "For every query row, estimate the probability of every allowed answer. "
          "Return only a JSON object that maps each query row id "
          f"({ids[0]} to {ids[-1]}) to a JSON array of finite numbers between 0 and 1 "
          f"in this exact answer order: {order}. Each array must sum to 1."
    )
    return text, ids


def parse_probability_object(text: str, ids: Sequence[str], size: int) -> dict[str, tuple[list[float], float]]:
    """Parse the vectors of a batched answer; a missing or bad vector is left out."""

    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        candidate = "\n".join(lines[1:-1]).strip() if len(lines) >= 3 else candidate
    if not candidate.startswith("{") and "{" in candidate and "}" in candidate:
        candidate = candidate[candidate.index("{") : candidate.rindex("}") + 1]
    try:
        values = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if not isinstance(values, dict):
        raise ValueError("response is not a JSON object")
    parsed = {}
    for qid in ids:
        if qid not in values:
            continue
        try:
            parsed[qid] = parse_probability_vector(json.dumps(values[qid]), size)
        except ValueError:
            continue
    if not parsed:
        raise ValueError("response has no valid probability vector")
    return parsed


def request_batch(
    *, examples: Sequence[Any], model: str, base_url: str, api_key: str, timeout: float,
    max_attempts: int, max_output_tokens: int, max_output_cap: int, api: str,
    reasoning: str = "",
) -> list[dict[str, Any]]:
    """Classification forecasts for query rows of one shared prefix, one result per example.

    A query whose vector is missing or invalid goes into a new, smaller request,
    up to ``max_attempts`` rounds."""

    prefixes = {split_query(example.prompt)[0] for example in examples}
    choices = {tuple(example.answer_choices) for example in examples}
    if len(prefixes) != 1 or len(choices) != 1:
        raise ValueError("a batch needs one shared prefix and one answer set")
    prefix = prefixes.pop()
    answer_choices = list(choices.pop())
    size = len(answer_choices)
    results: list[dict[str, Any] | None] = [None] * len(examples)
    pending = list(range(len(examples)))
    for round_index in range(max_attempts):
        if not pending:
            break
        bodies = [split_query(examples[index].prompt)[1] for index in pending]
        text, ids = batch_prompt(prefix, bodies, answer_choices)
        schema = {
            "type": "object",
            "properties": {qid: {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                                 "minItems": size, "maxItems": size} for qid in ids},
            "required": ids,
        }
        budget = min(max_output_cap, max(max_output_tokens, 64 * len(ids) + max_output_tokens))
        response = generate_json(
            text=text, schema=schema, parse=lambda raw: parse_probability_object(raw, ids, size),
            api=api, model=model, base_url=base_url, api_key=api_key, timeout=timeout,
            max_attempts=max_attempts, max_output_tokens=budget, max_output_cap=max_output_cap,
            reasoning=reasoning,
        )
        parsed = response.pop("parsed")
        batch_id = response.get("response_id") or f"round{round_index}"
        still = []
        for position, (index, qid) in enumerate(zip(pending, ids, strict=True)):
            if qid not in parsed:
                still.append(index)
                continue
            probabilities, reported_sum = parsed[qid]
            row: dict[str, Any] = {
                "probabilities": probabilities,
                "reported_probability_sum": reported_sum,
                "batch_id": batch_id,
                "batch_size": len(ids),
                "batch_position": position,
                "batch_round": round_index,
                "model_version": response.get("model_version"),
                "response_id": response.get("response_id"),
            }
            # The usage and the raw answer belong to the whole request; the
            # first row of the request carries them once.
            if position == min(i for i, q in enumerate(ids) if q in parsed):
                row.update({key: value for key, value in response.items()
                            if key not in row})
            results[index] = row
        pending = still
    if pending:
        raise RuntimeError(f"{len(pending)} query rows have no valid vector after {max_attempts} rounds")
    return results  # type: ignore[return-value]


def regression_record(example: Any, result: dict[str, Any], model_label: str) -> dict[str, Any]:
    source = example.source_episode
    value = result["value"]
    fallback = float(source.regression_fallback)
    return {
        "episode_id": source.episode_id,
        "table_id": source.table_id,
        "task_type": "regression",
        "model": model_label,
        "support_size": len(source.support_row_ids),
        # ``prediction`` is what the table metrics score, so it carries the
        # fallback when the answer did not parse; ``raw_prediction`` is the
        # model's own number or None.
        "prediction": fallback if value is None else float(value),
        "raw_prediction": value,
        "effective_prediction": fallback if value is None else float(value),
        "parsed": value is not None,
        "gold": float(source.query_target),
        "regression_scale": float(source.regression_scale),
        "regression_fallback": fallback,
        "probability_method": REGRESSION_METHOD,
        **{key: value for key, value in result.items() if key != "value"},
    }


def prediction_record(example: Any, result: dict[str, Any], model_label: str) -> dict[str, Any]:
    source = example.source_episode
    choices = list(source.class_choices)
    answers = list(example.answer_choices)
    probabilities = result["probabilities"]
    predicted = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "episode_id": source.episode_id,
        "table_id": source.table_id,
        "task_type": "classification",
        "model": model_label,
        "support_size": len(source.support_row_ids),
        "prediction": choices[predicted],
        "gold": source.query_target,
        "correct": choices[predicted] == source.query_target,
        "probabilities": dict(zip(choices, probabilities, strict=True)),
        "support_classes": choices,
        "probability_method": BATCH_METHOD if "batch_size" in result else PROBABILITY_METHOD,
        "elicited_answer_order": answers,
        **{key: value for key, value in result.items() if key != "probabilities"},
    }


def blocked_record(example: Any, error: BlockedPrompt, model_label: str) -> dict[str, Any]:
    """A partial-file placeholder keeping the resume prefix aligned."""

    source = example.source_episode
    task_type = source.task_type.value
    return {
        "episode_id": source.episode_id,
        "table_id": source.table_id,
        "task_type": task_type,
        "model": model_label,
        "support_size": len(source.support_row_ids),
        "gold": source.query_target,
        "probability_method": METHODS[task_type],
        "blocked": True,
        "block_reason": error.reason,
        "prompt_feedback": error.feedback,
    }


def load_partial(path: Path, examples: Sequence[Any], model_label: str,
                 method: str = PROBABILITY_METHOD) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= len(examples):
                raise ValueError("partial API result exceeds the frozen corpus")
            row = json.loads(line)
            if row.get("episode_id") != examples[index].source_episode.episode_id:
                raise ValueError("partial API result is not a frozen-corpus prefix")
            if row.get("model") != model_label:
                raise ValueError("partial API result belongs to another model")
            if row.get("probability_method") != method:
                raise ValueError("partial API result uses another prediction method")
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rendered", required=True)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--revision", default="gemini-3.8-flash")
    parser.add_argument("--label", default="gemini-3.8-flash-elicited")
    parser.add_argument("--out", required=True)
    parser.add_argument("--api", choices=("gemini", "openai"), default="gemini",
                        help="gemini: Gemini generateContent; openai: an OpenAI-compatible "
                             "Chat Completions endpoint (for example sandbase.ai)")
    parser.add_argument("--base-url", default=None,
                        help="API base URL (default: the URL of --api)")
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--max-output-cap", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--episode-ids", type=Path, default=None,
                        help="file with one episode id per line; only these episodes are scored")
    parser.add_argument("--task-type", choices=("classification", "regression"),
                        default="classification",
                        help="which task type's episodes to score")
    parser.add_argument("--reasoning", default="",
                        help="--api openai: off (DeepSeek thinking disabled) or a reasoning_effort "
                             "value such as low; empty: the model default")
    parser.add_argument("--batch-queries", type=int, default=0,
                        help="classification only: send up to this many query rows that share "
                             "one prompt prefix (one support draw) in one request (0: one per request)")
    parser.add_argument("--one-symbol-map", action="store_true",
                        help="with --batch-queries at k=0: give all queries of a task the answer "
                             "symbols of its first episode, so one request holds 32 queries of "
                             "a multiclass task; the probabilities go back to each episode's classes")
    parser.add_argument("--support-sets", type=int, default=0,
                        help="keep support draws 0..S-1 of a shared-support render (0: all)")
    parser.add_argument("--global-seed", type=int, default=20260820,
                        help="global_seed of the render's evaluation sampling")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the request count and the first request, and send nothing")
    add_tracking_arguments(parser)
    args = parser.parse_args()
    if args.base_url is None:
        args.base_url = DEFAULT_BASE_URLS[args.api]
    if args.batch_queries and args.task_type != "classification":
        raise ValueError("--batch-queries is for classification only")
    if args.one_symbol_map and not args.batch_queries:
        raise ValueError("--one-symbol-map needs --batch-queries")
    if args.concurrency < 1 or args.chunk_size < 1:
        raise ValueError("concurrency and chunk-size must be positive")
    if args.max_output_tokens < 1 or args.max_output_cap < args.max_output_tokens:
        raise ValueError("invalid output-token budget or cap")

    load_dotenv()
    api_key = os.environ.get(args.api_key_env)
    if not api_key and not args.dry_run:
        raise RuntimeError(f"API key environment variable is missing: {args.api_key_env}")

    from tabgym.core.artifacts import write_json_atomic
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    manifest = load_rendered_manifest(args.rendered)
    method = BATCH_METHOD if args.batch_queries else METHODS[args.task_type]
    examples = [
        example for example in iter_rendered_examples(args.rendered, manifest)
        if example.source_episode.task_type.value == args.task_type
    ]
    if args.episode_ids is not None:
        wanted = set(args.episode_ids.read_text(encoding="utf-8").split())
        examples = [example for example in examples if example.source_episode.episode_id in wanted]
        if len(examples) != len(wanted):
            raise ValueError(f"{len(wanted) - len(examples)} of the --episode-ids are not in the render")
    if args.support_sets:
        # Draw s of a task has the episode seed stable_seed(global_seed, task, s) in
        # every corpus of one sampling config (tools/subset_shared_render.py).
        from tabgym.core.ids import stable_seed

        seeds: dict[str, set[int]] = {}

        def kept(example: Any) -> bool:
            table = example.source_episode.table_id
            if table not in seeds:
                seeds[table] = {stable_seed(args.global_seed, table, s) for s in range(args.support_sets)}
            return example.source_episode.episode_seed in seeds[table]

        examples = [example for example in examples if kept(example)]
        if not examples:
            raise ValueError("no episode of the render has the seed of a kept support draw")
    batches: list[list[int]] = []
    #: episode id -> the first episode of its task, whose answer symbols it takes
    canonical: dict[str, Any] = {}
    if args.batch_queries:
        # Group the queries that share one prompt prefix (one support draw of
        # one task, or one task at k=0) and one answer set. The examples take
        # the group order, so the partial file stays a prefix of one fixed order.
        groups: dict[tuple[str, tuple[str, ...]], list[Any]] = {}
        for example in examples:
            if args.one_symbol_map:
                if "Labeled example" in example.prompt:
                    raise ValueError("--one-symbol-map is for k=0 renders only: support "
                                     "answers carry the symbols of their episode")
                key = (example.source_episode.table_id,
                       tuple(sorted(map(str, example.source_episode.class_choices))))
            else:
                key = (split_query(example.prompt)[0], tuple(example.answer_choices))
            groups.setdefault(key, []).append(example)
        examples = []
        for group in groups.values():
            # The render lists the queries of a draw class by class. A batch of
            # consecutive queries then holds one class, and the batch itself
            # tells the model the answer. A fixed shuffle mixes the classes.
            group = shuffled_group(group)
            if args.one_symbol_map:
                for example in group:
                    canonical[example.source_episode.episode_id] = group[0]
            for start in range(0, len(group), args.batch_queries):
                chunk = group[start : start + args.batch_queries]
                batches.append(list(range(len(examples), len(examples) + len(chunk))))
                examples.extend(chunk)
    if args.limit:
        examples = examples[:args.limit]
        batches = [[i for i in batch if i < args.limit] for batch in batches]
        batches = [batch for batch in batches if batch]
    def as_canonical(example: Any) -> Any:
        """The example under the answer symbols of its task's first episode."""

        canon = canonical.get(example.source_episode.episode_id)
        if canon is None or canon is example:
            return example
        from types import SimpleNamespace

        prefix = split_query(canon.prompt)[0]
        body = split_query(example.prompt)[1]
        return SimpleNamespace(source_episode=example.source_episode,
                               prompt=f"{prefix}\n\n{QUERY_MARKER}\n{body}\nAnswer:",
                               answer_choices=list(canon.answer_choices))

    if args.dry_run:
        requests_needed = len(batches) if args.batch_queries else len(examples)
        prompt_chars = (
            sum(len(batch_prompt(split_query(as_canonical(examples[b[0]]).prompt)[0],
                                 [split_query(examples[i].prompt)[1] for i in b],
                                 as_canonical(examples[b[0]]).answer_choices)[0]) for b in batches)
            if args.batch_queries else sum(len(example.prompt) for example in examples)
        )
        print(f"{len(examples)} {args.task_type} episodes; {requests_needed} requests; "
              f"{prompt_chars / 4 / 1e6:.1f}M prompt tokens (characters / 4)")
        if examples:
            first = (batch_prompt(split_query(as_canonical(examples[0]).prompt)[0],
                                  [split_query(examples[i].prompt)[1] for i in batches[0]],
                                  as_canonical(examples[0]).answer_choices)[0]
                     if args.batch_queries else examples[0].prompt)
            print("--- first request (start and end) ---")
            print(first[:1500] + "\n[...]\n" + first[-1500:])
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + ".partial.jsonl")
    rows = load_partial(partial, examples, args.label, method)
    print(
        f"{len(examples)} {args.task_type} episodes from {manifest.manifest_id}; "
        f"resuming after {len(rows)}",
        flush=True,
    )

    tracker = EpisodeTracker.start(
        args, label=args.label, episode_dir=args.rendered, out=out, total=len(examples),
        config={
            "model_name": args.model,
            "model_revision": args.revision,
            "probability_method": method,
            "task_type": args.task_type,
            "concurrency": args.concurrency,
            "api": args.api,
            "reasoning": args.reasoning,
            "batch_queries": args.batch_queries,
            "support_sets": args.support_sets or None,
            "rendered_manifest_id": manifest.manifest_id,
            "scorer": "episode_api",
            "resumed_from": len(rows),
        },
    )
    started = time.time()
    per_table: dict[str, int] = defaultdict(int)
    for row in rows:
        if not row.get("blocked"):
            per_table[row["table_id"]] += 1

    def score(example: Any) -> dict[str, Any]:
        try:
            result = request_probabilities(
                prompt=example.prompt,
                answer_choices=example.answer_choices,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                timeout=args.timeout,
                max_attempts=args.max_attempts,
                max_output_tokens=args.max_output_tokens,
                max_output_cap=args.max_output_cap,
                task_type=args.task_type,
                api=args.api,
                reasoning=args.reasoning,
            )
        except BlockedPrompt as error:
            return blocked_record(example, error, args.label)
        if args.task_type == "regression":
            return regression_record(example, result, args.label)
        return prediction_record(example, result, args.label)

    def score_batch(indices: list[int]) -> list[dict[str, Any]]:
        chunk = [examples[index] for index in indices]
        results = request_batch(
            examples=[as_canonical(example) for example in chunk], model=args.model, base_url=args.base_url, api_key=api_key,
            timeout=args.timeout, max_attempts=args.max_attempts,
            max_output_tokens=args.max_output_tokens, max_output_cap=args.max_output_cap,
            api=args.api, reasoning=args.reasoning,
        )
        records = []
        for example, result in zip(chunk, results, strict=True):
            canon = canonical.get(example.source_episode.episode_id, example)
            if canon is not example:
                # The answer order of the request is the order of the first
                # episode's classes; put the vector in this episode's order.
                by_class = dict(zip(map(str, canon.source_episode.class_choices),
                                    result["probabilities"], strict=True))
                result = {**result, "probabilities": [
                    by_class[str(value)] for value in example.source_episode.class_choices]}
            record = prediction_record(example, result, args.label)
            if canon is not example:
                record["elicited_answer_order"] = list(canon.answer_choices)
                record["symbol_map_episode_id"] = canon.source_episode.episode_id
            records.append(record)
        return records

    if args.batch_queries:
        # A request covers whole query groups, so resume starts at a group border.
        if rows and not any(batch[0] == len(rows) for batch in batches):
            rows = rows[: max(batch[0] for batch in batches if batch[0] <= len(rows))]
            partial.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
                               encoding="utf-8")
            per_table = defaultdict(int)
            for row in rows:
                per_table[row["table_id"]] += 1
        units = [batch for batch in batches if batch[0] >= len(rows)]
        steps = [units[i : i + args.concurrency] for i in range(0, len(units), args.concurrency)]
    else:
        steps = [list(range(start, min(start + args.chunk_size, len(examples))))
                 for start in range(len(rows), len(examples), args.chunk_size)]

    with partial.open("a", encoding="utf-8") as checkpoint, ThreadPoolExecutor(
        max_workers=args.concurrency,
    ) as pool:
        for step in steps:
            if args.batch_queries:
                batch_rows = [row for rows_of_batch in pool.map(score_batch, step) for row in rows_of_batch]
            else:
                batch_rows = list(pool.map(score, [examples[index] for index in step]))
            for row in batch_rows:
                rows.append(row)
                checkpoint.write(json.dumps(row, separators=(",", ":")) + "\n")
                if not row.get("blocked"):
                    per_table[row["table_id"]] += 1
            checkpoint.flush()
            done = len(rows)
            print(f"  {done}/{len(examples)}", flush=True)
            tracker.progress(done, ok=done, tables=len(per_table))

    blocked = [row for row in rows if row.get("blocked")]
    scored = [row for row in rows if not row.get("blocked")]
    versions = sorted({str(row["model_version"]) for row in scored})
    payload = {
        "format_version": "episode-baselines-v1",
        "model": args.label,
        "model_name": args.model,
        "model_revision": args.revision,
        "api_model_versions": versions,
        "probability_method": method,
        "task_type": args.task_type,
        "prompt_format": "plain",
        "episode_dir": str(Path(args.rendered).resolve()),
        "rendered_manifest_id": manifest.manifest_id,
        "split_manifest_id": getattr(manifest, "source_episode_manifest_id", None),
        "episode_count": len(scored),
        "succeeded": len(scored),
        "attempted": len(rows),
        "blocked_episodes": len(blocked),
        "blocked_episode_ids": [row["episode_id"] for row in blocked],
        "tables_scored": len(per_table),
        "elapsed_seconds": round(time.time() - started, 1),
        "inference_concurrency": args.concurrency,
        "api": args.api,
        "reasoning": args.reasoning or None,
        "batch_queries": args.batch_queries or None,
        "one_symbol_map": args.one_symbol_map,
        "support_sets": args.support_sets or None,
        "predictions": scored,
        "degenerate_tables": [],
    }
    write_json_atomic(out, payload)
    partial.unlink()
    tracker.summary({
        "episodes": len(scored),
        "blocked_episodes": len(blocked),
        "tables": len(per_table),
        "elapsed_seconds": payload["elapsed_seconds"],
        "accuracy": (
            sum(row["correct"] for row in scored) / len(scored)
            if scored and args.task_type == "classification" else None
        ),
        "parse_failure_rate": (
            sum(not row["parsed"] for row in scored) / len(scored)
            if scored and args.task_type == "regression" else None
        ),
        "output": str(out.resolve()),
    })
    tracker.finish()
    blocked_note = f" ({len(blocked)} blocked by the safety filter)" if blocked else ""
    print(
        f"{args.label}: {len(scored)} episodes over {len(per_table)} tables"
        f"{blocked_note} -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
