"""One chat-completion call against an OpenAI-compatible endpoint."""

from __future__ import annotations

import os

import requests


def openai_chat_completion(request: dict, *, base_url: str, api_key_env: str | None,
                           timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"teacher API key environment variable is missing: {api_key_env}")
        headers["Authorization"] = f"Bearer {key}"
    response = requests.post(base_url.rstrip("/") + "/chat/completions",
                             json=request, headers=headers, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return {
        "text": payload["choices"][0]["message"]["content"],
        "completion_tokens": payload.get("usage", {}).get("completion_tokens"),
        "response_id": payload.get("id"),
    }
