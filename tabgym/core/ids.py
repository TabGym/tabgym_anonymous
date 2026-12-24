"""Canonical content identities for TabGym experiment artifacts."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


def _canonicalize(value: Any) -> Any:
    if is_dataclass(value):
        return _canonicalize(asdict(value))
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(item) for item in value]
        return sorted(items, key=canonical_json)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite floats cannot enter artifact identities")
        return value
    raise TypeError(f"unsupported identity value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Serialize supported values deterministically and reject non-finite floats."""

    return json.dumps(
        _canonicalize(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )


def stable_id(namespace: str, value: Any, *, digest_chars: int = 20) -> str:
    """Return a readable, versionable SHA-256 content identity."""

    if not namespace or any(char.isspace() for char in namespace):
        raise ValueError("namespace must be non-empty and contain no whitespace")
    if not 8 <= digest_chars <= 64:
        raise ValueError("digest_chars must be between 8 and 64")
    digest = sha256(canonical_json(value).encode("utf-8")).hexdigest()[:digest_chars]
    return f"{namespace}-{digest}"


def stable_seed(*parts: Any) -> int:
    """Return a deterministic NumPy-compatible 32-bit seed."""

    digest = sha256(canonical_json(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)
