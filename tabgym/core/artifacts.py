"""Atomic JSON artifact storage with content-identity verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from hashlib import sha256
import tempfile
from typing import Any, TypeVar
from collections.abc import Callable

from tabgym.core.ids import canonical_json


T = TypeVar("T")


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Atomically replace one JSON artifact in its destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(destination, canonical_json(payload) + "\n")


def write_text_atomic(path: str | Path, text: str) -> None:
    """Atomically replace one UTF-8 text artifact in its destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def jsonl_lines(content: bytes) -> list[str]:
    """Split JSONL on newlines only.

    str.splitlines() also breaks on U+2028, U+2029, U+0085 and several ASCII
    control characters. Those occur in real scraped cell text and survive into
    the payload because JSON is written with ensure_ascii=False, so splitlines()
    reports more records than the shard contains and rejects a valid artifact.
    """

    text = content.decode("utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n") if text else []


#: Suffix of a shard that is stored compressed (zstd). A shard ``rendered-00000.jsonl``
#: is on disk under that name or as ``rendered-00000.jsonl.zst``. A manifest names the
#: plain name and holds the checksum of the plain bytes, so the manifest ids and every
#: identity that hashes them are the same for both forms. Rendered text compresses 7
#: times, and a shared-support render 58 to 338 times, because its prompts repeat the
#: prefix of their support draw (measured 2026-12-05).
COMPRESSED_SUFFIX = ".zst"


def stored_shard(path: str | Path) -> Path:
    """The file of a shard on disk: ``path`` if it exists, else its compressed form."""

    plain = Path(path)
    if plain.exists():
        return plain
    packed = plain.with_name(plain.name + COMPRESSED_SUFFIX)
    return packed if packed.exists() else plain


def shard_exists(path: str | Path) -> bool:
    return stored_shard(path).exists()


def open_shard(path: str | Path):
    """A binary stream of the plain bytes of a shard, compressed or not. Use it as a context manager."""

    stored = stored_shard(path)
    if stored.name.endswith(COMPRESSED_SUFFIX):
        import io

        import pyarrow as pa

        return io.BufferedReader(pa.input_stream(str(stored), compression="zstd"), buffer_size=1 << 20)
    return stored.open("rb")


def open_shard_text(path: str | Path):
    """A text stream of a shard, compressed or not, in place of ``open(path)``; lines end at newlines only."""

    import io

    return io.TextIOWrapper(open_shard(path), encoding="utf-8", newline="\n")


def read_shard(path: str | Path) -> bytes:
    """The plain bytes of a shard, compressed or not."""

    with open_shard(path) as handle:
        return handle.read()


def shard_lines(path: str | Path):
    """The text lines of a shard, one at a time, split on newlines only (``jsonl_lines``)."""

    with open_shard(path) as handle:
        for raw in handle:
            line = raw.decode("utf-8")
            line = line[:-1] if line.endswith("\n") else line
            if line:
                yield line


def list_shards(directory: str | Path, pattern: str = "rendered-*.jsonl") -> list[Path]:
    """The shards of ``directory`` under their plain names, sorted, in either stored form."""

    root = Path(directory)
    names = {path.name for path in root.glob(pattern)}
    names |= {path.name[:-len(COMPRESSED_SUFFIX)] for path in root.glob(pattern + COMPRESSED_SUFFIX)}
    return [root / name for name in sorted(names)]


def compress_shard(path: str | Path, level: int = 9) -> tuple[int, int]:
    """Store a plain shard compressed and remove the plain file; return (plain bytes, stored bytes).

    The compressed file is read back and compared by checksum before the plain
    file goes. A shard that is compressed already is left as it is.
    """

    import pyarrow as pa

    plain = Path(path)
    packed = plain.with_name(plain.name + COMPRESSED_SUFFIX)
    if not plain.exists():
        if packed.exists():
            return 0, packed.stat().st_size
        raise FileNotFoundError(plain)
    temporary = packed.with_name(f".{packed.name}.tmp")
    digest = sha256()
    try:
        # One zstd frame for each 64 MiB of text; a zstd reader takes the frames as one stream.
        codec = pa.Codec("zstd", compression_level=level)
        with plain.open("rb") as source, temporary.open("wb") as target:
            for chunk in iter(lambda: source.read(64 << 20), b""):
                digest.update(chunk)
                target.write(codec.compress(chunk, asbytes=True))
        check = sha256()
        with pa.input_stream(str(temporary), compression="zstd") as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b""):
                check.update(chunk)
        if check.digest() != digest.digest():
            raise ValueError(f"the compressed copy of {plain} does not read back to the same bytes")
        os.replace(temporary, packed)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    size = plain.stat().st_size
    plain.unlink()
    return size, packed.stat().st_size


def file_sha256(path: str | Path) -> str:
    """The checksum of the plain bytes of a file; a compressed shard is read through its codec."""

    digest = sha256()
    with open_shard(path) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_typed_json(path: str | Path, loader: Callable[[dict], T]) -> T:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("typed artifact root must be a JSON object")
    return loader(payload)


def checkpoint_weights_sha256(checkpoint: Path | str) -> str:
    """The SHA-256 of the trained weights of a checkpoint directory.

    A LoRA checkpoint has ``adapter_model.safetensors``. A full-finetune
    checkpoint has ``model.safetensors``, or shards ``model-*.safetensors``;
    the digest of a sharded model is the hash of the shard digests in name order.
    """

    checkpoint = Path(checkpoint)
    for name in ("adapter_model.safetensors", "model.safetensors"):
        if (checkpoint / name).is_file():
            with (checkpoint / name).open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()
    shards = sorted(checkpoint.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"{checkpoint} has no adapter or model weights")
    combined = hashlib.sha256()
    for shard in shards:
        with shard.open("rb") as handle:
            combined.update(hashlib.file_digest(handle, "sha256").hexdigest().encode())
    return combined.hexdigest()


def forked_map(function, items, workers: int):
    """Give `function(item)` for each item, in order, from `workers` forked processes.

    The workers get the memory of the caller, so `function` can read module state that the
    caller set. The pool stops its workers with a message, not with a signal:
    `multiprocessing.Pool.terminate` sometimes waited without end for a worker here.
    After an error, the tasks that did not start are cancelled.
    """

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
    try:
        yield from pool.map(function, items)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
