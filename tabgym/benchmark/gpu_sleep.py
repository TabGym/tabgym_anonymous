"""Sleep mode of a vLLM scorer: free the GPU between two chunks and keep the model in host memory.

A request file next to the cell's safe-stop file asks for it: `<cell>/.gpu-sleep` for a
finetuned cell (tabgym/benchmark/job.py), `<out>.gpu-sleep` for an episode_llm output.
At the next chunk boundary, the scorer moves the weights to host memory (vLLM sleep level 1,
which drops the KV cache) and waits. While it waits, it keeps its claim fresh. When the file
is gone, it moves the weights back and continues with the next chunk, with no model load.
A safe stop during the sleep goes to the scorer's own safe-stop path.

    touch <cell>/.gpu-sleep     # the GPU is free after the current chunk
    rm <cell>/.gpu-sleep        # the scorer continues

The engine must start with sleep mode on (VllmScorer; on by default for box jobs, see enabled()).
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tabgym.core import safe_stop

SLEEP_FILE = ".gpu-sleep"
POLL_SECONDS = 10
KEEPALIVE_SECONDS = 120


def enabled() -> bool:
    """True if a new vLLM engine starts with sleep mode on.

    Sleep mode makes vLLM use its own memory allocator. It is on by default for box jobs
    (tested with Qwen3.5-2B on a box-b A40, 2026-11-23) and off for Slurm jobs,
    where no other user's run needs the card. TABGYM_VLLM_SLEEP_MODE=1 or 0 sets it.
    """
    value = os.environ.get("TABGYM_VLLM_SLEEP_MODE")
    if value is not None:
        return value != "0"
    return not os.environ.get("SLURM_JOB_ID")


def sleep_path(safe_stop_file: str | Path) -> Path:
    """The sleep request file next to a safe-stop file: `.safe-stop` becomes `.gpu-sleep`."""
    name = str(safe_stop_file)
    if name.endswith(safe_stop.SAFE_STOP_FILE):
        return Path(name[: -len(safe_stop.SAFE_STOP_FILE)] + SLEEP_FILE)
    return Path(name + SLEEP_FILE)


def maybe_sleep(scorer: Any, path: str | Path, keepalive: Callable[[], Any] | None = None) -> bool:
    """Sleep while the request file at `path` exists. Give True if the scorer slept.

    Call it at a chunk boundary, before the safe-stop check: a safe stop during the
    sleep returns at once, without waking the engine, and the caller then stops.
    """
    llm = getattr(scorer, "llm", None)
    path = Path(path)
    if llm is None or not getattr(scorer, "sleep_mode", False) or not path.exists():
        return False
    started = time.monotonic()
    print(f"gpu sleep: {path} exists; the weights go to host memory", flush=True)
    llm.sleep(level=1)
    print(f"gpu sleep: the GPU is free ({time.monotonic() - started:.0f} s)", flush=True)
    last_keepalive = 0.0
    while path.exists():
        safe_stop.force_file_check()
        if safe_stop.requested():
            print("gpu sleep: safe stop requested during the sleep", flush=True)
            return True
        if keepalive is not None and time.monotonic() - last_keepalive >= KEEPALIVE_SECONDS:
            keepalive()
            last_keepalive = time.monotonic()
        time.sleep(POLL_SECONDS)
    woke = time.monotonic()
    llm.wake_up()
    print(f"gpu sleep: awake after {woke - started:.0f} s (wake-up {time.monotonic() - woke:.0f} s)", flush=True)
    return True
