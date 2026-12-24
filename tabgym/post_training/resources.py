"""What a training stage ran on, and what it cost.

Every stage writes its host, its accelerators and its elapsed GPU time into
``stage_meta.json`` and onto its W&B run. Output directories name the recipe
only, so two runs of one recipe on different hardware stay one recipe and
"which card, how long" is answered from the record.

Nothing here may raise: a probe failing on a CPU-only box, an odd driver, or a
container without NVML must cost provenance detail, never the training run.
"""

from __future__ import annotations

from datetime import datetime, UTC
import os
import platform
import socket
import time
from typing import Any

from tabgym.post_training.distributed import world_size

#: Scheduler variables worth keeping. A Slurm job id is how a run is traced back
#: to its allocation, its node, and its accounting record after the fact.
_SCHEDULER_ENV = (
    "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS",
    "SLURM_JOB_NODELIST", "SLURM_JOB_GPUS", "SLURM_CPUS_PER_TASK",
)

_BYTES_PER_GIB = 1024 ** 3


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _gib(value: Any) -> float | None:
    try:
        return round(float(value) / _BYTES_PER_GIB, 3)
    except (TypeError, ValueError):
        return None


def describe_devices() -> list[dict[str, Any]]:
    """One record per visible accelerator: which card, and how much of it.

    Indices are the process's own visible ordinals, which is what the run
    actually used; ``CUDA_VISIBLE_DEVICES`` in the compute record maps them back
    to the machine's physical numbering.
    """

    try:
        import torch
    except Exception:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        devices = []
        for index in range(torch.cuda.device_count()):
            entry: dict[str, Any] = {"index": index}
            try:
                properties = torch.cuda.get_device_properties(index)
                entry["name"] = properties.name
                entry["total_memory_gib"] = _gib(properties.total_memory)
                entry["capability"] = f"{properties.major}.{properties.minor}"
                entry["multi_processor_count"] = getattr(
                    properties, "multi_processor_count", None
                )
            except Exception:
                entry["name"] = "unknown"
            devices.append(entry)
        return devices
    except Exception:
        return []


def describe_compute() -> dict[str, Any]:
    """The machine, the scheduler allocation, and the accelerators."""

    record: dict[str, Any] = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scheduler": {
            name.lower(): os.environ[name]
            for name in _SCHEDULER_ENV
            if os.environ.get(name)
        },
        "devices": describe_devices(),
    }
    record["device_count"] = len(record["devices"])
    if world_size() > 1:
        # Under torchrun each rank sees only its own device.
        record["world_size"] = world_size()
    # A single readable label for reporting and W&B tags. Distinct names are
    # joined so a mixed allocation is visible rather than silently reduced.
    names = sorted({device.get("name", "unknown") for device in record["devices"]})
    record["accelerator"] = " + ".join(names) if names else "cpu"
    try:
        import torch

        record["torch_version"] = torch.__version__
        record["cuda_version"] = torch.version.cuda
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            # Present only where NVML is reachable; absent under some containers.
            driver = getattr(torch.cuda, "driver_version", None)
            record["driver_version"] = str(driver()) if callable(driver) else None
    except Exception:
        pass
    return record


def peak_memory_gib() -> list[dict[str, Any]]:
    """Per-device peak allocation, which is what a rerun has to fit into."""

    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [
            {
                "index": index,
                "peak_allocated_gib": _gib(torch.cuda.max_memory_allocated(index)),
                "peak_reserved_gib": _gib(torch.cuda.max_memory_reserved(index)),
            }
            for index in range(torch.cuda.device_count())
        ]
    except Exception:
        return []


class ResourceUsage:
    """Elapsed wall-clock and GPU time for one training stage.

    GPU time is wall-clock multiplied by the number of devices the stage held.
    That is the accounting unit a cluster bills and the number to compare
    against a budget: a run is charged for the cards reserved for it, not for
    the fraction of each one it managed to saturate.
    """

    def __init__(self, compute: dict[str, Any] | None = None) -> None:
        self.compute = compute if compute is not None else describe_compute()
        self.device_count = int(self.compute.get("device_count") or 0)
        # Each torchrun rank sees one device, so GPU time counts every rank.
        self.world_size = world_size()
        self.started_at = _utc_now()
        self._started = time.monotonic()

    def snapshot(self) -> dict[str, Any]:
        """Usage so far. Safe to call more than once."""

        wall_clock = max(0.0, time.monotonic() - self._started)
        gpu_seconds = wall_clock * (
            self.world_size if self.world_size > 1 else self.device_count
        )
        return {
            "started_at": self.started_at,
            "completed_at": _utc_now(),
            "wall_clock_seconds": round(wall_clock, 3),
            "wall_clock_hours": round(wall_clock / 3600.0, 4),
            "device_count": self.device_count,
            "accelerator": self.compute.get("accelerator", "cpu"),
            "gpu_seconds": round(gpu_seconds, 3),
            "gpu_hours": round(gpu_seconds / 3600.0, 4),
            "peak_memory": peak_memory_gib(),
        }


def tracking_tags(compute: dict[str, Any]) -> list[str]:
    """Host and card as W&B tags, so a run is filterable by what it ran on."""

    tags = [f"host:{compute.get('host', 'unknown')}"]
    accelerator = compute.get("accelerator")
    if accelerator:
        tags.append(f"gpu:{accelerator}")
    count = compute.get("device_count")
    if count:
        tags.append(f"gpus:{count}")
    return tags
