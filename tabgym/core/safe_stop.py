"""Stop a training run or an evaluation at a safe point, and exit 75.

The GPU manager moves a job to another GPU. It asks the job to stop with
SIGUSR1, SIGTERM or the file `<output_dir>/.safe-stop`. The signal handler
only sets a flag. The job reads the flag at its safe points: a training run
at each step end (it saves a checkpoint and stops), an evaluation after each
chunk of predictions is on disk. Then the job exits with `SAFE_STOP_EXIT`,
and the next copy of the job continues from that point.

A Slurm preemption also sends SIGTERM. With this handler, the run saves at
the end of the current step if the grace time is sufficient.
"""

from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path

#: The exit code of a job that stopped on request. It is EX_TEMPFAIL of sysexits.h.
SAFE_STOP_EXIT = 75
#: The exit code of a training copy that stopped because another owner has the run
#: claim. The launcher does not mark such a run as failed: the run belongs to the other owner.
RUN_OWNED_ELSEWHERE_EXIT = 76
#: The request file in the output directory of the job.
SAFE_STOP_FILE = ".safe-stop"
#: The minimum interval between two reads of the request file.
FILE_CHECK_SECONDS = 30.0

_requested = False
_training_stopped = False
_watch: Path | None = None
_checked_at: float | None = None


class SafeStopExit(SystemExit):
    """The job stopped on request. The exit code is `SAFE_STOP_EXIT`."""

    def __init__(self) -> None:
        super().__init__(SAFE_STOP_EXIT)


def process_start_time() -> float:
    """Give the start time of this process as a Unix time."""

    try:
        stat = Path("/proc/self/stat").read_text()
        # The fields after the command name; field 22 (index 19 here) is the start time in ticks.
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime "):
                return int(line.split()[1]) + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        pass
    return _IMPORT_TIME


_IMPORT_TIME = time.time()
_START_TIME = process_start_time()


def _handler(signum, frame) -> None:
    global _requested
    _requested = True
    # os.write is safe in a signal handler; print is not.
    os.write(2, f"safe stop: signal {signum}, the job stops at the next safe point\n".encode())


def install(path: str | Path | None = None) -> None:
    """Set the handlers of SIGUSR1 and SIGTERM. Also watch the request file at `path`."""

    signal.signal(signal.SIGUSR1, _handler)
    signal.signal(signal.SIGTERM, _handler)
    if path is not None:
        watch_file(path)


def watch_file(path: str | Path) -> None:
    """Read `path` as a request file. A file older than this process is stale and has no effect."""

    global _watch, _checked_at
    _watch = Path(path)
    _checked_at = None


def force_file_check() -> None:
    """Read the request file at the next call of `requested`."""

    global _checked_at
    _checked_at = None


def request() -> None:
    """Set the flag in this process."""

    global _requested
    _requested = True


def requested() -> bool:
    """Give True if a signal or a new request file asked this process to stop."""

    global _requested, _checked_at
    if _requested or _watch is None:
        return _requested
    now = time.monotonic()
    if _checked_at is not None and now - _checked_at < FILE_CHECK_SECONDS:
        return False
    _checked_at = now
    try:
        if _watch.stat().st_mtime >= _START_TIME:
            _requested = True
    except OSError:
        pass
    return _requested


def requested_on_any_rank() -> bool:
    """Give True on every rank if one rank has a request. Every rank must call it.

    Under torchrun the agent does not send SIGUSR1 to the workers, and each
    rank reads the file at a different time. A MAX all-reduce gives all ranks
    the same answer at the same step.
    """

    local = requested()
    try:
        import torch.distributed as dist
    except ImportError:
        return local
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return local
    import torch

    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    flag = torch.tensor([1 if local else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if int(flag.item()):
        request()
        return True
    return False


def mark_training_stopped() -> None:
    global _training_stopped
    _training_stopped = True


def training_stopped() -> bool:
    """Give True if the safe-stop callback stopped the Trainer."""

    return _training_stopped


def reset() -> None:
    """Clear the flags and the request file (for tests). The signal handlers stay."""

    global _requested, _training_stopped, _watch, _checked_at
    _requested = False
    _training_stopped = False
    _watch = None
    _checked_at = None


@contextlib.contextmanager
def tracking_survives_stop():
    """Start a tracking client inside this block so that its service ignores SIGTERM.

    A box unit stops with systemd's KillMode=control-group: SIGTERM goes to every
    process of the unit at once, the W&B service process (wandb-core) too. The
    service then dies before the job can close its run, and W&B shows the run as
    "crashed" instead of "preempted". A child process keeps an ignored signal, so
    a service started here keeps running until the job closes the run or the
    unit's stop timeout ends with SIGKILL. The handler of this process comes
    back after the block.
    """

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def finish_tracking_run(run) -> None:
    """Close the W&B run of a job that stopped on request. W&B then shows the run as "preempted".

    A plain finish() or an exit through SystemExit shows the run as "finished",
    the same as a complete job. The next copy of the job resumes the same run id,
    and its finish() sets the state to "finished" again.
    """

    if run is None:
        return
    try:
        run.mark_preempting()
        run.finish(exit_code=SAFE_STOP_EXIT)
    except Exception as error:  # pragma: no cover - backend/network dependent
        print(f"W&B run not marked as preempted: {error}", flush=True)
