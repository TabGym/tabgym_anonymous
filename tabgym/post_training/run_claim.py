"""Stop two copies of one training run from writing to one output directory.

Rank 0 of a training run writes `.run-claim.json` in the output directory
before it reads `stage_meta.json`. The claim has the owner name, the start
time, a heartbeat and a `moved_to` owner. Another owner can take the claim
only if one of these is true:

- The claim file is missing.
- The claim names the same owner. The same Slurm job on another node is the
  same owner (`tabgym.core.cell_guard.same_owner`).
- The Slurm job of the owner left the queue.
- The owner is no Slurm job, and the heartbeat is older than `STALE_AFTER`
  seconds. A claim of a Slurm job in the queue is never stale.

From `acquire` to `release`, a daemon thread on rank 0 writes the heartbeat
every `REFRESH_SECONDS`, also while the run loads the model, scores a
checkpoint or exports. If the thread finds another owner in the claim, it
sets `lost`. The step callback and the runner then stop the run.

When the GPU manager moves a run, it writes `moved_to` in the claim. Then
only the `moved_to` owner can take the claim, also when the old job is dead
or Slurm requeues it under the same job ID.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any
from collections.abc import Callable

from tabgym.core.artifacts import write_text_atomic
from tabgym.core.cell_guard import owner_id, same_owner, slurm_job_alive

RUN_CLAIM = ".run-claim.json"
# The same limit as the evaluation cell guard.
STALE_AFTER = 1200.0
# The interval of the heartbeat thread. A run can save only every few hours.
REFRESH_SECONDS = 300.0


class RunOwnedElsewhere(RuntimeError):
    """Another owner has the claim on this output directory."""


def read_run_claim(output_dir: Path) -> dict | None:
    try:
        claim = json.loads((Path(output_dir) / RUN_CLAIM).read_text())
    except (OSError, ValueError):
        return None
    return claim if isinstance(claim, dict) else None


def run_owner() -> str:
    """Give the owner name of this process.

    A box unit uses its systemd unit name, so the unit takes its own claim back
    when systemd restarts it. A Slurm job and other processes use the name of
    the evaluation cell guard.
    """

    if not os.environ.get("SLURM_JOB_ID"):
        try:
            cgroup = Path("/proc/self/cgroup").read_text()
        except OSError:
            cgroup = ""
        units = [part for part in cgroup.replace("\n", "/").split("/")
                 if part.startswith("tabgym-") and part.endswith(".service")]
        if units:
            return f"{socket.gethostname().split('.')[0]}:{units[-1]}"
    return owner_id()


class RunClaim:
    """The claim of one owner on one training output directory."""

    def __init__(
        self,
        output_dir: Path,
        owner: str,
        *,
        alive: Callable[[str | None], bool | None] = slurm_job_alive,
        stale_after: float = STALE_AFTER,
    ):
        self.path = Path(output_dir) / RUN_CLAIM
        self.owner = owner
        self.alive = alive
        self.stale_after = stale_after
        # The reason why this owner lost the claim, written by the heartbeat thread.
        self.lost: str | None = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None

    def holder(self, claim: dict | None) -> str | None:
        """Give the owner that has the claim against this owner, or None if it is free."""

        if not claim:
            return None
        moved_to = claim.get("moved_to")
        if moved_to:
            return None if same_owner(moved_to, self.owner) else moved_to
        other = claim.get("owner")
        if same_owner(other, self.owner):
            return None
        alive = self.alive(other)
        if alive is False:
            return None
        if alive is None and time.time() - float(claim.get("heartbeat") or 0) >= self.stale_after:
            return None
        return other

    def write(self, claim: dict | None) -> None:
        now = time.time()
        moved_to = (claim or {}).get("moved_to")
        if moved_to and same_owner(moved_to, self.owner):
            # The new owner has the run now, so the normal rules apply again.
            moved_to = None
        record = {
            "owner": self.owner,
            "started": (claim or {}).get("started")
            or time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
            "heartbeat": now,
            "moved_to": moved_to,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(self.path, json.dumps(record))

    def acquire(self) -> None:
        claim = read_run_claim(self.path.parent)
        holder = self.holder(claim)
        if holder is not None:
            raise RunOwnedElsewhere(
                f"{self.path.parent} is owned by {holder} (claim {claim}); this owner is {self.owner}"
            )
        self.write(claim)
        # Two owners can take a free claim at the same time. The last write
        # wins, and the other owner stops here.
        if (read_run_claim(self.path.parent) or {}).get("owner") != self.owner:
            raise RunOwnedElsewhere(f"{self.path.parent}: another owner took the claim at the same time")

    def refresh(self) -> None:
        """Write a new heartbeat. Stop the run if another owner has the claim now."""

        self.check()
        with self.lock:
            claim = read_run_claim(self.path.parent)
            if claim and not same_owner(claim.get("owner"), self.owner):
                self.lost = f"{self.path.parent} is owned by {claim.get('owner')} now"
            moved_to = (claim or {}).get("moved_to")
            if moved_to and not same_owner(moved_to, self.owner):
                self.lost = f"{self.path.parent} moved to {moved_to}"
            if self.lost is None:
                self.write(claim)
        self.check()

    def check(self) -> None:
        """Raise `RunOwnedElsewhere` if this owner lost the claim."""

        if self.lost is not None:
            raise RunOwnedElsewhere(self.lost)

    def start_heartbeat(self, interval: float = REFRESH_SECONDS) -> None:
        """Write the heartbeat every `interval` seconds in a daemon thread until `stop`."""

        def beat() -> None:
            while not self.stopped.wait(interval):
                try:
                    self.refresh()
                except RunOwnedElsewhere:
                    return
                except OSError as error:
                    # A file system error does not stop the run; the next beat tries again.
                    print(f"run claim: WARNING: heartbeat failed: {error}", flush=True)

        self.stopped.clear()
        self.thread = threading.Thread(target=beat, name="run-claim-heartbeat", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            self.thread = None

    def release(self) -> None:
        """Remove the claim of this owner. A claim moved to another owner stays for that owner."""

        self.stop()
        with self.lock:
            claim = read_run_claim(self.path.parent)
            moved_to = (claim or {}).get("moved_to")
            if (claim and same_owner(claim.get("owner"), self.owner)
                    and not (moved_to and not same_owner(moved_to, self.owner))):
                self.path.unlink(missing_ok=True)


def build_run_claim_callback(claim: Any):
    """Refresh the claim at each save, and stop the run at a step end if the claim is lost.

    The heartbeat thread keeps the claim fresh between saves. Only rank 0 gets
    this callback.
    """

    from transformers import TrainerCallback

    class RunClaimCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            claim.refresh()

        def on_step_end(self, args, state, control, **kwargs):
            claim.check()

    return RunClaimCallback()
