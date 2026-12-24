"""Ownership of one episode-scorer output file across Cluster and the boxes.

`episode_llm.py` and `episode_baselines.py` take a `CellClaim` before they
score. It runs `tabgym.core.cell_guard` on the cell `<out>.claim`, so two processes
on one host, on two boxes, or on a box and Cluster never score one output file
at the same time, and a box does not score an output that another host has
finished (the box-a index of finished results, or Cluster's copy).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path


class CellClaim:
    """Ownership of one output file across Cluster and the boxes.

    tabgym/core/cell_guard.py keeps the claim in the directory `<out>.claim`
    under the artifact root. A box also writes it on Cluster, so a Slurm job and
    a box unit never score the same file at once. An output outside the
    artifact root (a smoke run) takes no claim.
    """

    REFRESH_SECONDS = 300

    def __init__(self, out: Path):
        from tabgym.core.finished_index import artifact_root, relative_path

        self.root = artifact_root()
        relative = relative_path(out, self.root)
        self.cell = f"{relative}.claim" if relative else None
        self.refreshed = 0.0

    def owner(self) -> list[str]:
        # The owner name must stay the same when systemd restarts a box unit, so
        # the unit takes its own claim back. Slurm jobs use the guard's default.
        if os.environ.get("SLURM_JOB_ID"):
            return []
        try:
            cgroup = Path("/proc/self/cgroup").read_text()
        except OSError:
            cgroup = ""
        units = [part for part in cgroup.replace("\n", "/").split("/")
                 if part.startswith("tabgym-") and part.endswith(".service")]
        return ["--owner", f"{socket.gethostname().split('.')[0]}:{units[-1] if units else os.getpid()}"]

    def guard(self, action: str) -> int:
        return subprocess.run(
            [sys.executable, "-m", "tabgym.core.cell_guard", action, "--artifact-root", str(self.root),
             "--cell", self.cell, *self.owner()],
            # The guard runs ssh, which reads stdin: a scorer that a `while read`
            # loop starts must not pass the loop's lines on to it.
            stdin=subprocess.DEVNULL,
        ).returncode

    def take(self, check: bool = True) -> bool:
        """Take the claim; False if another job owns the cell.

        `check=False` takes it without the ownership check, for a run that
        scores a finished output again on purpose (--force, --rescore-errors).
        """

        if self.cell is None:
            return True
        if check and self.guard("check") != 0:
            print(f"another job owns {self.cell}, skipping", flush=True)
            return False
        self.guard("claim")
        self.refreshed = time.time()
        self.start_heartbeat()
        self.pull_partial()
        return True

    def start_heartbeat(self) -> None:
        """Refresh the claim every REFRESH_SECONDS from a thread until `release`.

        The scorer also refreshes the claim after each chunk. But one chunk can
        take longer than the stale limit of the guard (20 minutes), for example
        a fork chunk of 128 episodes at k=128. Then a Slurm worker finds the
        claim stale and scores the same cell at the same time (2026-11-30).
        """

        import threading

        self._stop = threading.Event()

        def beat() -> None:
            while not self._stop.wait(self.REFRESH_SECONDS):
                try:
                    self.guard("claim")
                    self.refreshed = time.time()
                except Exception as error:  # noqa: BLE001 - the next beat tries again
                    print(f"WARNING: claim refresh of {self.cell} failed: {error}", flush=True)

        self._thread = threading.Thread(target=beat, name="cell-claim-heartbeat", daemon=True)
        self._thread.start()

    def pull_partial(self) -> None:
        """Copy the partial of this cell from Cluster, if Cluster has more rows than this box.

        A launcher that does not copy it makes the box score again every
        episode that Cluster scored. The script does nothing on Cluster, and it
        only writes a warning if Cluster does not answer.
        """

        script = Path(__file__).resolve().parents[2] / "ops" / "pull_cluster_partial.sh"
        try:
            subprocess.run([str(script), str(self.root / self.cell.removesuffix(".claim"))],
                           stdin=subprocess.DEVNULL, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"WARNING: the Cluster partial of {self.cell} was not checked: {error}", flush=True)

    def refresh(self) -> None:
        if self.cell and time.time() - self.refreshed > self.REFRESH_SECONDS:
            self.guard("claim")
            self.refreshed = time.time()

    def release(self) -> None:
        stop = getattr(self, "_stop", None)
        if stop is not None:
            stop.set()
            self._thread.join(timeout=60)
        if self.cell:
            self.guard("release")
