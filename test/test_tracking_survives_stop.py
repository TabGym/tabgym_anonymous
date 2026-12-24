"""A tracking service started inside tracking_survives_stop ignores SIGTERM; the caller keeps its handler."""

import signal
import subprocess
import sys
from pathlib import Path

from tabgym.core import safe_stop


def _ignores_sigterm(pid: int) -> bool:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("SigIgn:"):
            return bool(int(line.split()[1], 16) & (1 << (signal.SIGTERM - 1)))
    raise AssertionError("no SigIgn line")


def test_child_started_inside_ignores_sigterm_and_handler_returns():
    def handler(signum, frame):
        pass

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        with safe_stop.tracking_survives_stop():
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            assert _ignores_sigterm(child.pid)
            child.terminate()
            try:
                child.wait(timeout=1)
                survived = False
            except subprocess.TimeoutExpired:
                survived = True
            assert survived
        finally:
            child.kill()
            child.wait()
        assert signal.getsignal(signal.SIGTERM) is handler
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_child_started_outside_dies_on_sigterm():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert not _ignores_sigterm(child.pid)
    child.terminate()
    assert child.wait(timeout=5) != 0
