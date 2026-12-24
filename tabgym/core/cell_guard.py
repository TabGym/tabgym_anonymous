"""Stop two machines from scoring the same evaluation cell.

A cell is one evaluation directory, `<run>/evaluations/<benchmark>/k<k>`, under
the artifact root. Cluster and the GPU boxes have separate artifact roots, and
Cluster cannot open a connection to the boxes. A box can reach Cluster, so
Cluster's artifact tree is the one shared record: a box writes its claim there,
and a Slurm job reads the claims on its own file system.

`check` exits 0 if the caller can score the cell and 3 if another owner has it.
It reports the cell as owned elsewhere if one of these is true:

- The local mirror (`results/aggregations`) has a complete `evaluation.json`.
- The box-a index of finished results (`tabgym/core/finished_index.py`) lists the cell.
- Cluster (or, on Cluster, the local tree) has a complete `evaluation.json`.
- A claim from another host or process has a heartbeat younger than
  `--stale-after` seconds.
- A claim has a `moved_to` owner that is not the caller. The GPU manager
  writes `moved_to` when it moves a cell. Only that owner can take the cell,
  also when the old job is dead or Slurm requeues it under the same job ID.
- A `running` evaluation has a `partial/progress.json` that changed in the last
  `--stale-after` seconds. A record left by a dead job does not block.

A claim by a Slurm job that runs blocks also when its heartbeat is old. A
claim by a Slurm job that `squeue` no longer lists, or lists as pending, is
dead at once, and so is the progress that job wrote. Slurm requeues a preempted
job under its job ID, and the job waits as PENDING with no process on the cell;
another job can then take the cell, and the requeued job skips it when it
starts (2026-12-01: three 27B cells waited behind pending owners). Thus the `afterany` link of a timed-out cell takes
the cell when it starts, and does not wait for the stale limit. Where `squeue`
is not available, the heartbeat alone decides.

`claim` writes the claim file and `release` removes it. The caller refreshes
the claim with `claim` again while it runs. On a box the claim also goes to
Cluster; if Cluster does not answer, the box writes a warning and continues.

A result that a box finishes stays on the box, and Cluster's copy of the box-a
index gets it only at the next archive run. Without more, the Cluster feeders
find no result and no claim after the release, and submit the cell again. So a
box `release` of a finished cell adds the index line of its result to
`finished-index.jsonl` on the box itself, on Cluster and on the other boxes: the
complete `evaluation.json` of a cell, or the output file of an `<out>.claim`
cell (`episode_llm.py`).

Set `TABGYM_EVAL_FORCE=1` to score a cell that the guard reports as owned.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

CLAIM_NAME = ".eval-claim.json"
OWNED_ELSEWHERE = 3


def on_cluster() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID")) or socket.getfqdn().endswith("host.example.org")


def ssh_command() -> list[str]:
    home = Path.home()
    transport = os.environ.get(
        "TABGYM_RSYNC_SSH",
        f"ssh -F /dev/null -i {home}/.ssh/id_ed25519 -o BatchMode=yes "
        f"-o UserKnownHostsFile={home}/.ssh/known_hosts -o ConnectTimeout=15 "
        f"-o ControlMaster=auto -o ControlPath={home}/.ssh/cm-%C -o ControlPersist=30m",
    )
    host = os.environ.get("TABGYM_SSH_HOST", "user@example.org")
    return [*shlex.split(transport), host]


def remote_dir(relative: str) -> str:
    return f"{os.environ.get('TABGYM_REMOTE_ARTIFACTS', 'tabgym-artifacts')}/{relative}"


def run_remote(script: str) -> str | None:
    if os.environ.get("TABGYM_SSH_HOST") == "":
        # A machine with no claim host: the claim is local only.
        return None
    try:
        done = subprocess.run(
            [*ssh_command(), script], capture_output=True, text=True, timeout=60,
            # ssh reads its stdin. A caller in a `while read` loop would lose the rest of its lines.
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError) as error:
        print(f"eval guard: WARNING: Cluster did not answer ({error})", file=sys.stderr)
        return None
    if done.returncode != 0:
        print(f"eval guard: WARNING: Cluster check failed: {done.stderr.strip()}", file=sys.stderr)
        return None
    return done.stdout


def slurm_queue_state(job: str) -> str | None:
    """Return the `squeue` state of a job, "" if Slurm does not list it, None if unknown."""
    try:
        done = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=30
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if done.returncode != 0:
        return "" if "Invalid job id" in done.stderr else None
    return done.stdout.strip()


# `squeue` still lists a job for some seconds after it ends. A job in one of
# these states holds no cell, so the next link of a chain can take it at once.
# PREEMPTED is not here: a training run claim (tabgym/post_training/run_claim.py)
# stays with a requeued job.
ENDED_STATES = {"COMPLETING", "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT",
                "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"}
# An evaluation claim stays only with a job that runs. A job in one of these
# states has no process: it waits for a node, also after Slurm requeued it.
WAITING_STATES = {"PENDING", "PREEMPTED", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD",
                  "SPECIAL_EXIT", "RESV_DEL_HOLD"}
EVAL_IDLE_STATES = ENDED_STATES | WAITING_STATES


def slurm_job_alive(owner: str | None, queue_state=slurm_queue_state,
                    idle_states: set[str] = ENDED_STATES) -> bool | None:
    """Tell if the Slurm job of a claim owner is in the queue and not in `idle_states`.

    None if the owner is no Slurm job or the queue does not answer."""
    job = (owner or "").rpartition(":")[2]
    if not job.startswith("slurm-"):
        return None
    state = queue_state(job.removeprefix("slurm-"))
    return None if state is None else bool(state) and state not in idle_states


def eval_claim_alive(owner: str | None, queue_state=slurm_queue_state) -> bool | None:
    """Tell if the Slurm job of an evaluation claim runs: a pending job holds no cell."""
    return slurm_job_alive(owner, queue_state, EVAL_IDLE_STATES)


def read_cell_state(cell: Path) -> dict:
    """Read the parts of one cell that decide ownership, on this file system.

    The claim directory of an episode result is `<out>.claim`. The scorer writes
    `<out>` only when it has every prediction, so a file there is a complete result.
    """
    state: dict = {"now": time.time()}
    output = cell.with_name(cell.name.removesuffix(".claim"))
    try:
        if cell.name.endswith(".claim") and output.stat().st_size > 0:
            state["evaluation"] = {"status": "complete", "evaluation_id": output.name}
    except OSError:
        pass
    for key, name in (("evaluation", "evaluation.json"), ("claim", CLAIM_NAME)):
        try:
            state[key] = json.loads((cell / name).read_text())
        except (OSError, ValueError):
            pass
    try:
        state["progress_mtime"] = (cell / "partial" / "progress.json").stat().st_mtime
    except OSError:
        pass
    if state.get("claim"):
        state["claim_job_alive"] = eval_claim_alive(state["claim"].get("owner"))
    return state


# The same reader runs on Cluster through ssh, with the standard library only.
REMOTE_READER = """
import json, subprocess, sys, time
from pathlib import Path
cell = Path.home() / sys.argv[1]
state = {"now": time.time()}
try:
    if cell.name.endswith(".claim") and cell.with_name(cell.name[:-6]).stat().st_size > 0:
        state["evaluation"] = {"status": "complete", "evaluation_id": cell.name[:-6]}
except OSError:
    pass
for key, name in (("evaluation", "evaluation.json"), ("claim", sys.argv[2])):
    try:
        state[key] = json.loads((cell / name).read_text())
    except (OSError, ValueError):
        pass
try:
    state["progress_mtime"] = (cell / "partial" / "progress.json").stat().st_mtime
except OSError:
    pass
job = (state.get("claim") or {}).get("owner", "").rpartition(":")[2]
if job.startswith("slurm-"):
    try:
        done = subprocess.run(["squeue", "-h", "-j", job[6:], "-o", "%T"], capture_output=True, text=True, timeout=30)
        if done.returncode == 0:
            queue = done.stdout.strip()
            state["claim_job_alive"] = bool(queue) and queue not in sys.argv[3].split(",")
        elif "Invalid job id" in done.stderr:
            state["claim_job_alive"] = False
    except (subprocess.TimeoutExpired, OSError):
        pass
print(json.dumps(state))
"""


def read_remote_state(relative: str) -> dict | None:
    script = f"python3 -c {shlex.quote(REMOTE_READER)} {shlex.quote(remote_dir(relative))} {CLAIM_NAME} {','.join(sorted(EVAL_IDLE_STATES))}"
    out = run_remote(script)
    if out is None:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(f"eval guard: WARNING: cannot read the Cluster reply: {out!r}", file=sys.stderr)
        return None


def same_owner(a: str | None, b: str | None) -> bool:
    """Two owner names name one job: equal, or the same Slurm job on any node.

    Slurm requeues a preempted job under its job ID, often on another node, so
    the node part of ``<host>:slurm-<id>`` changes while the job stays the same.
    """

    if a is None or b is None:
        return False
    if a == b:
        return True
    slurm = [name.rpartition(":")[2] for name in (a, b)]
    return slurm[0].startswith("slurm-") and slurm[0] == slurm[1]


def owner_reason(state: dict, where: str, me: str, stale_after: float) -> str | None:
    evaluation = state.get("evaluation") or {}
    if evaluation.get("status") == "complete":
        return f"{where} has a complete evaluation ({evaluation.get('evaluation_id')})"
    claim = state.get("claim")
    moved_to = (claim or {}).get("moved_to")
    if moved_to:
        # The GPU manager moved the cell. Only the new owner can take it, also
        # when the old job is dead or Slurm requeues it under the same ID.
        if same_owner(moved_to, me):
            return None
        return f"{where} has a claim moved to {moved_to}"
    if claim and state.get("claim_job_alive") is False and not same_owner(claim.get("owner"), me):
        # The job that wrote the claim and the progress has left the queue.
        return None
    if claim and not same_owner(claim.get("owner"), me) and state.get("claim_job_alive") is True:
        # A Slurm job that runs keeps its claim, also with an old heartbeat.
        return f"{where} has a claim by the running job {claim.get('owner')} since {claim.get('started')}"
    if claim and not same_owner(claim.get("owner"), me) and state["now"] - claim.get("heartbeat", 0) < stale_after:
        return f"{where} has a live claim by {claim.get('owner')} since {claim.get('started')}"
    progress = state.get("progress_mtime")
    if evaluation.get("status") == "running" and progress and state["now"] - progress < stale_after:
        if not (claim and same_owner(claim.get("owner"), me)):
            return f"{where} has a running evaluation that wrote progress {int(state['now'] - progress)} s ago"
    return None


def owner_id() -> str:
    job = os.environ.get("SLURM_JOB_ID")
    return f"{socket.gethostname().split('.')[0]}:{'slurm-' + job if job else os.getppid()}"


def cmd_check(args: argparse.Namespace) -> int:
    if os.environ.get("TABGYM_EVAL_FORCE") == "1":
        print("eval guard: TABGYM_EVAL_FORCE=1, no ownership check")
        return 0
    me = args.owner or owner_id()
    states = [("this host", read_cell_state(args.artifact_root / args.cell))]
    # An episode result (claim `<out>.claim`) is `results/<out>` in the mirror and
    # `<out>` in the index. An evaluation cell is `results/aggregations/<cell>`
    # in the mirror and `<cell>/evaluation.json` in the index.
    episode = args.cell.endswith(".claim")
    mirror = args.repo / "results" / args.cell if episode else args.repo / "results" / "aggregations" / args.cell
    states.append(("the results/ mirror", read_cell_state(mirror)))
    # Cluster has no results/ mirror, and the archive removes finished cells there.
    # The box-a index of finished results covers both.
    sys.path.insert(0, str(args.repo))
    from tabgym.core.finished_index import finished_header
    indexed = args.cell.removesuffix(".claim") if episode else f"{args.cell}/evaluation.json"
    header = finished_header(args.artifact_root / indexed, args.artifact_root)
    if header:
        evaluation = {"status": "complete", "evaluation_id": indexed} if episode else header
        states.append(("the box-a index", {"now": time.time(), "evaluation": evaluation}))
    if not on_cluster():
        remote = read_remote_state(args.cell)
        if remote is not None:
            states.append(("Cluster", remote))
    for where, state in states:
        reason = owner_reason(state, where, me, args.stale_after)
        if reason:
            print(f"eval guard: skip {args.cell}: {reason}")
            return OWNED_ELSEWHERE
    return 0


def cmd_claim(args: argparse.Namespace) -> int:
    me = args.owner or owner_id()
    cell = args.artifact_root / args.cell
    cell.mkdir(parents=True, exist_ok=True)
    path = cell / CLAIM_NAME
    try:
        previous = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        previous = {}
    now = time.time()
    claim = {
        "owner": me,
        "started": previous.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "heartbeat": now,
    }
    if previous.get("moved_to") and not same_owner(previous["moved_to"], me):
        # A refresh keeps the record of a move. When the new owner takes the
        # cell, the record goes and the normal rules apply again.
        claim["moved_to"] = previous["moved_to"]
    path.write_text(json.dumps(claim))
    if not on_cluster():
        target = remote_dir(args.cell)
        run_remote(
            f"mkdir -p {shlex.quote(target)} && "
            f"printf %s {shlex.quote(json.dumps(claim))} > {shlex.quote(target + '/' + CLAIM_NAME)}"
        )
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    me = args.owner or owner_id()
    path = args.artifact_root / args.cell / CLAIM_NAME
    # A claim moved to another owner stays: only that owner can take the cell.
    try:
        claim = json.loads(path.read_text())
        moved_to = claim.get("moved_to")
        if same_owner(claim.get("owner"), me) and not (moved_to and not same_owner(moved_to, me)):
            path.unlink()
    except (OSError, ValueError):
        pass
    if not on_cluster():
        target = shlex.quote(f"{remote_dir(args.cell)}/{CLAIM_NAME}")
        # The remote test compares the names as text: a move to the same Slurm
        # job on another node keeps the claim, and the heartbeat makes it stale.
        mine = shlex.quote('"moved_to": *' + json.dumps(me).replace(".", "[.]"))
        run_remote(
            f"grep -qF {shlex.quote(json.dumps(me))} {target} 2>/dev/null"
            f" && {{ ! grep -qE '\"moved_to\": *\"' {target} || grep -qE {mine} {target}; }}"
            f" && rm -f {target}; true"
        )
        line = finished_line(args.artifact_root, args.cell, args.repo)
        if line:
            announce(line, args.artifact_root)
    return 0


def announce(line: dict, root: Path) -> None:
    """Add the index line of a finished result to every copy of the index: this box's, Cluster's and the other boxes'.

    Every host then counts the cell as done at once, before any sync. A host
    that does not answer gets the line at the next publish
    (ops/publish_finished_index.sh)."""

    text = json.dumps(line)
    with (root / "finished-index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")
    command = f"printf '%s\\n' {shlex.quote(text)} >> {shlex.quote(remote_dir('finished-index.jsonl'))}"
    run_remote(command)
    me = socket.gethostname().split(".")[0]
    for box in os.environ.get("TABGYM_BOXES", "box-b box-a cpu-box").split():
        if box.split(".")[0] == me:
            continue
        try:
            subprocess.run(["ssh", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", box,
                            f"printf '%s\\n' {shlex.quote(text)} >> tabgym-artifacts/finished-index.jsonl"],
                           capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, OSError):
            print(f"eval guard: WARNING: {box} did not get the finished line", file=sys.stderr)


def finished_line(root: Path, cell: str, repo: Path) -> dict | None:
    """The finished-index line of the result of `cell` on this host, or None if it has none."""

    sys.path.insert(0, str(repo))
    from tabgym.core.finished_index import episode_header

    if cell.endswith(".claim"):
        relative = cell.removesuffix(".claim")
    else:
        relative = f"{cell}/evaluation.json"
    path = root / relative
    try:
        payload = json.loads(path.read_text())
        stat = path.stat()
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if cell.endswith(".claim"):
        header = episode_header(payload)
    elif payload.get("status") == "complete":
        header = {"status": "complete", "evaluation_id": payload.get("evaluation_id")}
    else:
        return None
    return {"path": relative, "size": stat.st_size, "mtime": stat.st_mtime, "header": header}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("check", "claim", "release"))
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--cell", required=True, help="cell directory relative to the artifact root")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--owner",
        help="claim owner; it must not change when the same job restarts (default: host plus Slurm job or parent PID)",
    )
    parser.add_argument("--stale-after", type=float, default=1200.0)
    args = parser.parse_args()
    return {"check": cmd_check, "claim": cmd_claim, "release": cmd_release}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
