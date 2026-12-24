"""W&B tracking for the standalone episode scorers.

`tabgym/benchmark/job.py` opens a W&B run for every trained-adapter evaluation
because it has a training config to inherit project, entity, group and tags
from. `episode_llm.py` and `episode_baselines.py` have no such config: they are
CLI scripts over a frozen episode corpus, so their numbers reached the
leaderboard through their JSON artifacts alone and a running baseline was
invisible until its file landed. This gives both the same live view.

Nothing here can fail a scoring run. W&B is imported lazily, every call is
guarded, and a backend that is unreachable degrades to a message on stderr: the
artifact on disk stays the result of record. The message is printed rather than
warned because episode_baselines.py silences warnings globally, which hid the
first version of this failing outright.
"""

from __future__ import annotations

import contextlib
import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

from tabgym.core import safe_stop
from tabgym.core.ids import stable_id

#: A corpus directory names its suite and support size, e.g.
#: `.../beyondarena-core/k128/rendered`. A render variant of a support size
#: adds a suffix, e.g. `.../multabench-core-budget64k/k8-corrected/rendered`.
_SUPPORT_SEGMENT = re.compile(r"^k(\d+)(?:-[\w-]+)?$")


def _unavailable(reason: str) -> None:
    print(f"W&B tracking unavailable; scoring continues locally: {reason}",
          file=sys.stderr, flush=True)


def _wandb_module():
    """The real package, or None.

    The repo root holds a `wandb/` run directory, so with `PYTHONPATH=.` an
    environment without the package imports that directory as a namespace
    package instead: the import succeeds and every attribute is missing.
    """

    import wandb

    if not hasattr(wandb, "init"):
        raise ImportError(
            f"imported {getattr(wandb, '__path__', wandb)!r}, which is not the wandb package"
        )
    return wandb


def describe_corpus(path: str | Path) -> tuple[str, int | None]:
    """Return `(suite, support_size)` read from an episode directory's path.

    The support size in the path is the one the corpus was sampled at, which is
    what the reader wants in a run name. It is a label, not a measurement: the
    realized support of an episode can be lower when a table is small, and the
    scored records carry that.
    """

    parts = Path(path).resolve().parts
    for index in range(len(parts) - 1, 0, -1):
        match = _SUPPORT_SEGMENT.match(parts[index])
        if match:
            return parts[index - 1], int(match.group(1))
    return Path(path).resolve().parent.name, None


def add_tracking_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the W&B options both episode scorers accept."""

    group = parser.add_argument_group("W&B tracking")
    group.add_argument(
        "--wandb-mode", default=os.getenv("WANDB_MODE", "online"),
        choices=("online", "offline", "disabled"),
        help="'disabled' skips tracking entirely (default: $WANDB_MODE or online)",
    )
    group.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT", "tabgym"))
    group.add_argument("--wandb-entity", default=os.getenv("WANDB_ENTITY") or None)
    group.add_argument(
        "--wandb-group", default="episode-evaluations",
        help="groups these scorers apart from the trained-adapter evaluations",
    )
    group.add_argument(
        "--wandb-tag", action="append", dest="wandb_tags", default=[],
        help="extra tag, repeatable",
    )
    group.add_argument(
        "--wandb-run-name", default=None,
        help="defaults to <label>-<suite>-k<support size>[-<task type>][-<answer transform>][-<decoding>]",
    )


def _run_path(out: str | Path) -> str:
    """The output path that names the run: relative to the artifact root, so a cell
    that moves between Cluster and a box reopens its own run. A path outside the
    root stays absolute."""

    from tabgym.core.finished_index import artifact_root, relative_path

    return relative_path(out, artifact_root()) or str(Path(out).resolve())


#: The x-axis of the scorer curves: the episode (or table) position of a log.
POSITION_METRIC = "progress/position"
#: The metric groups that the scorers log against POSITION_METRIC.
POSITION_GROUPS = ("episodes/*", "tables/*", "queries/*")


def _define_position_axis(run: Any) -> None:
    """Plot the scorer metrics against POSITION_METRIC, not against the W&B step."""

    with contextlib.suppress(Exception):
        run.define_metric(POSITION_METRIC)
        for group in POSITION_GROUPS:
            run.define_metric(group, step_metric=POSITION_METRIC)


class EpisodeTracker:
    """A W&B run for one episode-scoring process, or a no-op without one.

    The run id is content-addressed from the label, the output path (relative
    to the artifact root, so it is the same on every host) and the
    caller's `identity` (the contracts the artifact is scored under), so a
    requeued or resumed scorer reopens its own run rather than opening a second
    one for the same artifact, while a rescoring under a new contract opens a
    run of its own instead of extending the superseded one.
    """

    def __init__(self, run: Any = None, *, total: int = 0, started: float | None = None):
        self._run = run
        self._total = total
        self._started = started if started is not None else time.time()

    @classmethod
    def start(
        cls, args: argparse.Namespace, *, label: str, episode_dir: str | Path,
        out: str | Path, total: int, config: Mapping[str, Any] | None = None,
        identity: Mapping[str, Any] | None = None, name_suffix: str | None = None,
        variant: Sequence[str] = (),
    ) -> EpisodeTracker:
        started = time.time()
        if getattr(args, "wandb_mode", "disabled") == "disabled":
            return cls(None, total=total, started=started)
        suite, support_size = describe_corpus(episode_dir)
        # A scorer with --task-type puts the task type in the name, so the
        # regression run and the classification run of one cell differ.
        task_type = getattr(args, "task_type", None)
        # The variant (an answer transform, a sampled readout) separates cells
        # that score one corpus root in different ways.
        name = args.wandb_run_name or "-".join(
            part for part in (
                label, suite, None if support_size is None else f"k{support_size}", task_type,
                *variant,
            )
            if part
        )
        if name_suffix and not args.wandb_run_name:
            # One cell run as several processes (episode shards) is several runs;
            # without this they all carry the cell's name.
            name = f"{name}-{name_suffix}"
        payload = {
            "model_label": label,
            "suite": suite,
            "support_size": support_size,
            "episode_dir": str(Path(episode_dir).resolve()),
            "output": str(Path(out).resolve()),
            "episodes": total,
            **dict(config or {}),
        }
        try:
            run = _wandb_module().init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                id=stable_id("episode-evaluation-run", {
                    "label": label, "out": _run_path(out),
                    **({"identity": dict(identity)} if identity else {}),
                }),
                resume="allow",
                mode=args.wandb_mode,
                name=name,
                group=args.wandb_group,
                tags=[
                    "episode-evaluation", suite, label,
                    *([] if support_size is None else [f"k{support_size}"]),
                    *([] if not task_type else [task_type]),
                    *getattr(args, "wandb_tags", []),
                    *([] if not name_suffix else ["shard"]),
                ],
                config=payload,
            )
        except Exception as error:  # pragma: no cover - backend/network dependent
            _unavailable(str(error))
            return cls(None, total=total, started=started)
        _define_position_axis(run)
        print(f"W&B run: {getattr(run, 'url', None) or name}", flush=True)
        return cls(run, total=total, started=started)

    def progress(self, done: int, *, ok: int | None = None, tables: int | None = None) -> None:
        """Log one chunk boundary. `done` is the step, so a resume never rewinds."""

        if self._run is None:
            return
        elapsed = max(time.time() - self._started, 1e-9)
        metrics: dict[str, Any] = {
            "episodes/done": done,
            "episodes/fraction": done / self._total if self._total else None,
            "episodes/per_minute": done / elapsed * 60,
        }
        if ok is not None:
            metrics["episodes/ok"] = ok
            metrics["episodes/failed"] = done - ok
        if tables is not None:
            metrics["tables/scored"] = tables
        self._log({k: v for k, v in metrics.items() if v is not None}, step=done)

    def summary(self, values: Mapping[str, Any]) -> None:
        if self._run is None:
            return
        try:
            for key, value in values.items():
                self._run.summary[key] = value
        except Exception as error:  # pragma: no cover
            _unavailable(f"summary not recorded: {error}")

    def finish(self) -> None:
        if self._run is None:
            return
        with contextlib.suppress(Exception):  # pragma: no cover
            self._run.finish()
        self._run = None

    def finish_preempted(self) -> None:
        """Close the run of a scorer that stopped on request, so W&B shows it as "preempted"."""

        if self._run is None:
            return
        safe_stop.finish_tracking_run(self._run)
        self._run = None

    def _log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        # The position goes in as a metric, not as the W&B step. A run id
        # stays the same when a cell starts again from a shorter prefix (a
        # partial that was removed, a rescore), and W&B ignores each step
        # below the highest step of the run.
        try:
            self._run.log({**metrics, POSITION_METRIC: step})
        except Exception as error:  # pragma: no cover
            _unavailable(f"metrics not recorded: {error}")
            self._run = None

    def __enter__(self) -> EpisodeTracker:
        return self

    def __exit__(self, *_: Any) -> None:
        self.finish()
