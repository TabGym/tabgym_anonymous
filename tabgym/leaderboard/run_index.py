"""Every training run in the artifact tree, in one table.

One scan of ``$TABGYM_ARTIFACT_ROOT`` lists what a machine holds. Output
directories name the recipe rather than the host, so indexes from two machines
concatenate instead of colliding. Each row carries the run's identity, status,
the hardware it ran on, the GPU time it consumed and its selection metric.

    python -m tabgym.leaderboard.run_index
    python -m tabgym.leaderboard.run_index --status complete --json runs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from collections.abc import Iterator

from tabgym.core.paths import artifact_root, portable_artifact_path

#: Columns of the printed table, in order.
COLUMNS = (
    "status", "stage", "run", "job_id", "host", "accelerator",
    "gpu_hours", "metric", "value",
)


def iter_stage_meta(root: Path) -> Iterator[Path]:
    """Every stage record under the artifact tree.

    Checkpoint subdirectories never contain one, so this does not have to
    descend into them specially; a run contributes exactly one record.
    """

    yield from sorted(root.rglob("stage_meta.json"))


def _selected_metric(meta: dict[str, Any]) -> tuple[str | None, float | None]:
    """The run's own selection metric and its final value.

    Read from the config rather than guessed, because a classification-only run
    and a mixed run select on different metrics and reporting one as the other
    would compare two different quantities.
    """

    config = meta.get("config") or {}
    stage = config.get("sft") or config.get("grpo") or {}
    runtime = stage.get("runtime") or {}
    name = runtime.get("metric_for_best_model")
    if not name:
        return None, None
    scored = meta.get("task_metrics") or {}
    for key in (name, name.replace("eval_", "evaluation/"), f"evaluation/{name}"):
        if key in scored and isinstance(scored[key], (int, float)):
            return name, float(scored[key])
    return name, None


def describe_run(meta_path: Path, root: Path) -> dict[str, Any]:
    """One row: what the run is, where it ran, and what it cost."""

    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {
            "run": str(meta_path.parent), "status": "unreadable", "error": str(error),
        }
    config = meta.get("config") or {}
    compute = meta.get("compute") or {}
    resources = meta.get("resources") or {}
    metric_name, metric_value = _selected_metric(meta)
    run_dir = meta_path.parent
    try:
        run_label = str(run_dir.relative_to(root))
    except ValueError:
        run_label = str(run_dir)
    return {
        "run": run_label,
        "run_dir": portable_artifact_path(str(run_dir)),
        "status": meta.get("status", "unknown"),
        "stage": meta.get("stage") or config.get("stage"),
        "job_id": meta.get("job_id"),
        # Present only on a run whose identity predates machine-independent ids.
        "legacy_job_id": meta.get("legacy_job_id"),
        "base_model": config.get("base_model_name_or_path"),
        "train_manifest_id": meta.get("train_manifest_id"),
        "eval_manifest_id": meta.get("eval_manifest_id"),
        "host": compute.get("host"),
        "accelerator": compute.get("accelerator"),
        "device_count": compute.get("device_count"),
        "scheduler": compute.get("scheduler") or {},
        "started_at": resources.get("started_at") or meta.get("started_at"),
        "completed_at": resources.get("completed_at"),
        "wall_clock_hours": resources.get("wall_clock_hours"),
        "gpu_hours": resources.get("gpu_hours"),
        "peak_memory": resources.get("peak_memory") or [],
        "metric": metric_name,
        "value": metric_value,
        "final_model_path": portable_artifact_path(meta.get("final_model_path")),
        "wandb_url": (meta.get("wandb_run") or {}).get("url"),
    }


def scan_runs(root: Path | str | None = None) -> list[dict[str, Any]]:
    """Index every run under the artifact tree, newest-looking last."""

    base = Path(root) if root is not None else artifact_root()
    if not base.is_dir():
        return []
    return [describe_run(path, base) for path in iter_stage_meta(base)]


def total_gpu_hours(runs: list[dict[str, Any]]) -> float:
    """Compute spent by the indexed runs.

    Runs predating resource accounting contribute nothing rather than a guess:
    an invented number in a compute total is worse than a visibly partial one.
    """

    return round(sum(float(run.get("gpu_hours") or 0.0) for run in runs), 2)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_table(runs: list[dict[str, Any]]) -> str:
    rows = [COLUMNS] + [tuple(_cell(run.get(column)) for column in COLUMNS) for run in runs]
    widths = [max(len(row[index]) for row in rows) for index in range(len(COLUMNS))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in rows
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="artifact tree to scan")
    parser.add_argument("--status", default=None,
                        help="show only runs in this status (complete, running, ...)")
    parser.add_argument("--stage", default=None, help="show only this stage")
    parser.add_argument("--json", default=None, help="also write the full index here")
    args = parser.parse_args(argv)

    runs = scan_runs(args.root)
    if args.status:
        runs = [run for run in runs if run.get("status") == args.status]
    if args.stage:
        runs = [run for run in runs if run.get("stage") == args.stage]

    root = Path(args.root) if args.root else artifact_root()
    print(f"artifact root: {root}")
    print(f"{len(runs)} run(s), {total_gpu_hours(runs)} GPU-hours accounted")
    print()
    if runs:
        print(format_table(runs))
    unaccounted = [run for run in runs if run.get("gpu_hours") is None]
    if unaccounted:
        print()
        print(f"{len(unaccounted)} run(s) predate resource accounting and report "
              "no GPU time.")
    if args.json:
        destination = Path(args.json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(
            {"artifact_root": str(root), "runs": runs,
             "total_gpu_hours": total_gpu_hours(runs)},
            indent=2,
        ) + "\n")
        print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
