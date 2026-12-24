"""Aggregate an episode result file the way an evaluation cell is aggregated.

A finetuned checkpoint is scored by `run_evaluation_job`, which writes
`evaluation.json` (the run-level metrics) and then `aggregation/aggregation.json`
(per-table protocol metrics with bootstrap intervals). A model without SFT, an
API model or an external LLM is scored by `episode_llm.py`, which writes one
file with the prediction of every episode. This module gives such a file the
same two results, from the same functions, in `<file stem>.aggregation/`:

- `evaluation.json`: `status`, the metrics of `aggregate_prediction_rows` under
  the `test/` prefix, and the identity of the file it read.
- `aggregation/aggregation.json`: `run_aggregation_job` on the file's rows.

`episode_llm.py` runs it after each finished cell. For the files that exist:

    python -m tabgym.benchmark.episode_aggregate backfill DIR [DIR ...] [--jobs N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from tabgym.core.artifacts import write_json_atomic
from tabgym.data.label_corrections import is_corrected_family
from tabgym.benchmark.aggregate import AggregationJobConfig, run_aggregation_job
from tabgym.benchmark.predictions import materialize_prediction_rows
from tabgym.benchmark.task_metrics import aggregate_prediction_rows
from tabgym.core.ids import stable_id

NAME = re.compile(r"^(?P<benchmark>.+)-k(?P<k>\d+)-(?P<model>.+)-(?P<task>classification|regression)\.json$")


#: The artifact roots that a scoring host records in `episode_dir`: the box and
#: home root, and the root in the Cluster project space.
ROOT_MARKER = re.compile(r"/tabgym-artifacts/")


def _is_label_swap_successor(manifest: dict, manifest_id: str | None) -> bool:
    """True if `manifest` replaced the uncorrected render `manifest_id` at its path.

    `tools/replace_uncorrected_renders.py` put the corrected render at the path
    of each render of `UNCORRECTED_RENDER_MANIFEST_IDS` and removed the old one.
    The two renders differ only in the product-sentiment episodes.
    """

    from tabgym.data.label_guard import UNCORRECTED_RENDER_MANIFEST_IDS

    return (manifest_id in UNCORRECTED_RENDER_MANIFEST_IDS
            and str(manifest.get("source_episode_manifest_id", "")).startswith("label-corrected-full-"))


def local_render(episode_dir: str, manifest_id: str | None) -> tuple[Path, bool]:
    """This host's copy of the render that scored a file, and True if it is a successor.

    The recorded path is the scoring host's. A `<k>-corrected` render of the
    product-sentiment fix now sits at the plain `<k>` path with the same
    manifest (tools/replace_uncorrected_renders.py), so that path is tried as
    well. A copy counts if its manifest id is the one the file records. If no
    copy has that id, the corrected render that replaced an uncorrected render
    counts too, and the second value is True.
    """

    match = ROOT_MARKER.search(episode_dir)
    relative = episode_dir[match.end():] if match else None
    root = Path(os.environ.get("TABGYM_ARTIFACT_ROOT") or Path.home() / "tabgym-artifacts")
    candidates = [Path(episode_dir)]
    if relative:
        candidates += [root / relative, root / re.sub(r"-corrected(?=/rendered$)", "", relative)]
    successor = None
    for candidate in candidates:
        try:
            manifest = json.loads((candidate / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if manifest_id is None or manifest.get("manifest_id") == manifest_id:
            return candidate, False
        if successor is None and _is_label_swap_successor(manifest, manifest_id):
            successor = candidate
    if successor is not None:
        return successor, True
    raise FileNotFoundError(f"no copy of render {manifest_id} ({episode_dir}) on this host")


@lru_cache(maxsize=4)
def rendered_episodes(episode_dir: str, manifest_id: str | None = None) -> dict:
    """The rendered examples of a render, by episode id, from this host's copy."""

    from tabgym.post_training.materialize import iter_rendered_examples

    local, _ = local_render(episode_dir, manifest_id)
    return {example.source_episode.episode_id: example for example in iter_rendered_examples(local)}


def scored_row(row: dict, example) -> dict:
    """An episode row with the label fields that `run_evaluation_job` writes (task_metrics._classification_prediction)."""

    source = example.source_episode
    full = {**row, "source_family_id": source.source_family_id, "query_row_id": source.query_row_id,
            "support_row_ids": list(source.support_row_ids), "support_set_seed": getattr(source, "episode_seed", None)}
    if row["task_type"] != "classification":
        # episode_llm.py writes the effective prediction (after the support-median
        # fallback) as `prediction`; newer files also keep it under its own name.
        full.setdefault("effective_prediction", row["prediction"])
        return full
    # episode_llm.py writes classification rows in class labels: `prediction`, `gold`
    # and the keys of `probabilities` are labels. The evaluation rows also carry the
    # answer strings of the render.
    labels = list(source.class_choices)
    answers = dict(zip(labels, example.answer_choices, strict=True))
    by_label = {label: float((row.get("probabilities") or {}).get(label, 0.0)) for label in labels}
    predicted_label = row["prediction"] if row.get("prediction") in answers else max(by_label, key=by_label.get)
    counts = Counter(source.support_targets)
    available = bool(source.support_targets)
    full.update({
        "class_choices": labels, "gold_label": source.query_target, "predicted_label": predicted_label,
        "probabilities_by_label": by_label, "label_to_answer": answers,
        "gold": answers[source.query_target], "prediction": answers[predicted_label],
        "probabilities": {answers[label]: value for label, value in by_label.items()},
        "represented_class_count": len(counts) if available else None,
        "missing_classes": [label for label in labels if counts.get(label, 0) == 0] if available else None,
    })
    return full


def aggregation_dir(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".json") + ".aggregation")


def aggregate_episode_file(out: Path) -> Path | None:
    """Write the evaluation and the aggregation of one episode result file; the directory, or None if it has no rows."""

    match = NAME.match(out.name)
    if match is None:
        return None
    payload = json.loads(out.read_text())
    rows = payload.get("predictions") or []
    if not rows:
        return None
    target = aggregation_dir(out)
    identity = {"file": out.name, "episodes": len(rows), "rendered": payload.get("rendered_manifest_id"),
                "model": payload.get("model")}
    evaluation_id = stable_id("episode-evaluation", identity)
    evaluation = target / "evaluation.json"
    if evaluation.is_file() and json.loads(evaluation.read_text()).get("evaluation_id") == evaluation_id \
            and (target / "aggregation" / "aggregation.json").is_file():
        return target
    episodes = rendered_episodes(str(payload["episode_dir"]), payload.get("rendered_manifest_id"))
    _, successor = local_render(str(payload["episode_dir"]), payload.get("rendered_manifest_id"))
    if successor:
        # The successor render has the corrected class names. The file scored the
        # old names, so the rows of a corrected table do not match it. The loaders
        # drop that table from such a file anyway (label_guard.uncorrected_tables).
        rows = [row for row in rows if row["episode_id"] not in episodes
                or not is_corrected_family(episodes[row["episode_id"]].source_episode.source_family_id)]
        if not rows:
            return None
    missing = [row["episode_id"] for row in rows if row["episode_id"] not in episodes]
    if missing:
        raise ValueError(f"{len(missing)} episodes are not in the render {payload['episode_dir']}")
    rows = [scored_row(row, episodes[row["episode_id"]]) for row in rows]
    metrics = aggregate_prediction_rows(rows, metric_prefix="test")
    with tempfile.TemporaryDirectory() as scratch:
        manifest = materialize_prediction_rows(
            rows, scratch, evaluation_id=evaluation_id, training_job_id=f"episode:{payload.get('model')}",
            eval_manifest_id=str(payload.get("rendered_manifest_id")))
        config = AggregationJobConfig(
            prediction_artifact_dir=scratch, prediction_manifest_id=manifest.manifest_id,
            output_dir=str(target / "aggregation"), benchmark=match["benchmark"],
            model_label=str(payload.get("model") or match["model"]), support_size=int(match["k"]))
        run_aggregation_job(config)
    write_json_atomic(evaluation, {
        "status": "complete", "evaluation_id": evaluation_id, "source": out.name,
        "config": {"benchmark": match["benchmark"], "support_size": int(match["k"]),
                   "model_label": payload.get("model"), "engine": payload.get("engine")},
        "prediction_count": len(rows), "metrics": metrics,
    })
    return target


def current(out: Path) -> bool:
    """True if the aggregation of ``out`` is newer than the file, so a backfill can skip it without reading it."""

    target = aggregation_dir(out)
    try:
        return min((target / "evaluation.json").stat().st_mtime,
                   (target / "aggregation" / "aggregation.json").stat().st_mtime) >= out.stat().st_mtime
    except OSError:
        return False


def _one(path: str) -> tuple[str, str]:
    try:
        return path, "done" if aggregate_episode_file(Path(path)) else "skipped"
    except Exception as error:  # one bad file must not stop the backfill
        return path, f"failed: {error!r}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("backfill",))
    parser.add_argument("dirs", type=Path, nargs="+", help="directories of episode result files (episode-llm)")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    files = sorted({str(path) for folder in args.dirs for path in folder.glob("*.json")
                    if NAME.match(path.name) and not current(path)})
    counts: dict[str, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        # Files of one render are next to each other in name order; a chunk keeps
        # them on one worker, whose render cache then loads each render once.
        for path, status in pool.map(_one, files, chunksize=max(1, min(16, len(files) // (4 * args.jobs) or 1))):
            counts[status.split(":")[0]] = counts.get(status.split(":")[0], 0) + 1
            if status.startswith("failed"):
                print(f"{Path(path).name}: {status}", flush=True)
    print(f"{len(files)} files: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
