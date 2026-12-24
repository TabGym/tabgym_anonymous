"""Correct wrong class names in a packaged table, and keep the frozen episodes.

MulTaBench's ``mt-product-sentiment`` table (SXSW brand-emotion tweets) has two
class names in the wrong positions. Upstream's ``data.csv`` calls the rows
"Positive" that the original CrowdFlower "Brands and Product Emotions" file
labels "No emotion toward brand or product", and calls the rows "No Sentiment"
that it labels "Positive emotion". A join on the tweet text matches 5014 of 5038
unique rows, and all of them follow this swap; "Negative" and "Cannot Say" are
correct.

The sampler hashes class names, so a new render of the corrected table would
draw other queries, other support and other symbols. This module keeps every
sampling decision instead: it renames the labels inside the frozen source
episodes, renders only the corrected tables again with the same demonstrations,
scores them, and puts their table metrics in place of the old ones in each
evaluation cell. A model's answer symbol for a row stays the same; only the
name next to that symbol in the prompt changes.

Usage:
    python -m tabgym.data.label_corrections fix-tasks --corpus DIR
    python -m tabgym.data.label_corrections mark-corrected --corpus DIR
    python -m tabgym.data.label_corrections render --config RENDER_CONFIG
    python -m tabgym.data.label_corrections compose --rendered RENDERED_DIR
    python -m tabgym.data.label_corrections eval-config --cell CELL [--render-config RENDER_CONFIG]
    python -m tabgym.data.label_corrections merge --cell CELL

CELL is the cell's path under the artifact root, which is also its path under
results/aggregations.
    python -m tabgym.data.label_corrections merge-episodes --file EPISODE_JSON --correction CORRECTED_JSON
    python -m tabgym.data.label_corrections rescore-episodes --name EPISODE_FILE_NAME
    python -m tabgym.data.label_corrections rename-baselines FILE [FILE ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Any
from collections.abc import Iterable

CORRECTION_VERSION = "mt-product-sentiment-names-v1"
#: Source family id to the rename that corrects it. Each rename is its own inverse.
LABEL_CORRECTIONS: dict[str, dict[str, str]] = {
    "mt-product-sentiment": {"Positive": "No Sentiment", "No Sentiment": "Positive"},
}
#: The largest class of each corrected family under the corrected names: the
#: CrowdFlower "No emotion toward brand or product" rows. Upstream calls them "Positive".
CORRECTED_MAJORITY: dict[str, str] = {"mt-product-sentiment": "No Sentiment"}
#: Suffix of the directory that holds a corrected subset next to the original render.
DIRECTORY_SUFFIX = "ps-names-v1"
#: Backup of a cell's uncorrected aggregation. The name does not start with
#: "aggregation", so neither the results mirror nor the explorer reads it.
BACKUP_NAME = "pre-label-correction.json"
CORRECTION_ROOT_ENV = "TABGYM_LABEL_CORRECTION_ROOT"


def corrected(family: str, label: str) -> str:
    return LABEL_CORRECTIONS.get(family, {}).get(label, label)


def is_corrected_family(family: str) -> bool:
    return family in LABEL_CORRECTIONS


def correction_root() -> Path:
    """Where scoring outputs go: outside the artifact root, which the results mirror copies."""

    return Path(os.environ.get(CORRECTION_ROOT_ENV, Path.home() / "tabgym-label-corrections"))


# --------------------------------------------------------------------------- tables


def correct_series(family: str, values):
    mapping = LABEL_CORRECTIONS[family]
    return values.map(lambda value: mapping.get(value, value) if isinstance(value, str) else value)


def write_correction_marker(corpus: str | Path, files: list[str], note: str = "") -> Path:
    """Write `label-correction-<version>.json` next to a corpus manifest.

    The marker says that the corpus's task and full-train files carry the
    corrected class names; `episode_baselines.full_train_label_names` reads it.
    """

    from tabgym.core.artifacts import write_json_atomic

    marker = Path(corpus) / f"label-correction-{CORRECTION_VERSION}.json"
    write_json_atomic(marker, {
        "correction_version": CORRECTION_VERSION,
        "label_corrections": LABEL_CORRECTIONS,
        "files": files,
        **({"note": note} if note else {}),
    })
    return marker


def mark_corrected(corpus: str | Path) -> Path:
    """Write the marker for a corpus whose builder wrote the corrected names.

    Each task file of a corrected family must have `CORRECTED_MAJORITY` as its
    largest class; a corpus with the upstream names is refused (run
    `fix-tasks` on it instead).
    """

    import pandas as pd

    root = Path(corpus)
    manifest = json.loads((root / "manifest.json").read_text())
    checked = 0
    for entry in manifest["tables"]:
        family = entry["source_family_id"]
        if not is_corrected_family(family):
            continue
        frame = pd.read_parquet(root / entry["path"])
        largest = frame[str(entry.get("target") or "target")].value_counts().idxmax()
        if largest != CORRECTED_MAJORITY[family]:
            raise SystemExit(f"{root / entry['path']}: largest class {largest!r}, not "
                             f"{CORRECTED_MAJORITY[family]!r}; the file has the upstream names")
        checked += 1
    if not checked:
        raise SystemExit(f"{root} has no table of a corrected family")
    return write_correction_marker(root, [], note=f"checked {checked} task files: corrected names")


def fix_task_files(corpus: str | Path) -> list[str]:
    """Rename the labels in a packaged corpus's pool and full-train files, once.

    A marker file records the correction, so a second run changes nothing.
    """

    import pandas as pd

    root = Path(corpus)
    marker = root / f"label-correction-{CORRECTION_VERSION}.json"
    if marker.exists():
        return []
    manifest = json.loads((root / "manifest.json").read_text())
    changed: list[str] = []
    for entry in manifest["tables"]:
        family = entry["source_family_id"]
        if not is_corrected_family(family):
            continue
        for relative in (entry["path"], entry["path"].replace(".parquet", ".train.parquet")):
            path = root / relative
            if not path.exists():
                continue
            frame = pd.read_parquet(path)
            target = str(entry.get("target") or "target")
            frame[target] = correct_series(family, frame[target])
            temporary = path.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)
            changed.append(relative)
    write_correction_marker(root, changed)
    return changed


def _corrected_table(table, episodes):
    """The table with corrected labels, whether or not its file was fixed already.

    The frozen episodes give the uncorrected label of each row they use. Only
    rows whose label the correction changes can tell the two files apart.
    """

    family = table.source_family_id
    labels = dict(table.target.items())
    old = matches = 0
    for episode in episodes:
        pairs = [(episode.query_row_id, episode.query_target),
                 *zip(episode.support_row_ids, episode.support_targets, strict=True)]
        for row, label in pairs:
            if corrected(family, label) == label:
                continue
            old += labels[row] == label
            matches += labels[row] == corrected(family, label)
    if old and not matches:
        return dataclasses.replace(table, target=correct_series(family, table.target))
    if matches and not old:
        return table  # the file on disk already carries the corrected names
    raise ValueError(f"{table.table_id}: rows match {old} old and {matches} corrected labels")


# ------------------------------------------------------------------------- episodes


def correct_episode(episode):
    """The same episode with every label renamed; rows, seed and symbols stay."""

    from tabgym.data.source_episodes import SourceEpisode

    family = episode.source_family_id
    if not is_corrected_family(family):
        return episode
    symbols = {corrected(family, label): symbol for label, symbol in episode.label_to_symbol}
    choices = tuple(sorted(corrected(family, label) for label in episode.class_choices))
    if choices != tuple(episode.class_choices):
        raise ValueError(f"{episode.table_id}: a correction must keep the set of class names")
    return SourceEpisode.build(
        split_manifest_id=episode.split_manifest_id,
        table_id=episode.table_id,
        source_family_id=family,
        task_type=episode.task_type,
        support_row_ids=episode.support_row_ids,
        query_row_id=episode.query_row_id,
        feature_ids=episode.feature_ids,
        episode_seed=episode.episode_seed,
        query_target=corrected(family, episode.query_target),
        target_protocol_id=episode.target_protocol_id,
        class_choices=choices,
        label_to_symbol=tuple((label, symbols[label]) for label in choices),
        support_targets=tuple(corrected(family, label) for label in episode.support_targets),
        regression_scale=episode.regression_scale,
        regression_fallback=episode.regression_fallback,
    )


def corrected_render_dir(rendered_output_dir: str | Path) -> Path:
    """`<root>/k16/rendered` -> `<root>/k16-ps-names-v1/rendered`."""

    rendered = Path(rendered_output_dir)
    return rendered.parent.with_name(f"{rendered.parent.name}-{DIRECTORY_SUFFIX}") / rendered.name


def render_corrected_subset(render_config: str | Path, output_dir: str | Path | None = None):
    """Render only the corrected tables' frozen episodes again, with corrected names.

    Each episode keeps its demonstrations: the render keeps the count the
    original render kept, and the dropped rows must be the same.
    """

    from tabgym.core.artifacts import write_json_atomic
    from tabgym.data.pipeline import MaterializationJobConfig, build_token_counter
    from tabgym.data.t4.tables import load_packaged_table
    from tabgym.core.ids import stable_id
    from tabgym.prompting.render import render_training_example
    from tabgym.post_training.materialize import (
        iter_rendered_examples,
        load_rendered_manifest,
        materialize_rendered_examples,
    )

    config = MaterializationJobConfig.from_json(render_config)
    source_dir = Path(config.rendered_output_dir)
    out = Path(output_dir) if output_dir else corrected_render_dir(source_dir)
    manifest = load_rendered_manifest(source_dir)
    if manifest.rendering_contract_id != config.rendering.contract_id:
        raise ValueError(f"{source_dir} was not rendered under {render_config}")
    originals = [
        example for example in iter_rendered_examples(source_dir, manifest)
        if is_corrected_family(example.source_episode.source_family_id)
    ]
    if not originals:
        raise ValueError(f"{source_dir} has no episode of a corrected table")
    corpus_path = Path(config.t4_corpus_manifest)
    entries = {entry["table_id"]: entry for entry in json.loads(corpus_path.read_text())["tables"]}
    token_counter = build_token_counter(config.rendering)
    tables: dict[str, Any] = {}
    rendered = []
    episode_map: dict[str, str] = {}
    by_table: dict[str, list[Any]] = {}
    for example in originals:
        by_table.setdefault(example.source_episode.table_id, []).append(example.source_episode)
    for table_id, episodes in by_table.items():
        table, _ = load_packaged_table(entries[table_id], corpus_path.parent)
        tables[table_id] = _corrected_table(table, episodes)
    for example in originals:
        episode = example.source_episode
        fixed = correct_episode(episode)
        new = render_training_example(
            tables[episode.table_id], fixed, config.rendering,
            token_counter=token_counter, retain_support=example.realized_support_count,
        )
        if (new.realized_support_count != example.realized_support_count
                or tuple(new.dropped_support_row_ids) != tuple(example.dropped_support_row_ids)):
            raise ValueError(f"{episode.episode_id}: the corrected render shows other demonstrations")
        if new.direct_completion != example.direct_completion:
            raise ValueError(f"{episode.episode_id}: the gold answer symbol changed")
        rendered.append(new)
        episode_map[episode.episode_id] = fixed.episode_id
    source_id = stable_id("label-corrected-source-episodes", {
        "correction_version": CORRECTION_VERSION,
        "source_episode_manifest_id": manifest.source_episode_manifest_id,
        "episode_ids": sorted(episode_map.values()),
    })
    written = materialize_rendered_examples(
        rendered, out,
        source_episode_manifest_id=source_id,
        rendering_contract_id=config.rendering.contract_id,
        shard_size=config.shard_size,
        parent_source_episode_manifest_id=manifest.source_episode_manifest_id,
    )
    write_json_atomic(out / "label-correction.json", {
        "format_version": "label-correction-render-v1",
        "correction_version": CORRECTION_VERSION,
        "label_corrections": LABEL_CORRECTIONS,
        "render_config": str(render_config),
        "input_manifest_id": manifest.manifest_id,
        "output_manifest_id": written.manifest_id,
        "table_ids": sorted(tables),
        "episode_count": len(rendered),
        "episode_id_map": dict(sorted(episode_map.items())),
    })
    return written


def composed_render_dir(rendered_output_dir: str | Path) -> Path:
    """`<root>/k16/rendered` -> `<root>/k16-corrected/rendered`."""

    rendered = Path(rendered_output_dir)
    return rendered.parent.with_name(f"{rendered.parent.name}-corrected") / rendered.name


def compose_corrected_render(rendered_output_dir: str | Path, output_dir: str | Path | None = None):
    """The whole render with the corrected tables' episodes in place of the old ones.

    New evaluations score this directly, so a cell needs no merge step. Every
    other episode is the original record unchanged, and each corrected episode
    is the record the corrected subset (`render_corrected_subset`) wrote for it,
    with the same demonstrations. The source episode set is new, so the
    manifest names the original set as its parent.
    """

    from tabgym.core.ids import stable_id
    from tabgym.post_training.materialize import (
        iter_rendered_examples,
        load_rendered_manifest,
        materialize_rendered_examples,
    )

    source = Path(rendered_output_dir)
    subset = corrected_render_dir(source)
    manifest = load_rendered_manifest(source)
    subset_manifest = load_rendered_manifest(subset)
    if subset_manifest.rendering_contract_id != manifest.rendering_contract_id:
        raise ValueError(f"{subset} was rendered under another contract than {source}")
    episode_map = json.loads((subset / "label-correction.json").read_text())["episode_id_map"]
    fixed = {example.source_episode.episode_id: example
             for example in iter_rendered_examples(subset, subset_manifest)}
    examples = []
    for example in iter_rendered_examples(source, manifest):
        old_id = example.source_episode.episode_id
        if old_id in episode_map:
            new_id = episode_map[old_id]
            if new_id not in fixed:
                raise ValueError(f"{old_id}: its corrected episode {new_id} is not in {subset}")
            examples.append(fixed[new_id])
        elif is_corrected_family(example.source_episode.source_family_id):
            raise ValueError(f"{old_id}: a corrected table's episode has no corrected render")
        else:
            examples.append(example)
    source_id = stable_id("label-corrected-full-source-episodes", {
        "correction_version": CORRECTION_VERSION,
        "source_episode_manifest_id": manifest.source_episode_manifest_id,
        "episode_ids": sorted(e.source_episode.episode_id for e in examples),
    })
    out = Path(output_dir) if output_dir else composed_render_dir(source)
    return materialize_rendered_examples(
        examples, out,
        source_episode_manifest_id=source_id,
        rendering_contract_id=manifest.rendering_contract_id,
        parent_source_episode_manifest_id=manifest.source_episode_manifest_id,
    )


# --------------------------------------------------------------------------- cells


def cell_copies(cell: str | Path) -> list[Path]:
    """The existing copies of a cell: under the artifact root and in the results mirror.

    `cell` is the path relative to the artifact root, for example
    `scale-end-v1/runs/tables-256k/evaluations/multabench/k16`.
    """

    from tabgym.core.paths import artifact_root, repo_root

    relative = Path(cell)
    candidates = [Path(artifact_root()) / relative, Path(repo_root()) / "results" / "aggregations" / relative]
    return [path for path in candidates if (path / "evaluation.json").exists()]


def correction_output_dir(cell: str | Path) -> Path:
    return correction_root() / DIRECTORY_SUFFIX / Path(cell)


def _local_path(recorded: str) -> str:
    """A recorded checkout path that also resolves on this machine.

    Cluster's home is /home/user and the boxes' is /data/home/user; a
    config written in another checkout is looked up in this one.
    """

    from tabgym.core.paths import repo_root, resolve_artifact_path

    text = resolve_artifact_path(recorded)
    candidates = [text]
    for old, new in (("/home/user/", "/data/home/user/"), ("/data/home/user/", "/home/user/")):
        if text.startswith(old):
            candidates.append(new + text[len(old):])
    if "/configs/" in text:
        candidates.append(str(Path(repo_root()) / "configs" / text.split("/configs/", 1)[1]))
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(f"none of {candidates} exists on this machine")


def _tail(path: str) -> tuple[str, ...]:
    return Path(path.replace("${TABGYM_ARTIFACT_ROOT}", "")).parts[-3:]


def find_render_config(eval_artifact_dir: str) -> Path:
    """The MulTaBench render config whose rendered corpus a cell was scored on."""

    from tabgym.data.pipeline import MaterializationJobConfig
    from tabgym.core.paths import repo_root

    matches = [
        path for path in sorted((Path(repo_root()) / "configs" / "benchmark").glob("multabench_*k[0-9]*.json"))
        if _tail(MaterializationJobConfig.from_json(path).rendered_output_dir) == _tail(eval_artifact_dir)
    ]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} render configs match {eval_artifact_dir}")
    return matches[0]


#: With this file in the correction root, `merge` only records the cell; a later
#: `merge --deferred` merges every recorded cell in one process. A batch on a
#: loaded node then pays the import cost of the aggregation code once.
DEFER_MERGE_FLAG = "defer-merge"
DEFERRED_MERGES = "deferred-merges.txt"


def write_correction_job(cell: str | Path, render_config: str | Path | None = None,
                         *, reuse: bool = True) -> Path:
    """An evaluation job identical to the cell's, on the corrected subset only.

    An existing job file is reused, which needs none of the evaluation imports.
    """

    existing = correction_output_dir(cell) / "evaluation-job.json"
    # A job file copied from another machine names that machine's paths.
    if (reuse and render_config is None and existing.exists()
            and Path(json.loads(existing.read_text())["training_config_path"]).exists()):
        return existing

    from tabgym.core.artifacts import read_json, write_json_atomic
    from tabgym.data.pipeline import MaterializationJobConfig
    from tabgym.benchmark.job import EvaluationJobConfig
    from tabgym.post_training.materialize import load_rendered_manifest

    copies = cell_copies(cell)
    if not copies:
        raise FileNotFoundError(f"no copy of {cell} on this machine")
    payload = dict(read_json(copies[0] / "evaluation.json")["config"])
    render_config = render_config or find_render_config(payload["eval_artifact_dir"])
    rendered = MaterializationJobConfig.from_json(render_config).rendered_output_dir
    if _tail(payload["eval_artifact_dir"]) != _tail(rendered):
        raise ValueError(f"{cell} was scored on {payload['eval_artifact_dir']}, not on {rendered}")
    subset = corrected_render_dir(rendered)
    payload.pop("evaluation_id", None)
    payload.update(
        training_config_path=_local_path(payload["training_config_path"]),
        eval_artifact_dir=str(subset),
        eval_manifest_id=load_rendered_manifest(subset).manifest_id,
        output_dir=str(correction_output_dir(cell)),
    )
    job = EvaluationJobConfig.from_dict(payload)
    out = Path(job.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evaluation-job.json"
    write_json_atomic(path, job.to_dict())
    return path


def _sorted_table_metrics(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (str(row["table_id"]), json.dumps(row["condition"], sort_keys=True)))


def merged_aggregation(cell_aggregation: dict[str, Any], correction_rows: list[dict[str, Any]],
                       correction: dict[str, Any]) -> dict[str, Any]:
    """The cell's aggregation with the corrected tables' metrics in place of the old ones."""

    from tabgym.benchmark.aggregate import _summarize_aggregation
    from tabgym.core.ids import stable_id

    config = cell_aggregation["config"]
    old_tables = {row["table_id"] for row in cell_aggregation["table_metrics"]
                  if is_corrected_family(row["source_family_id"])}
    new_tables = {row["table_id"] for row in correction_rows}
    if old_tables != new_tables:
        raise ValueError(f"corrected tables {sorted(new_tables)} do not replace {sorted(old_tables)}")
    kept = [row for row in cell_aggregation["table_metrics"] if row["table_id"] not in old_tables]
    summary = _summarize_aggregation(
        _sorted_table_metrics([*kept, *correction_rows]),
        grouping_fields=tuple(config.get("grouping_fields") or ()),
        bootstrap_replicates=int(config.get("bootstrap_replicates") or 0),
        bootstrap_seed=int(config.get("bootstrap_seed") or 0),
    )
    record = {
        "correction_version": CORRECTION_VERSION,
        "label_corrections": LABEL_CORRECTIONS,
        "original_aggregation_id": cell_aggregation["aggregation_id"],
        "original_prediction_manifest_id": cell_aggregation["prediction_manifest_id"],
        **correction,
    }
    return {
        **cell_aggregation,
        **summary,
        "aggregation_id": stable_id("label-corrected-aggregation", record),
        "label_correction": record,
    }


def merge_cell(cell: str | Path) -> dict[str, Any] | None:
    """Put the corrected tables' metrics into every copy of the cell on this machine.

    Returns None when each copy already carries this correction.
    """

    from tabgym.core.artifacts import read_json, write_json_atomic
    from tabgym.benchmark.aggregate import aggregate_predictions
    from tabgym.benchmark.predictions import iter_prediction_rows

    targets = cell_copies(cell)
    evaluation = read_json(correction_output_dir(cell) / "evaluation.json")
    if evaluation.get("status") != "complete":
        raise ValueError(f"the corrected evaluation of {cell} is not complete")
    # The recorded path is the scoring machine's; the copy sits next to the record.
    rows = list(iter_prediction_rows(correction_output_dir(cell) / "predictions"))
    merged = None
    for target in targets:
        path = target / "aggregation" / "aggregation.json"
        if not path.exists():
            continue
        current = read_json(path)
        if current.get("label_correction", {}).get("correction_version") == CORRECTION_VERSION:
            continue
        config = current["config"]
        correction_aggregation = aggregate_predictions(
            rows, None,
            bootstrap_replicates=int(config.get("bootstrap_replicates") or 0),
            bootstrap_seed=int(config.get("bootstrap_seed") or 0),
            grouping_fields=tuple(config.get("grouping_fields") or ()),
            benchmark=config.get("benchmark"),
        )
        merged = merged_aggregation(current, correction_aggregation["table_metrics"], {
            "correction_evaluation_id": evaluation["evaluation_id"],
            "correction_eval_manifest_id": evaluation["eval_manifest_id"],
            "correction_prediction_manifest_id": evaluation["prediction_manifest_id"],
        })
        backup = target / "aggregation" / BACKUP_NAME
        if not backup.exists():
            write_json_atomic(backup, current)
        write_json_atomic(path, merged)
    return merged


# ---------------------------------------------------------------- episode baselines


def merge_episode_file(path: str | Path, correction: str | Path) -> int:
    """Put a corrected episode-level baseline file's episodes in place of the old ones.

    Both files are `episode_llm` / `episode_api` outputs. The old episodes of a
    corrected table are dropped and the corrected file's episodes take their
    place; the old file is kept next to it with a `.pre-label-correction` suffix.
    """

    from tabgym.core.artifacts import write_json_atomic

    path, correction = Path(path), Path(correction)
    payload = json.loads(path.read_text())
    if payload.get("label_correction", {}).get("correction_version") == CORRECTION_VERSION:
        return 0
    fixed = json.loads(correction.read_text())
    key = _episode_list_key(payload)

    def family(row: dict[str, Any]) -> str:
        return str(row.get("source_family_id") or row["table_id"].rsplit("-f", 1)[0])

    kept = [row for row in payload[key] if not is_corrected_family(family(row))]
    added = [row for row in fixed[_episode_list_key(fixed)] if is_corrected_family(family(row))]
    if not added:
        raise ValueError(f"{correction} holds no episode of a corrected table")
    payload[key] = [*kept, *added]
    payload["label_correction"] = {
        "correction_version": CORRECTION_VERSION,
        "label_corrections": LABEL_CORRECTIONS,
        "correction_file": str(correction),
        "replaced_episodes": len(payload[key]) - len(kept),
    }
    backup = path.with_name(path.name + ".pre-label-correction")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    write_json_atomic(path, payload)
    return len(added)


def _episode_list_key(payload: dict[str, Any]) -> str:
    for key in ("predictions", "episodes"):
        if isinstance(payload.get(key), list):
            return key
    raise ValueError("episode file has no predictions list")


def episode_file_copies(name: str) -> list[Path]:
    """Every copy of an episode file on this machine; the explorer reads both roots."""

    from tabgym.core.paths import artifact_root, repo_root

    candidates = [Path(artifact_root()) / "episode-llm" / name, Path(repo_root()) / "results" / "episode-llm" / name]
    return [path for path in candidates if path.exists()]


def rescore_episode_file(name: str, *, python: str = "python") -> Path:
    """Score an LLM baseline again on the corrected subset and merge it into each copy.

    The scorer and its settings come from the file's own header: `episode_api`
    for an API model, `episode_llm` for a local one.
    """

    import subprocess
    import sys

    copies = episode_file_copies(name)
    if not copies:
        raise FileNotFoundError(f"no copy of {name} on this machine")
    header = json.loads(copies[0].read_text())
    rendered = corrected_render_dir(_local_path(header["episode_dir"]))
    out = correction_root() / DIRECTORY_SUFFIX / "episode-llm" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    task = "regression" if name.endswith("-regression.json") else "classification"
    if str(header["model"]).startswith("gemini"):
        command = [
            python, "-u", "-m", "tabgym.benchmark.episode_api", "--rendered", str(rendered),
            "--model", header["model_name"], "--revision", header["model_revision"],
            "--label", header["model"], "--out", str(out), "--task-type", task,
            "--concurrency", os.environ.get("GEMINI_EVAL_CONCURRENCY", "2"),
            "--wandb-tag", "api-model", "--wandb-tag", "elicited-probabilities",
        ]
    else:
        command = [
            python, "-u", "tabgym/benchmark/episode_llm.py", "--rendered", str(rendered),
            "--model", header["model_name"], "--revision", header["model_revision"],
            "--label", header["model"], "--out", str(out), "--task-type", task,
            "--batch-size", str(header.get("inference_batch_size") or 4),
            "--prompt-format", header.get("prompt_format") or "plain",
        ]
    if not out.exists():
        from tabgym.core.paths import repo_root

        environment = {**os.environ, "PYTHONPATH": str(repo_root())}
        subprocess.run(command, check=True, cwd=repo_root(), env=environment,
                       stdout=sys.stdout, stderr=sys.stderr)
    fixed = json.loads(out.read_text())
    if fixed.get("succeeded") != fixed.get("episode_count"):
        raise RuntimeError(f"{out}: {fixed.get('succeeded')} of {fixed.get('episode_count')} episodes succeeded")
    for copy in copies:
        merge_episode_file(copy, out)
    return out


def episode_id_map() -> dict[str, str]:
    """Old to corrected episode ids, from every corrected render on this machine."""

    from tabgym.core.paths import artifact_root

    mapping: dict[str, str] = {}
    for audit in Path(artifact_root()).glob(f"*/*-{DIRECTORY_SUFFIX}/rendered/label-correction.json"):
        mapping.update(json.loads(audit.read_text())["episode_id_map"])
    return mapping


def rename_baseline_labels(path: str | Path, ids: dict[str, str]) -> int:
    """Rename the class labels in a fitted baseline's episode file.

    A fitted baseline sees integer class codes, never the names, so the rename
    leaves every metric as it is. An episode id moves to its corrected id when
    a corrected render on this machine maps it.
    """

    from tabgym.core.artifacts import write_json_atomic

    path = Path(path)
    payload = json.loads(path.read_text())
    if payload.get("label_correction", {}).get("correction_version") == CORRECTION_VERSION:
        return 0
    key = _episode_list_key(payload)
    changed = 0
    for row in payload[key]:
        family = str(row.get("source_family_id") or str(row.get("table_id", "")).rsplit("-f", 1)[0])
        if not is_corrected_family(family) or row.get("task_type") != "classification":
            continue
        for field in ("gold", "prediction"):
            if row.get(field) is not None:
                row[field] = corrected(family, row[field])
        if isinstance(row.get("probabilities"), dict):
            row["probabilities"] = {corrected(family, label): value for label, value in row["probabilities"].items()}
        if row.get("support_classes"):
            row["support_classes"] = sorted(corrected(family, label) for label in row["support_classes"])
        row["episode_id"] = ids.get(row.get("episode_id"), row.get("episode_id"))
        changed += 1
    if not changed:
        return 0
    payload["label_correction"] = {
        "correction_version": CORRECTION_VERSION,
        "label_corrections": LABEL_CORRECTIONS,
        "renamed_episodes": changed,
    }
    write_json_atomic(path, payload)
    return changed


# ------------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fix = commands.add_parser("fix-tasks")
    fix.add_argument("--corpus", required=True)
    render = commands.add_parser("render")
    render.add_argument("--config", required=True)
    render.add_argument("--output")
    compose = commands.add_parser("compose")
    compose.add_argument("--rendered", required=True, help="the original rendered corpus directory")
    compose.add_argument("--output")
    job = commands.add_parser("eval-config")
    job.add_argument("--cell", required=True)
    job.add_argument("--render-config")
    merge = commands.add_parser("merge")
    merge.add_argument("--cell", action="append", default=[])
    merge.add_argument("--deferred", action="store_true", help="also merge every deferred cell")
    episodes = commands.add_parser("merge-episodes")
    episodes.add_argument("--file", required=True)
    episodes.add_argument("--correction", required=True)
    rescore = commands.add_parser("rescore-episodes")
    rescore.add_argument("--name", required=True, help="file name under episode-llm/")
    rescore.add_argument("--python", default="python")
    marked = commands.add_parser("mark-corrected")
    marked.add_argument("--corpus", required=True)
    baselines = commands.add_parser("rename-baselines")
    baselines.add_argument("files", nargs="+")
    args = parser.parse_args(argv)

    if args.command == "mark-corrected":
        print(f"wrote {mark_corrected(args.corpus)}")
    elif args.command == "fix-tasks":
        changed = fix_task_files(args.corpus)
        print(f"corrected {len(changed)} files" if changed else "already corrected")
    elif args.command == "render":
        written = render_corrected_subset(args.config, args.output)
        print(f"{written.manifest_id}: {written.example_count} examples")
    elif args.command == "compose":
        written = compose_corrected_render(args.rendered, args.output)
        print(f"{written.manifest_id}: {written.example_count} examples")
    elif args.command == "eval-config":
        print(write_correction_job(args.cell, args.render_config))
    elif args.command == "merge":
        cells = list(args.cell)
        deferred = correction_root() / DEFERRED_MERGES
        if args.deferred and deferred.exists():
            cells += [line for line in deferred.read_text().split() if line]
        if not args.deferred and (correction_root() / DEFER_MERGE_FLAG).exists():
            with deferred.open("a") as handle:
                handle.writelines(f"{cell}\n" for cell in cells)
            print(f"deferred {len(cells)} merges")
            return 0
        failed = 0
        for cell in dict.fromkeys(cells):
            try:
                merged = merge_cell(cell)
                print(cell, "already corrected" if merged is None else merged["aggregation_id"])
            except Exception as error:  # one bad cell must not stop the batch
                failed += 1
                print(f"FAILED {cell}: {type(error).__name__}: {error}")
        return 1 if failed else 0
    elif args.command == "rename-baselines":
        ids = episode_id_map()
        for name in args.files:
            print(f"{name}: renamed {rename_baseline_labels(name, ids)} episodes")
    elif args.command == "rescore-episodes":
        print(rescore_episode_file(args.name, python=args.python))
    else:
        print(f"replaced with {merge_episode_file(args.file, args.correction)} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
