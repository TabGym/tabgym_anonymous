"""Reuse the predictions of episodes that another prompt budget rendered identically.

A 64k-budget render and its 16k twin share their source episodes. Where the
16k budget did not drop a support row, the two rendered examples are the same
text, so a model gives the same prediction for both. An evaluation therefore
scores only the episodes whose rendered example differs from every finished
evaluation of the same model, and copies the prediction rows of the others.

Two entry points use this module:

- `run_evaluation_job` (finetuned checkpoints) and `episode_llm` (untrained
  models) call `reusable_evaluation_rows` and `reusable_episode_records` before
  they load a model. When every episode is reusable, the job loads no model.
- `python -m tabgym.benchmark.budget_reuse backfill` writes the 64k twin of
  every finished 16k cell whose 64k render is identical for every episode, so
  the 64k figures show that cell without GPU time.

An episode is reusable only when all of these are true:

- The source evaluation is complete and scored the same weights (training job,
  checkpoint step and adapter checksum, or model name and revision) with the
  same evaluator version, decoding limits, prompt format and engine. With
  `cross_engine_reuse` (`--cross-engine-reuse` for `episode_llm`), the engine
  can differ, and each source in the reuse record gives its engine.
- The source and target renders come from the same source-episode manifest, or
  from one family of shared-support corpora: a corpus that
  tools/subset_shared_render.py wrote from a corpus with more support sets
  names that corpus in `subset-of.json`, and set s of a task is the same
  episode in each corpus of the family. A shared1 cell thus gives its
  predictions to the shared4 cell of the same weights.
- The episode, prompt, completions and answer strings are byte-identical.
- The comparison reads the source render from disk, where every render has the
  corrected mt-product-sentiment names. A row scored on the old names never
  matches, because its episode id differs from the corrected one.

A finetuned cell can also name source cells in `content_match_sources`. A
render of a subset split gives each episode a new episode id and split id. For
these sources, `content_matched_rows` matches an episode by its content
(`content_key`) and writes the copied row under the target episode id. The
other conditions above stay the same, apart from the source-episode manifest.

The inference batch size can differ between source and target. A padded batch
changes a probability only in its last digits.

Usage:
    python -m tabgym.benchmark.budget_reuse backfill [--root DIR] [--dry-run]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Iterator

from functools import cache

from tabgym.core.ids import canonical_json
from tabgym.core.paths import artifact_root, portable_artifact_path, resolve_artifact_path

#: Name suffix of a 64k-budget render root and of its benchmark label.
BUDGET64K_SUFFIX = "-budget64k"
#: Name suffix of a 16k render directory that was budgeted with the Qwen3.5 tokenizer.
QWEN35_BUDGET_SUFFIX = "-qwen35-budget"
#: Name suffix of a five-digit positional regression render; its 64k twin keeps the suffix.
FIVE_DIGIT_SUFFIX = "-5digit-qwen35"
#: Stop reading a source render when this many shared episodes give no match.
NO_MATCH_PROBE = 500
REUSE_RECORD = "budget-reuse.json"
#: Record next to a subset corpus's rendered/ directory that names the corpus it came from.
SUBSET_RECORD = "subset-of.json"


def scoring_key(example: Any) -> str:
    """Digest of every part of a rendered example that reaches the model or the scorer."""

    payload = {
        "episode": example.source_episode.to_dict(),
        "prompt": example.prompt,
        "direct_completion": example.direct_completion,
        "reasoning_completion": example.reasoning_completion,
        "answers": example.answer_by_label,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


#: Episode fields that name an episode and its split, not its content. A render
#: of a subset split (tools/nearest_test_renders.py) gives the same episode new
#: values of these fields.
EPISODE_NAME_FIELDS = ("episode_id", "split_manifest_id")


def content_key(example: Any) -> str:
    """`scoring_key` without the episode and split ids."""

    episode = {key: value for key, value in example.source_episode.to_dict().items()
               if key not in EPISODE_NAME_FIELDS}
    payload = {
        "episode": episode,
        "prompt": example.prompt,
        "direct_completion": example.direct_completion,
        "reasoning_completion": example.reasoning_completion,
        "answers": example.answer_by_label,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def target_keys(examples: Iterable[Any]) -> dict[str, str]:
    """Scoring keys of the target episodes, by episode id."""

    return {example.source_episode.episode_id: scoring_key(example) for example in examples}


def local_path(recorded: str | None) -> Path | None:
    """A recorded artifact path, moved to this machine's artifact root."""

    if not recorded:
        return None
    return Path(resolve_artifact_path(portable_artifact_path(recorded)))


def _scored_examples(render: Path) -> Iterator[Any]:
    """The examples of `render`; every render on disk has the corrected names."""

    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    return iter_rendered_examples(render, load_rendered_manifest(render))


def matching_episodes(keys: dict[str, str], source_render: Path) -> set[str]:
    """Target episodes whose rendered example is identical in `source_render`."""

    matched: set[str] = set()
    shared = 0
    for example in _scored_examples(source_render):
        episode_id = example.source_episode.episode_id
        if episode_id not in keys:
            continue
        shared += 1
        if keys[episode_id] == scoring_key(example):
            matched.add(episode_id)
        elif not matched and shared >= NO_MATCH_PROBE:
            # Another arm on the same episodes (a card render, a masked render):
            # nothing in it will match, and its shards can be several GB.
            return set()
    return matched


def _source_episode_manifest_id(render: Path) -> str | None:
    manifest = render / "manifest.json"
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding="utf-8")).get("source_episode_manifest_id")


def episode_family(render: Path | None) -> set[str]:
    """Source-episode manifest ids whose episodes `render` holds: its own and, for a
    subset corpus, the one of the corpus that it came from."""

    if render is None:
        return set()
    ids = {_source_episode_manifest_id(render)}
    record = render.parent / SUBSET_RECORD
    if record.is_file():
        ids.add(json.loads(record.read_text(encoding="utf-8")).get("source_episode_manifest_id"))
    return ids - {None}


def _target_family(target_render: Path | None, target_episode_manifest_id: str | None) -> set[str]:
    return episode_family(target_render) | ({target_episode_manifest_id} - {None})


# ------------------------------------------------------------- finetuned checkpoints


#: Evaluation config fields that must agree for a prediction row to be reusable,
#: with the value that a config written before the field existed holds.
SAME_SCORING_FIELDS = {
    "training_job_id": None, "checkpoint_step": None, "checkpoint_sha256": None,
    "evaluator_version": None, "max_regression_new_tokens": None,
    "max_reasoning_new_tokens": None, "engine": "transformers",
    # A greedy cell never seeds a sampled one, nor the other way round.
    "regression_decoding": "greedy", "regression_samples": 16, "regression_temperature": 1.0,
}


def _evaluation_candidates(config: Any, training: Any) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Complete evaluations of the same weights, near the training run or the target cell."""

    roots = {Path(training.output_dir) / "evaluations", Path(config.output_dir).parent.parent}
    seen: set[Path] = set()
    for root in sorted(roots):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*/*/evaluation.json")):
            cell = path.parent.resolve()
            if cell in seen or cell == Path(config.output_dir).resolve():
                continue
            seen.add(cell)
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not _same_scoring(record, config):
                continue
            if record["config"].get("eval_manifest_id") == config.eval_manifest_id:
                continue
            yield path.parent, record


def _same_scoring(record: dict[str, Any], config: Any) -> bool:
    """True when `record` is a complete evaluation that scored like `config`."""

    recorded = record.get("config") or {}
    fields = {field: default for field, default in SAME_SCORING_FIELDS.items()
              if not (field == "engine" and getattr(config, "cross_engine_reuse", False))}
    return record.get("status") == "complete" and all(
        recorded.get(field, default) == getattr(config, field, default)
        for field, default in fields.items()
    )


def content_matched_rows(
    config: Any, examples: list[Any], skip: set[str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Rows of the cells in `config.content_match_sources`, by target episode id.

    A source row matches a target episode when the two rendered examples have
    the same `content_key`. The copied row gets the target episode id. The
    function does not look at the episodes in `skip`.
    """

    from tabgym.benchmark.predictions import iter_prediction_rows

    wanted: dict[str, Any] = {}
    for example in examples:
        if example.source_episode.episode_id in skip:
            continue
        key = content_key(example)
        if key in wanted:
            raise ValueError(f"two target episodes have the same content: "
                             f"{wanted[key].source_episode.episode_id}, {example.source_episode.episode_id}")
        wanted[key] = example
    rows: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for source in getattr(config, "content_match_sources", ()) or ():
        if len(rows) == len(wanted):
            break
        cell = local_path(source)
        record = json.loads((cell / "evaluation.json").read_text(encoding="utf-8"))
        if not _same_scoring(record, config):
            raise ValueError(f"{source} is not a complete evaluation that scored like this cell")
        recorded = record["config"]
        render = local_path(recorded.get("eval_artifact_dir"))
        if render is None or not (render / "manifest.json").is_file():
            raise FileNotFoundError(f"the render of {source} is not on this machine: "
                                    f"{recorded.get('eval_artifact_dir')}")
        targets: dict[str, Any] = {}
        for example in _scored_examples(render):
            target = wanted.get(content_key(example))
            if target is not None and target.source_episode.episode_id not in rows:
                targets[example.source_episode.episode_id] = target
        taken = 0
        for row in iter_prediction_rows(cell / "predictions"):
            target = targets.get(row.get("episode_id"))
            if target is None:
                continue
            episode = target.source_episode
            if (row.get("table_id") != episode.table_id
                    or row.get("query_row_id", episode.query_row_id) != episode.query_row_id):
                raise ValueError(f"{source}: row {row.get('episode_id')} disagrees with the matched episode")
            rows[episode.episode_id] = {**row, "episode_id": episode.episode_id}
            taken += 1
        sources.append({
            "evaluation_id": record.get("evaluation_id"),
            "eval_manifest_id": recorded.get("eval_manifest_id"),
            "source_episode_manifest_id": _source_episode_manifest_id(render),
            "output_dir": portable_artifact_path(str(cell)),
            "inference_batch_size": recorded.get("inference_batch_size"),
            "engine": recorded.get("engine", "transformers"),
            "match": "content",
            "reused_episodes": taken,
        })
    return rows, sources


def reusable_evaluation_rows(
    config: Any, training: Any, examples: list[Any], target_episode_manifest_id: str | None,
    target_render: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Prediction rows that finished evaluations of the same checkpoint already hold.

    Returns the rows by episode id and a record of where they came from.
    """

    from tabgym.benchmark.predictions import iter_prediction_rows

    keys = target_keys(examples)
    family = _target_family(target_render, target_episode_manifest_id)
    rows: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for cell, record in _evaluation_candidates(config, training):
        if len(rows) == len(keys):
            break
        recorded = record["config"]
        render = local_path(recorded.get("eval_artifact_dir"))
        predictions = cell / "predictions"
        if (render is None or not (predictions / "manifest.json").is_file()
                or not episode_family(render) & family):
            continue
        wanted = matching_episodes({e: k for e, k in keys.items() if e not in rows}, render)
        if not wanted:
            continue
        taken = 0
        for row in iter_prediction_rows(predictions):
            if row.get("episode_id") in wanted:
                rows[row["episode_id"]] = row
                taken += 1
        sources.append({
            "evaluation_id": record.get("evaluation_id"),
            "eval_manifest_id": recorded.get("eval_manifest_id"),
            "source_episode_manifest_id": _source_episode_manifest_id(render),
            "output_dir": portable_artifact_path(str(cell)),
            "inference_batch_size": recorded.get("inference_batch_size"),
            "engine": recorded.get("engine", "transformers"),
            "reused_episodes": taken,
        })
    if getattr(config, "content_match_sources", ()):
        matched, content_sources = content_matched_rows(config, examples, set(rows))
        rows.update(matched)
        sources.extend(content_sources)
    return rows, {
        "target_episodes": len(examples),
        "reused_episodes": len(rows),
        "scored_episodes": len(examples) - len(rows),
        "sources": sources,
        **_cross_engine_field(sources, config.engine),
    }


def _cross_engine_field(sources: list[dict[str, Any]], engine: str) -> dict[str, bool]:
    """`{"cross_engine": True}` when a source cell used another engine, else `{}`."""

    return {"cross_engine": True} if any(s["engine"] != engine for s in sources) else {}


# ------------------------------------------------------------------ untrained models


def _payload_system_prompt(payload: dict[str, Any]) -> str:
    from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT

    return payload.get("system_prompt", DEFAULT_SYSTEM_PROMPT)


def reusable_episode_records(
    out: Path, *, label: str, model_name: str, revision: str, prompt_format: str,
    system_prompt: str, rendered_manifest_id: str, target_episode_manifest_id: str | None,
    examples: list[Any], scorer: str = "episode_llm", engine: str = "transformers",
    decoding: str = "greedy", target_render: Path | None = None, cross_engine: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Records that finished `episode_llm` files of the same model already hold.

    The candidates are the other files in `out`'s directory with the label in
    their name. A file of a different `scorer`, `engine` or regression
    `decoding` does not match. With `cross_engine`, a file of another engine
    matches. A file with no `scorer` key is a causal
    `episode_llm` file, a file with no `engine` key was scored with
    transformers, and one with no `decoding` key took the greedy string.
    """

    keys = target_keys(examples)
    family = _target_family(target_render, target_episode_manifest_id)
    records: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for path in sorted(out.parent.glob(f"*-{label}*.json")):
        if len(records) == len(keys):
            break
        if path.resolve() == out.resolve():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (payload.get("format_version") != "episode-baselines-v1"
                or payload.get("model") != label
                or payload.get("scorer", "episode_llm") != scorer
                or (not cross_engine and payload.get("engine", "transformers") != engine)
                or payload.get("decoding", "greedy") != decoding
                or payload.get("model_name") != model_name
                or payload.get("model_revision") != revision
                or payload.get("prompt_format") != prompt_format
                or _payload_system_prompt(payload) != system_prompt
                or payload.get("rendered_manifest_id") == rendered_manifest_id):
            continue
        render = local_path(payload.get("episode_dir"))
        if not episode_family(render) & family:
            continue
        wanted = matching_episodes({e: k for e, k in keys.items() if e not in records}, render)
        taken = 0
        for record in payload.get("predictions", ()):
            if record.get("episode_id") in wanted:
                records[record["episode_id"]] = record
                taken += 1
        if taken:
            sources.append({
                "file": portable_artifact_path(str(path)),
                "rendered_manifest_id": payload.get("rendered_manifest_id"),
                "source_episode_manifest_id": _source_episode_manifest_id(render),
                "inference_batch_size": payload.get("inference_batch_size"),
                "engine": payload.get("engine", "transformers"),
                "reused_episodes": taken,
            })
    return records, {
        "target_episodes": len(examples),
        "reused_episodes": len(records),
        "scored_episodes": len(examples) - len(records),
        "sources": sources,
        **_cross_engine_field(sources, engine),
    }


# ------------------------------------------------------------------------ backfill


def budget64k_render(render: Path) -> Path | None:
    """The 64k twin of a 16k render directory, or None when the name has no twin rule.

    `<suite-root>/k<k>[-qwen35-budget]/rendered` pairs with
    `<suite-root>-budget64k/k<k>/rendered`. The five-digit regression render
    `<suite-root>/k<k>-5digit-qwen35/rendered` pairs with
    `<suite-root>-budget64k/k<k>-5digit-qwen35/rendered`.
    """

    if render.name != "rendered":
        return None
    shot = render.parent.name
    if shot.endswith(QWEN35_BUDGET_SUFFIX):
        shot = shot[: -len(QWEN35_BUDGET_SUFFIX)]
    count = shot[: -len(FIVE_DIGIT_SUFFIX)] if shot.endswith(FIVE_DIGIT_SUFFIX) else shot
    if not count.startswith("k") or not count[1:].isdigit():
        return None
    suite_root = render.parent.parent
    if suite_root.name.endswith(BUDGET64K_SUFFIX):
        return None
    return suite_root.parent / f"{suite_root.name}{BUDGET64K_SUFFIX}" / shot / "rendered"


def _refuse_scoring(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("backfill only copies predictions; this cell needs a GPU evaluation")


@cache
def render_pair_match(source: Path, target: Path, task_types: tuple[str, ...]) -> tuple[int, int]:
    """Identical episodes and target episodes of one 16k/64k render pair."""

    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    manifest = load_rendered_manifest(target)
    examples: Iterable[Any] = (
        example for example in iter_rendered_examples(target, manifest)
        if str(getattr(example.source_episode.task_type, "value",
                       example.source_episode.task_type)) in task_types
    )
    # Streamed: a 64k render can be larger than the memory of a CPU job.
    keys = target_keys(examples)
    return len(matching_episodes(keys, source)), len(keys)


def _synced_from_another_host(output_dir: Path) -> bool:
    """True when the results mirror of this checkout already holds the cell.

    Another machine may have scored the 64k cell on a GPU. A backfilled copy
    would be newer and replace it at the next sync.
    """

    from tabgym.core.paths import repo_root

    portable = portable_artifact_path(str(output_dir))
    if not portable or not portable.startswith("${TABGYM_ARTIFACT_ROOT}/"):
        return False
    relative = portable[len("${TABGYM_ARTIFACT_ROOT}/"):]
    return (repo_root() / "results" / "aggregations" / relative / "evaluation.json").exists()


def backfill_evaluation(cell: Path, *, dry_run: bool) -> str:
    """Write the 64k twin of one finished 16k evaluation cell when every episode is identical."""

    from tabgym.core.artifacts import write_json_atomic
    from tabgym.benchmark.aggregate import AggregationJobConfig, run_aggregation_job
    from tabgym.benchmark.job import EvaluationJobConfig, run_evaluation_job
    from tabgym.post_training.materialize import load_rendered_manifest

    if not cell.name.startswith("k") or not cell.name[1:].isdigit():
        return "skip"  # a mid-training checkpoint cell such as k16-step16000
    record = json.loads((cell / "evaluation.json").read_text(encoding="utf-8"))
    recorded = dict(record["config"])
    benchmark = recorded.get("benchmark")
    if record.get("status") != "complete" or not benchmark or BUDGET64K_SUFFIX in benchmark:
        return "skip"
    source_render = local_path(recorded["eval_artifact_dir"])
    target_render = budget64k_render(source_render) if source_render else None
    if target_render is None or not (target_render / "manifest.json").is_file():
        return "no-64k-render"
    target_benchmark = f"{benchmark}{BUDGET64K_SUFFIX}"
    output_dir = cell.parent.parent / target_benchmark / cell.name
    if (output_dir / "evaluation.json").exists() or _synced_from_another_host(output_dir):
        return "exists"
    if not (cell / "predictions" / "manifest.json").is_file():
        return "no-predictions"
    task_types = tuple(recorded.get("task_types") or ("classification", "regression"))
    matched, total = render_pair_match(source_render, target_render, task_types)
    if matched != total:
        return f"partial {matched}/{total}"
    recorded.pop("evaluation_id", None)
    recorded["task_types"] = task_types
    fields = {field.name for field in dataclasses.fields(EvaluationJobConfig)}
    for path_field in EvaluationJobConfig.PATH_FIELDS:
        recorded[path_field] = str(local_path(recorded[path_field]))
    training_config = Path(recorded["training_config_path"])
    if not training_config.exists():
        # A cell scored from a dated snapshot checkout on another machine: the
        # same config file is in this checkout.
        from tabgym.core.paths import repo_root

        recorded["training_config_path"] = str(repo_root() / "configs" / "post_training" / training_config.name)
    config = EvaluationJobConfig(**{
        **{key: value for key, value in recorded.items() if key in fields},
        "eval_artifact_dir": str(target_render),
        "eval_manifest_id": load_rendered_manifest(target_render).manifest_id,
        "output_dir": str(output_dir),
        "benchmark": target_benchmark,
    })
    if dry_run:
        return "would-backfill"
    try:
        result = run_evaluation_job(
            config, model_loader=_refuse_scoring, evaluator=_refuse_scoring,
            tracking_initializer=lambda *_args: None, duplicate_guard=lambda *_args: None,
            reuse_only=True,
        )
    except PartialReuse as partial:
        return f"partial {partial.reused}/{partial.total}"
    write_json_atomic(output_dir / "evaluation-job.json", config.to_dict())
    run_aggregation_job(AggregationJobConfig.from_json(result["aggregation_config"]))
    return "backfilled"


def backfill_episode_file(path: Path, *, dry_run: bool) -> str:
    """Write the 64k twin of one finished `episode_llm` file when every episode is identical."""

    from tabgym.core.artifacts import write_json_atomic
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    payload = json.loads(path.read_text(encoding="utf-8"))
    if (payload.get("format_version") != "episode-baselines-v1"
            or "model_revision" not in payload or "prompt_format" not in payload
            # Only causal `episode_llm` files get a twin. A diffusion cell
            # scores every episode at each budget.
            or payload.get("scorer", "episode_llm") != "episode_llm"):
        return "skip"
    source_render = local_path(payload.get("episode_dir"))
    target_render = budget64k_render(source_render) if source_render else None
    if target_render is None or not (target_render / "manifest.json").is_file():
        return "no-64k-render"
    suite = source_render.parent.parent.name.removesuffix("-core")
    shot = target_render.parent.name
    prefix = f"{suite}-{shot}-"
    if not path.name.startswith(prefix):
        return "skip"
    out = path.with_name(f"{suite}{BUDGET64K_SUFFIX}-{shot}-{path.name[len(prefix):]}")
    if out.exists():
        return "exists"
    manifest = load_rendered_manifest(target_render)
    by_id = {record["episode_id"]: record for record in payload["predictions"]}
    examples = [example for example in iter_rendered_examples(target_render, manifest)
                if example.source_episode.episode_id in by_id]
    if len(examples) != len(by_id):
        return "episode-mismatch"
    matched = matching_episodes(target_keys(examples), source_render)
    if len(matched) != len(examples):
        return f"partial {len(matched)}/{len(examples)}"
    if dry_run:
        return "would-backfill"
    write_json_atomic(out, {
        **payload,
        "episode_dir": str(target_render.resolve()),
        "rendered_manifest_id": manifest.manifest_id,
        "split_manifest_id": manifest.source_episode_manifest_id,
        "predictions": [by_id[example.source_episode.episode_id] for example in examples],
        "budget_reuse": {
            "target_episodes": len(examples), "reused_episodes": len(examples),
            "scored_episodes": 0,
            "sources": [{"file": portable_artifact_path(str(path)),
                         "rendered_manifest_id": payload.get("rendered_manifest_id"),
                         "reused_episodes": len(examples)}],
        },
    })
    return "backfilled"


class PartialReuse(RuntimeError):
    """A reuse-only evaluation found episodes that still need a model."""

    def __init__(self, reused: int, total: int):
        super().__init__(f"{reused} of {total} episodes are reusable")
        self.reused = reused
        self.total = total


#: Depths below the artifact root at which a run directory holds `evaluations/`.
RUN_DEPTHS = range(5)


def evaluation_cells(root: Path) -> list[Path]:
    """Cells `<run>/evaluations/<benchmark>/k<k>` up to `RUN_DEPTHS` below `root`."""

    cells: set[Path] = set()
    for depth in RUN_DEPTHS:
        pattern = "/".join(["*"] * depth + ["evaluations", "*", "k*", "evaluation.json"])
        cells.update(path.parent for path in root.glob(pattern))
    return sorted(cells)


def backfill(root: Path, *, dry_run: bool) -> Iterator[tuple[str, str]]:
    """Backfill every finished 16k cell and `episode_llm` file under `root`."""

    for cell in evaluation_cells(root):
        try:
            yield str(cell), backfill_evaluation(cell, dry_run=dry_run)
        except Exception as error:  # one broken cell must not stop the sweep
            yield str(cell), f"error {type(error).__name__}: {error}"
    for path in sorted((root / "episode-llm").glob("*.json")):
        try:
            yield str(path), backfill_episode_file(path, dry_run=dry_run)
        except Exception as error:
            yield str(path), f"error {type(error).__name__}: {error}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("backfill", help="write the 64k twin of every identical 16k cell")
    run.add_argument("--root", type=Path, default=None, help="artifact root (default: this machine's)")
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = args.root or artifact_root()
    counts: dict[str, int] = {}
    for where, status in backfill(root, dry_run=args.dry_run):
        kind = status.split()[0]
        counts[kind] = counts.get(kind, 0) + 1
        if kind in {"backfilled", "would-backfill", "partial", "episode-mismatch", "error"}:
            print(f"{status:24s} {where}", flush=True)
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
