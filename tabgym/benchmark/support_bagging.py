"""Support-subset bagging: score a long-support episode as several short prompts.

A k=128 episode is split into disjoint chunks of ``chunk`` support rows, each
chunk is rendered as its own prompt for the same query under the parent
corpus's rendering contract, every chunk prompt is scored by the trained
model, and the class probabilities are averaged per parent episode. The
averaged rows are aggregated under ``<label>-bag<chunk>`` on the parent
benchmark at the parent support size, so the bag sits beside the single-prompt
cell on the leaderboard.

Only the rows the parent prompt kept (``realized_support_count``) are chunked,
so the bag never sees a support row the single prompt did not. ``--all-support``
chunks every support row of the parent episode instead: the bag then holds the
rows that a single prompt drops at the budget, which is the window comparison
at support sizes past the budget. Chunks keep the
parent's symbols, feature order and query block; the support order is the
parent's, which the sampler already shuffled. Stratified chunks (the build
default) give each chunk about the class proportions of the parent's rows.

Three stages, each a subcommand:

  python -m tabgym.benchmark.support_bagging build \\
      --render-config configs/benchmark/beyondarena_budget64k_k128.json \\
      --output ${TABGYM_ARTIFACT_ROOT}/support-bagging/beyondarena-budget64k-k128-chunk32 \\
      [--chunk 32] [--every 4] [--partition stratified|sequential]
  python -m tabgym.benchmark.support_bagging score \\
      --training-config configs/benchmark/qwen35_scale_end_32k.json --bag-dir <output> [--batch-size 2] \\
      [--shard I --shards N] [--min-chunks 2]
  python -m tabgym.benchmark.support_bagging aggregate \\
      --bag-dir <output> --model-label <label> --benchmark beyondarena-budget64k --support-size 128 \\
      [--bag-size B] [--combine mean|geometric]

``--every N`` keeps every N-th table in sorted table-id order, for a cheaper
pass; the aggregation records which tables were scored so the single-prompt
cell is compared on the same tables.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from tabgym.core.artifacts import write_json_atomic
from tabgym.data.pipeline import MaterializationJobConfig, build_token_counter
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.aggregate import AggregationJobConfig, run_aggregation_job
from tabgym.benchmark.episode_tracking import EpisodeTracker, add_tracking_arguments
from tabgym.benchmark.predictions import load_prediction_manifest, materialize_prediction_rows
from tabgym.core.ids import stable_id
from tabgym.core.paths import resolve_artifact_path
from tabgym.data.materialize import iter_source_episodes, load_episode_manifest
from tabgym.post_training.materialize import (
    iter_rendered_examples,
    load_rendered_manifest,
    materialize_rendered_examples,
)
from tabgym.post_training.records import RenderedTrainingExample

BAG_MAP = "bag-map.json"


def chunk_episode(episode: SourceEpisode, realized: int, chunk: int, *,
                  stratified: bool = False) -> list[SourceEpisode]:
    """The parent's first ``realized`` support rows as disjoint chunks of ``chunk`` rows.

    A remainder shorter than ``chunk`` is dropped, so every chunk prompt has the
    same support size; a parent with fewer than ``chunk`` rows gives one chunk
    of all of them. Sequential chunks are consecutive slices of the parent's
    support order. Stratified chunks each get about the class proportions of
    the realized rows; the rows of a chunk keep their parent order, and the
    dropped remainder is spread over the classes (``stratified_order``)."""

    ids = list(episode.support_row_ids[:realized])
    targets = list(episode.support_targets[:realized]) if episode.support_targets else None
    if len(ids) <= chunk:
        return [episode if len(ids) == len(episode.support_row_ids) else _slice(episode, ids, targets, 0, len(ids))]
    count = len(ids) // chunk
    if not stratified:
        return [_slice(episode, ids, targets, i * chunk, (i + 1) * chunk) for i in range(count)]
    if targets is None:
        raise ValueError(f"stratified chunks need support targets: {episode.episode_id}")
    kept = stratified_order(targets)[:count * chunk]
    # Deal the kept rows class by class with one running counter, so each chunk
    # gets exactly ``chunk`` rows and every class within one row of its share.
    dealt = sorted(kept, key=lambda j: (targets[j], j))
    chunks = []
    for i in range(count):
        positions = sorted(dealt[i::count])
        chunks.append(replace(episode, support_row_ids=tuple(ids[j] for j in positions),
                              support_targets=tuple(targets[j] for j in positions)))
    return chunks


def stratified_order(targets: list[str]) -> list[int]:
    """Row positions interleaved so that every prefix holds about the class proportions.

    The j-th of a class's n rows (in parent order) sorts at (j + 0.5) / n, so a
    dropped tail of this order takes rows from every class in proportion."""

    by_class: dict[str, list[int]] = defaultdict(list)
    for position, target in enumerate(targets):
        by_class[target].append(position)
    keyed = [((j + 0.5) / len(rows), position) for rows in by_class.values() for j, position in enumerate(rows)]
    return [position for _, position in sorted(keyed)]


def _slice(episode: SourceEpisode, ids, targets, start: int, stop: int) -> SourceEpisode:
    fields = {"support_row_ids": tuple(ids[start:stop])}
    if targets is not None:
        fields["support_targets"] = tuple(targets[start:stop])
    return replace(episode, **fields)


def average_rows(parent_id: str, rows: list[dict[str, Any]], *, combine: str = "mean") -> dict[str, Any]:
    """One prediction row for the parent episode from its chunk rows.

    ``mean`` takes the arithmetic mean of the class probabilities over chunks;
    ``geometric`` takes the mean of their logarithms and normalizes. The
    predicted label is the argmax of the result. Identity fields come from the
    first chunk, the support fields describe the union of the chunks."""

    if not rows:
        raise ValueError("a bag needs at least one chunk row")
    labels = list(rows[0]["probabilities_by_label"])
    if combine == "mean":
        by_label = {label: sum(float(r["probabilities_by_label"][label]) for r in rows) / len(rows)
                    for label in labels}
    elif combine == "geometric":
        logs = {label: sum(math.log(max(float(r["probabilities_by_label"][label]), 1e-12)) for r in rows) / len(rows)
                for label in labels}
        top = max(logs.values())
        weights = {label: math.exp(value - top) for label, value in logs.items()}
        total = sum(weights.values())
        by_label = {label: weight / total for label, weight in weights.items()}
    else:
        raise ValueError(f"unknown combine rule: {combine}")
    symbol_of = rows[0].get("label_to_answer") or rows[0]["label_to_symbol"]
    predicted = max(by_label, key=by_label.get)
    support_ids = [rid for r in rows for rid in r["support_row_ids"]]
    merged = {**rows[0]}
    merged.update({
        "episode_id": parent_id,
        "support_row_ids": support_ids,
        "support_size": len(support_ids),
        "bag_size": len(rows),
        "chunk_episode_ids": [r["episode_id"] for r in rows],
        "probabilities_by_label": by_label,
        "probabilities": {symbol_of[label]: p for label, p in by_label.items()},
        "predicted_label": predicted,
        "prediction": symbol_of[predicted],
        "option_mass": sum(float(r.get("option_mass", 1.0)) for r in rows) / len(rows),
        "inference_forward_passes": sum(int(r.get("inference_forward_passes", 0)) for r in rows),
        "inference_seconds": sum(float(r.get("inference_seconds", 0.0)) for r in rows),
        "prompt_token_count": sum(int(r.get("prompt_token_count", 0)) for r in rows),
    })
    for key in ("support_class_counts", "represented_class_count", "missing_classes"):
        merged.pop(key, None)
    return merged


def table_matching_episodes(table, episodes: list[SourceEpisode]):
    """The table with the class names that the parent episodes use.

    A label-corrected parent render renames classes inside the episodes, and
    the packaged table can still carry the old names. A chunk takes its row
    labels from the table, so the two must agree before rendering."""

    from tabgym.data.label_corrections import correct_series, is_corrected_family

    if not is_corrected_family(table.source_family_id):
        return table
    pairs = [(row, label) for e in episodes
             for row, label in [(e.query_row_id, e.query_target), *zip(e.support_row_ids, e.support_targets)]]
    labels = dict(table.target.items())
    if all(str(labels[row]) == label for row, label in pairs):
        return table
    fixed = replace(table, target=correct_series(table.source_family_id, table.target))
    fixed_labels = dict(fixed.target.items())
    if all(str(fixed_labels[row]) == label for row, label in pairs):
        return fixed
    raise ValueError(f"{table.table_id}: the table labels match neither the episodes nor their correction")


def build(render_config: str, output: Path, *, chunk: int, every: int, partition: str = "sequential",
          parent_dir: str | None = None, union: int | None = None, all_support: bool = False) -> None:
    """Chunk the classification parents of a render into a bag corpus.

    ``parent_dir`` reads the parents from another render of the same
    episodes under the config's rendering contract, such as the
    label-corrected ``k<k>-corrected`` MulTaBench render.

    ``union`` N writes one prompt per parent instead: the rows of its first N
    chunks together, in parent order. It is the single-prompt control of the
    N-chunk bag (the same rows and query in one prompt); a parent with fewer
    than N chunks is left out.

    ``all_support`` chunks all support rows of each parent episode, not only
    the rows that its prompt kept under the budget. It reads the parents from
    the config's source episodes, so the parents need no render. A table whose
    first chunk does not fit the budget is left out (``wide_tables`` in the bag
    map), in the bag and in its union controls alike: there a chunk cannot hold
    all its rows either."""

    from tabgym.core.artifacts import load_typed_json
    from tabgym.data.t4.tables import t4_table_loader
    from tabgym.core.manifests import TableSplitManifest
    from tabgym.prompting.render import render_training_example

    cfg = MaterializationJobConfig.from_json(render_config)
    if all_support:
        parent_dir = Path(resolve_artifact_path(parent_dir or cfg.source_output_dir))
        source = load_episode_manifest(parent_dir)
        parent_manifest_id = parent_source_id = source.manifest_id
        parents = [(e, len(e.support_row_ids)) for e in iter_source_episodes(parent_dir, source)
                   if e.task_type.value == "classification"]
    else:
        parent_dir = Path(resolve_artifact_path(parent_dir or cfg.rendered_output_dir))
        parent = load_rendered_manifest(parent_dir)
        parent_manifest_id, parent_source_id = parent.manifest_id, parent.source_episode_manifest_id
        parents = [(e.source_episode, e.realized_support_count) for e in iter_rendered_examples(parent_dir, parent)
                   if e.source_episode.task_type.value == "classification"]
    table_ids = sorted({e.table_id for e, _ in parents})
    kept_tables = set(table_ids[::every])
    parents = [(e, realized) for e, realized in parents if e.table_id in kept_tables]
    split_manifest = load_typed_json(cfg.split_manifest_path, TableSplitManifest.from_dict)
    loader = t4_table_loader(cfg.t4_corpus_manifest)
    tables = {t.table_id: t for t in loader(split_manifest, split=cfg.split) if t.table_id in kept_tables}
    for table_id, table in tables.items():
        tables[table_id] = table_matching_episodes(
            table, [e for e, _ in parents if e.table_id == table_id])
    counter = build_token_counter(cfg.rendering)
    rendered: list[RenderedTrainingExample] = []
    bag_map: dict[str, str] = {}
    chunk_index: dict[str, int] = {}
    truncated = 0
    wide: set[str] = set()
    tested: set[str] = set()
    for episode, realized in parents:
        if episode.table_id in wide:
            continue
        pieces = chunk_episode(episode, realized, chunk,
                               stratified=partition == "stratified")
        if all_support and episode.table_id not in tested:
            tested.add(episode.table_id)
            first = render_training_example(tables[episode.table_id], pieces[0], cfg.rendering,
                                            token_counter=counter)
            if first.realized_support_count != len(pieces[0].support_row_ids):
                wide.add(episode.table_id)
                continue
        if union is not None:
            if len(pieces) < union:
                continue
            pieces = [union_episode(episode, pieces[:union])]
        for index, piece in enumerate(pieces):
            child = render_training_example(tables[piece.table_id], piece, cfg.rendering, token_counter=counter)
            if child.realized_support_count != len(piece.support_row_ids):
                truncated += 1
            rendered.append(child)
            bag_map[child.source_episode.episode_id] = episode.episode_id
            chunk_index[child.source_episode.episode_id] = index
    output.mkdir(parents=True, exist_ok=True)
    source_identity = {"parent": parent_source_id, "chunk": chunk, "every": every,
                       "episodes": sorted(bag_map)}
    if partition != "sequential":
        source_identity["partition"] = partition
    if union is not None:
        source_identity["union"] = union
    if all_support:
        source_identity["all_support"] = True
    manifest = materialize_rendered_examples(
        rendered, output / "corpus",
        source_episode_manifest_id=stable_id("support-bag-source", source_identity),
        rendering_contract_id=cfg.rendering.contract_id,
        parent_source_episode_manifest_id=parent_source_id)
    write_json_atomic(output / BAG_MAP, {
        "parent_rendered_manifest_id": parent_manifest_id, "parent_render_config": render_config,
        "parent_dir": str(parent_dir),
        "chunk": chunk, "every": every, "partition": partition, "union": union, "all_support": all_support,
        "tables": sorted(kept_tables - wide), "wide_tables": sorted(wide),
        "parent_episodes": sum(e.table_id not in wide for e, _ in parents), "chunk_episodes": len(rendered), "chunks_truncated_by_budget": truncated,
        "corpus_manifest_id": manifest.manifest_id, "chunk_to_parent": bag_map, "chunk_index": chunk_index})
    print(f"{len(parents)} parent episodes over {len(kept_tables)} tables ({len(wide)} too wide) "
          f"-> {len(rendered)} chunk prompts "
          f"({truncated} truncated by the budget); corpus {manifest.manifest_id}")


def shard_tables(examples: list[RenderedTrainingExample], shards: int) -> list[set[str]]:
    """Tables split into ``shards`` sets of about equal prompt tokens.

    The scoring time grows with the prompt length, so the tokens are the
    weight. The heaviest table goes first to the lightest shard (ties to the
    lower index), so the split depends only on the corpus and ``shards``."""

    counts: dict[str, int] = defaultdict(int)
    for example in examples:
        counts[example.source_episode.table_id] += max(1, int(getattr(example, "prompt_token_count", 0) or 0))
    loads = [0] * shards
    tables: list[set[str]] = [set() for _ in range(shards)]
    for table, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        lightest = min(range(shards), key=lambda i: (loads[i], i))
        loads[lightest] += count
        tables[lightest].add(table)
    return tables


def shard_dirs(bag_dir: Path) -> list[Path]:
    return sorted((bag_dir / "shards").glob("*-of-*")) if (bag_dir / "shards").is_dir() else []


def union_episode(parent: SourceEpisode, pieces: list[SourceEpisode]) -> SourceEpisode:
    """One episode holding the rows of ``pieces``, in the parent's support order."""

    keep = {row for piece in pieces for row in piece.support_row_ids}
    pairs = [(row, target) for row, target in zip(parent.support_row_ids, parent.support_targets) if row in keep]
    return replace(parent, support_row_ids=tuple(r for r, _ in pairs), support_targets=tuple(t for _, t in pairs))


def chunks_to_score(bag: dict[str, Any], min_chunks: int) -> set[str]:
    """Chunk ids whose parent has at least ``min_chunks`` chunks.

    A union corpus has one prompt per parent and already holds only the
    parents with enough chunks, so every prompt is scored."""

    if bag.get("union"):
        return set(bag["chunk_to_parent"])

    per_parent: dict[str, int] = defaultdict(int)
    for parent in bag["chunk_to_parent"].values():
        per_parent[parent] += 1
    return {child for child, parent in bag["chunk_to_parent"].items() if per_parent[parent] >= min_chunks}


def score(training_config: str, bag_dir: Path, *, batch_size: int, shard: int | None = None,
          shards: int | None = None, min_chunks: int = 1, tracking: argparse.Namespace | None = None) -> None:
    """Score the chunk prompts of a bag dir, or one table shard of them.

    A shard writes into ``shards/<shard>-of-<shards>`` under the bag dir with
    its own evaluation id; ``aggregate`` reads all shards of one split.
    ``min_chunks`` 2 skips the parents that kept too few rows for a second
    chunk: their one chunk holds at most the rows of the single prompt.
    ``tracking`` holds the W&B options of the CLI; the run opens when the
    scoring starts and gets the row count when it ends."""

    from tabgym.post_training.job import TrainingJobConfig
    from tabgym.benchmark.job import _evaluate_resumably, load_exported_adapter
    from tabgym.benchmark.task_metrics import evaluate_rendered_examples
    from tabgym.prompting.prompt_format import build_prompt_formatter

    training = TrainingJobConfig.from_json(training_config)
    run_dir = Path(resolve_artifact_path(training.output_dir))
    meta = json.loads((run_dir / "stage_meta.json").read_text())
    if meta.get("status") != "complete":
        raise RuntimeError("cannot score with an incomplete training stage")
    corpus = bag_dir / "corpus"
    manifest = load_rendered_manifest(corpus)
    examples = list(iter_rendered_examples(corpus, manifest))
    identity = {"training_job_id": meta["job_id"], "manifest": manifest.manifest_id, "version": 1}
    if min_chunks > 1:
        keep_chunks = chunks_to_score(json.loads((bag_dir / BAG_MAP).read_text()), min_chunks)
        examples = [e for e in examples if e.source_episode.episode_id in keep_chunks]
        identity["min_chunks"] = min_chunks
    out_dir = bag_dir
    if shards is not None:
        if shard is None or not 0 <= shard < shards:
            raise ValueError("--shard must be in [0, --shards)")
        keep = shard_tables(examples, shards)[shard]
        examples = [e for e in examples if e.source_episode.table_id in keep]
        identity.update({"shard": shard, "shards": shards})
        out_dir = bag_dir / "shards" / f"{shard}-of-{shards}"
        out_dir.mkdir(parents=True, exist_ok=True)
    evaluation_id = stable_id("support-bag", identity)
    predictions = out_dir / "predictions"
    if (predictions / "manifest.json").exists():
        if load_prediction_manifest(predictions).evaluation_id == evaluation_id:
            print(f"already scored: {evaluation_id}")
            return
        raise ValueError("bag predictions belong to another evaluation")
    tracker = EpisodeTracker()
    if tracking is not None:
        tracker = EpisodeTracker.start(
            tracking, label=f"bag-{bag_dir.name}", episode_dir=bag_dir, out=out_dir,
            total=len(examples), identity={"evaluation_id": evaluation_id},
            name_suffix=None if shards is None else f"shard{shard}of{shards}",
            config={"bag_dir": str(bag_dir), "evaluation_id": evaluation_id, "batch_size": batch_size,
                    "min_chunks": min_chunks, "training_job_id": meta["job_id"]})
    model, tokenizer = load_exported_adapter(training, run_dir / "final")
    formatter = build_prompt_formatter(training.prompt_format, tokenizer, training.system_prompt)
    _, rows = _evaluate_resumably(
        model=model, tokenizer=tokenizer, examples=examples,
        evaluator=partial(evaluate_rendered_examples, formatter=formatter),
        output_dir=out_dir, evaluation_id=evaluation_id,
        max_regression_new_tokens=16, inference_batch_size=batch_size)
    materialize_prediction_rows(rows, predictions, evaluation_id=evaluation_id,
                                training_job_id=meta["job_id"], eval_manifest_id=manifest.manifest_id)
    write_json_atomic(out_dir / "scoring.json", {
        "evaluation_id": evaluation_id, "training_job_id": meta["job_id"],
        "training_config": training_config, "adapter_path": str(run_dir / "final"),
        "prompt_format": training.prompt_format, "inference_batch_size": batch_size,
        "shard": shard, "shards": shards, "min_chunks": min_chunks, "chunk_rows": len(rows)})
    tracker.progress(len(rows))
    tracker.summary({"chunk_rows": len(rows), "status": "complete"})
    tracker.finish()
    print(f"scored {len(rows)} chunk prompts: {evaluation_id}")


def aggregate(bag_dir: Path, *, model_label: str, benchmark: str, support_size: int,
              bootstrap_replicates: int, bag_size: int | None = None, combine: str = "mean") -> None:
    """Average each parent's chunk rows and aggregate them as ``<label>-bag<chunk>``.

    ``bag_size`` keeps only the first B chunks of every parent (label suffix
    ``x<B>``), which gives the 1x and 2x controls from the same scored chunks;
    ``combine`` ``geometric`` adds the suffix ``-geo``."""

    bag = json.loads((bag_dir / BAG_MAP).read_text())
    chunk_to_parent = bag["chunk_to_parent"]
    sources = shard_dirs(bag_dir) or [bag_dir]
    scorings = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        scoring = json.loads((source / "scoring.json").read_text())
        prediction_manifest = load_prediction_manifest(source / "predictions")
        if prediction_manifest.evaluation_id != scoring["evaluation_id"]:
            raise ValueError(f"bag predictions do not match scoring.json in {source}")
        scorings.append(scoring)
        with (source / "predictions" / prediction_manifest.relative_path).open() as handle:
            for line in handle:
                row = json.loads(line)
                groups[chunk_to_parent[row["episode_id"]]].append(row)
    if len({(s["training_job_id"], s.get("shards"), s.get("min_chunks", 1)) for s in scorings}) != 1:
        raise ValueError("bag shards come from different models, splits or chunk filters")
    if scorings[0].get("shards") is not None and len(scorings) != scorings[0]["shards"]:
        raise ValueError(f"{len(scorings)} of {scorings[0]['shards']} shards are scored")
    expected = len(chunks_to_score(bag, scorings[0].get("min_chunks", 1)))
    scored = sum(len(chunks) for chunks in groups.values())
    if scored != expected:
        raise ValueError(f"{scored} of {expected} chunk prompts are scored")
    scoring = scorings[0] if len(scorings) == 1 else {
        "training_job_id": scorings[0]["training_job_id"],
        "evaluation_id": stable_id("support-bag-shards", sorted(s["evaluation_id"] for s in scorings))}
    suffix = ""
    if bag_size is not None:
        if "chunk_index" not in bag:
            raise ValueError("this bag map has no chunk_index; rebuild it to take the first B chunks")
        index = bag["chunk_index"]
        groups = {parent: sorted(chunks, key=lambda r: index[r["episode_id"]])[:bag_size]
                  for parent, chunks in groups.items()}
        suffix += f"x{bag_size}"
    if combine != "mean":
        suffix += f"-{'geo' if combine == 'geometric' else combine}"
    rows = [average_rows(parent, chunks, combine=combine) for parent, chunks in groups.items()]
    identity = {"chunk_evaluation_id": scoring["evaluation_id"], "chunk": bag["chunk"], "version": 1}
    if suffix:
        identity.update({"bag_size": bag_size, "combine": combine})
    evaluation_id = stable_id("support-bag-average", identity)
    out = bag_dir / f"bagged{suffix}"
    predictions = materialize_prediction_rows(rows, out / "predictions", evaluation_id=evaluation_id,
                                              training_job_id=scoring["training_job_id"],
                                              eval_manifest_id=bag["parent_rendered_manifest_id"])
    label = (f"{model_label}-cat{bag['union']}x{bag['chunk']}{suffix}" if bag.get("union")
             else f"{model_label}-bag{bag['chunk']}{suffix}")
    result = run_aggregation_job(AggregationJobConfig(
        prediction_artifact_dir=str(out / "predictions"), prediction_manifest_id=predictions.manifest_id,
        output_dir=str(out / "aggregation"), benchmark=benchmark, model_label=label,
        support_size=support_size, bootstrap_replicates=bootstrap_replicates))
    write_json_atomic(out / "bag-summary.json", {
        "model_label": label, "benchmark": benchmark, "support_size": support_size,
        "eval_manifest_id": bag["parent_rendered_manifest_id"],
        "parent_episodes": len(rows), "tables": bag["tables"], "every": bag["every"],
        "partition": bag.get("partition", "sequential"), "combine": combine,
        "mean_bag_size": sum(r["bag_size"] for r in rows) / len(rows),
        "mean_inference_seconds": sum(r["inference_seconds"] for r in rows) / len(rows),
        "mean_prompt_tokens": sum(r["prompt_token_count"] for r in rows) / len(rows)})
    print(f"aggregated {len(rows)} bagged episodes as {label}: {getattr(result, 'aggregation_id', result)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--render-config", required=True)
    b.add_argument("--output", required=True)
    b.add_argument("--chunk", type=int, default=32)
    b.add_argument("--every", type=int, default=1)
    b.add_argument("--partition", choices=["sequential", "stratified"], default="stratified")
    b.add_argument("--parent-dir", default=None)
    b.add_argument("--union", type=int, default=None)
    b.add_argument("--all-support", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--training-config", required=True)
    s.add_argument("--bag-dir", required=True)
    s.add_argument("--batch-size", type=int, default=2)
    s.add_argument("--shard", type=int, default=None)
    s.add_argument("--shards", type=int, default=None)
    s.add_argument("--min-chunks", type=int, default=1)
    add_tracking_arguments(s)
    a = sub.add_parser("aggregate")
    a.add_argument("--bag-dir", required=True)
    a.add_argument("--model-label", required=True)
    a.add_argument("--benchmark", required=True)
    a.add_argument("--support-size", type=int, required=True)
    a.add_argument("--bootstrap-replicates", type=int, default=1000)
    a.add_argument("--bag-size", type=int, default=None)
    a.add_argument("--combine", choices=["mean", "geometric"], default="mean")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.render_config, Path(resolve_artifact_path(args.output)), chunk=args.chunk, every=args.every,
              partition=args.partition, parent_dir=args.parent_dir, union=args.union,
              all_support=args.all_support)
    elif args.command == "score":
        score(args.training_config, Path(resolve_artifact_path(args.bag_dir)), batch_size=args.batch_size,
              shard=args.shard, shards=args.shards, min_chunks=args.min_chunks, tracking=args)
    else:
        aggregate(Path(resolve_artifact_path(args.bag_dir)), model_label=args.model_label,
                  benchmark=args.benchmark, support_size=args.support_size,
                  bootstrap_replicates=args.bootstrap_replicates, bag_size=args.bag_size, combine=args.combine)


if __name__ == "__main__":
    main()
