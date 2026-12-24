#!/usr/bin/env python
"""Build the largest classification-only one-episode-per-table corpus T4 allows.

The 16,000 classification episodes of ``t4-primary-exact-v2/scale-32000`` stay
frozen and come first, so this corpus nests the 16k run. Every other native
classification table in the accepted T4 pool that is neither already rendered
nor in the frozen validation split is rendered once under the same natural-v2
contract, and the two sets are written as one corpus.

  prepare   select the delta tables, write their manifest, split and
            materialization config (then run ``tabgym materialize``)
  compose   append the rendered delta to the frozen classification episodes

Usage:
  python tools/compose_classification_scale_end.py prepare --output DIR
  python tools/compose_classification_scale_end.py compose --output DIR --corpus DIR/corpus
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.ids import stable_id
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)

ROOT = Path.home() / "tabgym-artifacts"
POOL = Path("t4_data/corpus-scale/manifest-final.json")
FROZEN = ROOT / "t4-primary-exact-v2/scale-32000/rendered"
DELTA_103 = ROOT / "t4-primary-exact-v2/reuse-delta-103-v2-manifest.json"
SEED = 20260910


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _original_path(entry: dict) -> str:
    return str(entry.get("original_path") or entry["path"])


def _table_id(entry: dict) -> str:
    return str(entry.get("table_id") or f"t4-{Path(entry['path']).stem}")


def rendered_paths() -> set[str]:
    """Original parquet paths of every table the frozen ladder has rendered or held out."""

    paths: set[str] = set()
    for size in (32000, 2000):
        paths.update(_original_path(e) for e in _load(ROOT / f"t4-scale-{size}/manifest.json")["tables"])
    paths.update(_original_path(e) for e in _load(DELTA_103)["tables"])
    return paths


def prepare(output: Path, exclude: Path | None = None) -> None:
    pool = _load(POOL)
    taken = rendered_paths()
    if exclude is not None:
        # Tables whose target cannot be rendered as a class list (one T4 table
        # carries a binary blob target that str() and astype(str) disagree on).
        taken.update(str(Path(p).resolve()) for p in json.loads(exclude.read_text()))
        taken.update(_original_path({"path": p}) for p in json.loads(exclude.read_text()))
    candidates = [
        e for e in pool["tables"]
        if e["task_type"] == "classification" and e.get("task_origin", "native") == "native"
        and _original_path(e) not in taken and str(Path(e["path"]).resolve()) not in taken
    ]
    candidates.sort(key=lambda e: stable_id("classification-scale-end-rank", {"seed": SEED, "path": _original_path(e)}))
    print(f"pool classification {sum(e['task_type'] == 'classification' for e in pool['tables'])}, "
          f"already rendered or held out {len(taken)}, delta {len(candidates)}")
    output.mkdir(parents=True, exist_ok=True)
    # The loader resolves ``path`` against the manifest's directory; the pool's
    # paths are relative to the checkout, so pin them to the parquet tree here.
    candidates = [dict(e, path=str(Path(e["path"]).resolve()), original_path=_original_path(e)) for e in candidates]
    manifest = dict(pool)
    manifest.update({
        "format_version": "t4-classification-delta-v1", "parent_manifest": str(POOL.resolve()),
        "tables": candidates, "packaged_count": len(candidates),
        "task_mix": {"classification": len(candidates), "regression": 0},
    })
    write_json_atomic(output / "manifest.json", manifest)
    records = [TableRecord(
        table_id=_table_id(e), source_family_id=_table_id(e), task_type=TaskType.CLASSIFICATION, split="train",
        row_count=int(e.get("row_count") or 1), feature_count=int(e.get("feature_count") or 1),
        class_count=int(e["n_classes"]),
    ) for e in candidates]
    split = TableSplitManifest.build(records, seed=SEED, generation_version="t4-classification-delta-v1")
    write_json_atomic(output / "split.json", split.to_dict())
    config = {
        "split_manifest_path": str(output / "split.json"), "split": "train",
        "source_output_dir": str(output / "source"), "rendered_output_dir": str(output / "rendered"),
        "t4_corpus_manifest": str(output / "manifest.json"), "shard_size": 10000,
        "sampling": {"balance_classification_support": True, "global_seed": 20260818, "permute_class_symbols": True,
                     "permute_features": True, "sample_tables_without_replacement": True,
                     "support_sizes": [4, 8, 16, 32], "total_episodes": len(candidates)},
        # Budget with the training tokenizer; see compose_classification_scale_ladder.RENDERING.
        "rendering": {"budget_tokenizer_name": "Qwen/Qwen3.5-9B",
                      "budget_tokenizer_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                      "max_chars_per_cell": 400, "max_prompt_tokens": 16384, "missing_token": "<MISSING>",
                      "numeric_significant_digits": 10, "template_version": "tabgym-natural-v2"},
    }
    write_json_atomic(output / "materialize.json", config)
    print(f"prepared {output}: {len(candidates)} classification tables; now run "
          f"tabgym materialize --config {output / 'materialize.json'}")


def compose(output: Path, corpus: Path) -> None:
    frozen = load_rendered_manifest(FROZEN)
    unique: dict[str, object] = {}
    for e in sorted(iter_rendered_examples(FROZEN, frozen), key=lambda x: x.source_episode.episode_id):
        if e.source_episode.task_type.value == "classification":
            unique.setdefault(e.source_episode.table_id, e)
    delta_dir = output / "rendered"
    delta = load_rendered_manifest(delta_dir)
    if delta.rendering_contract_id != frozen.rendering_contract_id:
        raise ValueError("delta rendered under a different contract than the frozen ladder")
    extra = list(iter_rendered_examples(delta_dir, delta))
    examples = list(unique.values()) + extra
    ids = [e.source_episode.table_id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("a table appears twice")
    written = materialize_rendered_examples(
        examples, corpus,
        source_episode_manifest_id=stable_id("classification-scale-end-source", {
            "frozen": frozen.source_episode_manifest_id, "delta": delta.source_episode_manifest_id,
            "episodes": [e.source_episode.episode_id for e in examples]}),
        rendering_contract_id=frozen.rendering_contract_id,
    )
    audit = {"frozen_manifest_id": frozen.manifest_id, "frozen_classification_tables": len(unique),
             "delta_manifest_id": delta.manifest_id, "delta_tables": len(extra), "tables": len(examples),
             "manifest_id": written.manifest_id,
             "support_histogram": dict(Counter(e.realized_support_count for e in examples))}
    write_json_atomic(corpus / "audit.json", audit)
    print(json.dumps(audit, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude", type=Path, default=None, help="JSON list of parquet paths to leave out")
    c = sub.add_parser("compose"); c.add_argument("--output", type=Path, required=True); c.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.exclude)
    else:
        compose(args.output, args.corpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
