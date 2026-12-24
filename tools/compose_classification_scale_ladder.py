#!/usr/bin/env python
"""Extend the classification-only schedule-end ladder above 25k tables.

``classification-25k`` (24,923 tables: the frozen 16k render plus every other
native classification table of the first T4 scan) is the prefix of the 32k and
64k rungs; ``classification-64k`` (63,995 tables) is the prefix of the 128k
rung. The 256k rung extends ``classification-128k`` (127,998 tables), removing
any benchmark matches identified by ``--exclude-base``. New tables come from later scans (``t4_data/corpus-scale-2``
onwards), deduplicated by content fingerprint against the first pool, the
rendered deltas and each other, never from the frozen validation split, and
ranked once by a seeded hash of their path, so each requested size is a prefix
of the next. The same
validation corpus (``validation-kmix-4-32``) serves every rung.

  prepare   select and rank the new tables for the largest size, write their
            manifest, split and materialization config
  compose   append the rendered new tables to the 25k corpus, one corpus per size

Usage:
  python tools/compose_classification_scale_ladder.py prepare --output DIR --sizes 32000,64000 [--dry-run]
  python tools/compose_classification_scale_ladder.py compose --output DIR --sizes 32000,64000
  python tools/compose_classification_scale_ladder.py prepare --output DIR --sizes 128000 \
      --base classification-64k --budget ladder
  python tools/compose_classification_scale_ladder.py compose --output DIR --sizes 128000 --base classification-64k
  python tools/compose_classification_scale_ladder.py prepare --output DIR --sizes 256000 \
      --base classification-128k --budget ladder
  python tools/compose_classification_scale_ladder.py compose --output DIR --sizes 256000 --base classification-128k

``prepare --row-copy-cap 2`` keeps at most two tables per row-copy group, each
with its own target name (``tabgym/data/t4/row_dedup.py``). The frozen rungs up
to 512k did not use it; about 6% of their tables are row copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tabgym.core.artifacts import write_json_atomic
from tabgym.data.t4 import content_overlap as overlap_constants
from tabgym.core.ids import stable_id
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType
from tabgym.data.t4.select_corpus import build_overlap_index
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)
from tools.compose_classification_scale_end import rendered_paths, _original_path, _table_id

ROOT = Path.home() / "tabgym-artifacts"
CORPORA = ROOT / "scale-end-v1/corpora"
BASE = CORPORA / "classification-25k"
BASE_DELTA = ROOT / "scale-end-v1/delta-classification"
#: Deltas already rendered onto the ladder; their tables are spoken for.
RENDERED_DELTAS = [ROOT / "scale-end-v1/delta-classification-64k",
                   ROOT / "scale-end-v1/delta-classification-128k",
                   ROOT / "scale-end-v1/delta-classification-256k",
                   ROOT / "scale-end-v1/delta-classification-256k-replacements"]
POOLS = [Path("t4_data/corpus-scale/manifest-final.json"), Path("t4_data/corpus-scale-2/manifest.json"),
         Path("t4_data/corpus-scale-3/manifest.json"), Path("t4_data/corpus-scale-4/manifest.json"),
         Path("t4_data/corpus-scale-5/manifest.json"),
         Path("t4_data/corpus-scale-6/manifest.json")]
#: The whole-T4 scans with target fallbacks, used from the 512k rung on: scan 7
#: (regression only, numeric fallback) and scan 8 (classification, class fallback).
FALLBACK_POOLS = [Path("t4_data/corpus-scale-7-regression/manifest.json"),
                  Path("t4_data/corpus-scale-8-classification/manifest.json")]
#: Rank tiers of a candidate by how it got its classification target: scorer-first
#: class labels, then scorer-first numeric targets binned into quartiles, then
#: class labels from a fallback column, then binned fallback numeric columns.
ORIGIN_TIERS = {"native": 0, "binned_regression": 1, "fallback_class_target": 2,
                "binned_fallback_numeric_target": 3}
EVAL_FINGERPRINTS = tuple(Path(f"results/corpora/{suite}-fingerprints.json")
                          for suite in ("beyondarena", "strable", "multabench", "multabench-image"))
CANDIDATE_REJECTIONS = Path("t4_data/corpus-scale-6/materialization-rejections.json")
SEED = 20260911
#: The prompt budget is counted with the tokenizer the model trains with, so a
#: prompt under budget is under the training max_length by construction. The
#: frozen ladder (25k, 32k, 64k, 128k) was budgeted with the Qwen2.5-1.5B tokenizer
#: (contract rendering-171c1e04); a rung composed onto it must be rendered under
#: that same budget (``--budget ladder``), and the few prompts the training
#: tokenizer then cannot fit are dropped at compose time. A corpus rendered under
#: the training budget has a different contract and cannot join that prefix.
TRAIN_TOKENIZER = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
LADDER_TOKENIZER = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
TRAIN_MAX_LENGTH = 16896
BUDGET_TOKENIZERS = {"train": TRAIN_TOKENIZER, "ladder": LADDER_TOKENIZER}


def rendering(budget: str) -> dict:
    name, revision = BUDGET_TOKENIZERS[budget]
    return {"budget_tokenizer_name": name, "budget_tokenizer_revision": revision,
            "max_chars_per_cell": 400, "max_prompt_tokens": 16384, "missing_token": "<MISSING>",
            "numeric_significant_digits": 10, "template_version": "tabgym-natural-v2"}


def over_max_length(examples, max_length: int = TRAIN_MAX_LENGTH) -> dict[str, int]:
    """Table id -> token count for every example the trainer would refuse.

    Rendering budgets the prompt; training tokenizes prompt, completion and EOS
    under max_length and refuses an example whose answer spans are truncated or
    cannot be isolated to whole tokens. Both happen here first, with the same
    tokenizer and the same ``SFTRecord.tokenized`` call the trainer makes, under
    the plain and the chat prompt format, so neither failure reaches a GPU job.
    The chat template wraps the prompt in a system and a user turn, so an
    example that fits as plain text can still be truncated in a chat run; and
    offset mapping over some scripts (Arabic text with right-to-left marks broke
    the regression 256k rung) does not align with the answer characters, which
    depends on the tokenizers build, so run this in the training environment.
    An example the tokenizer refuses is reported with a token count of -1.
    """

    from transformers import AutoTokenizer
    from tabgym.prompting.prompt_format import build_prompt_formatter
    tokenizer = AutoTokenizer.from_pretrained(TRAIN_TOKENIZER[0], revision=TRAIN_TOKENIZER[1])
    formatters = [build_prompt_formatter("plain", tokenizer), build_prompt_formatter("chat", tokenizer)]
    over = {}
    for example in examples:
        record = example.to_sft("direct")
        table_id = example.source_episode.table_id
        length = 0
        for formatter in formatters:
            text = formatter.wrap(record.prompt) + formatter.continuation(record.completion)
            if not text.endswith(tokenizer.eos_token):
                text += tokenizer.eos_token
            encoded = tokenizer(text, add_special_tokens=formatter.add_special_tokens, truncation=False)
            length = max(length, len(encoded["input_ids"]))
            try:
                record.tokenized(tokenizer, max_length, formatter)
            except ValueError:
                over[table_id] = -1
        if length > max_length:
            over[table_id] = length
    return over

def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def excluded_base_tables(audit: Path | None) -> set[str]:
    if audit is None:
        return set()
    return {row["table_id"] for row in _load(audit)["matches"]}


def base_table_count(base: Path) -> int:
    return int(_load(base / "audit.json")["tables"])


def _prefiltered_for_current_benchmarks(manifest: dict) -> bool:
    """Whether selection already applied the current fingerprints and policy."""

    inputs = manifest.get("generation_inputs", {})
    recorded = inputs.get("contamination_artifacts", {})
    actual = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for path in EVAL_FINGERPRINTS
    }
    return recorded == actual and inputs.get("overlap_policy") == {
        "column_match_threshold": overlap_constants.COLUMN_MATCH_THRESHOLD,
        "min_matching_columns": overlap_constants.MIN_MATCHING_COLUMNS,
        "sketch_size": overlap_constants.SKETCH_SIZE,
    }


def taken_tables() -> tuple[set[str], set[str], dict[str, str | None]]:
    """Paths and fingerprints of the tables that a rung or the validation split holds.

    The third value maps each original parquet path of such a table to its
    target name, or None where only the path is on record.
    """

    taken_paths = rendered_paths()
    targets: dict[str, str | None] = {path: None for path in taken_paths}
    taken_paths |= {str(Path(p).resolve()) for p in _load(BASE_DELTA / "bad_tables.json")}
    for e in _load(BASE_DELTA / "manifest.json")["tables"]:
        taken_paths.add(_original_path(e)); taken_paths.add(str(Path(e["path"]).resolve()))
        targets[_original_path(e)] = e.get("target")
    first = _load(POOLS[0])["tables"]
    # Every fingerprint the first scan accepted is spoken for: either it is in a
    # rung already, or it is a validation table. So is every table of a delta
    # already rendered onto the ladder.
    taken_fingerprints = {e["fingerprint"] for e in first}
    for e in first:
        targets.setdefault(_original_path(e), e.get("target"))
    for delta in RENDERED_DELTAS:
        for e in _load(delta / "manifest.json")["tables"]:
            taken_fingerprints.add(e["fingerprint"])
            taken_paths.add(_original_path(e)); taken_paths.add(str(Path(e["path"]).resolve()))
            targets[_original_path(e)] = e.get("target")
    return taken_paths, taken_fingerprints, targets


def cap_row_copies(ranked: list[dict], cap: int, workers: int) -> list[dict]:
    """Ranked candidates without the row copies past ``cap`` per copy group.

    The tables that a rung or the validation split already holds count toward
    the cap of their group (``row_dedup.cap_copies``), so a candidate that
    copies one of them gets a place only if its group has room and its target
    name is new to the group.
    """

    from tabgym.data.t4 import row_dedup

    _, _, fixed_targets = taken_tables()
    fixed = sorted(p for p in fixed_targets if Path(p).exists())
    paths = fixed + [e["path"] for e in ranked]
    targets = [fixed_targets[p] for p in fixed] + [e.get("target") for e in ranked]
    print(f"row copies: hashing {len(fixed)} taken and {len(ranked)} candidate tables", flush=True)
    groups = row_dedup.copy_groups(row_dedup.hash_tables(paths, workers))
    keep = row_dedup.cap_copies(groups, targets, len(fixed), cap)
    kept = [ranked[i - len(fixed)] for i in keep if i >= len(fixed)]
    print(f"row copies: kept {len(kept)} of {len(ranked)} candidates at {cap} per copy group", flush=True)
    return kept


def candidates(pools: list[Path] = POOLS) -> list[dict]:
    """Classification tasks not yet in a rung, one per content fingerprint.

    Native classification tables rank first. If they do not fill the requested
    rung, regression tables with frozen quartile edges become four-class tasks,
    using the conversion already supported by the T4 loader, and after them the
    fallback-target tables of the whole-T4 scans (``ORIGIN_TIERS``).
    """

    missing = [str(path) for path in EVAL_FINGERPRINTS if not path.exists()]
    if missing:
        raise FileNotFoundError(f"evaluation fingerprints missing: {missing}")
    overlap = build_overlap_index(",".join(str(path) for path in EVAL_FINGERPRINTS))
    rejected_ids = set(_load(CANDIDATE_REJECTIONS).get("table_ids", [])) \
        if CANDIDATE_REJECTIONS.exists() else set()
    taken_paths, taken_fingerprints, _ = taken_tables()
    # One candidate per fingerprint: the entry whose target ranks in the best
    # tier, so a table a regression scan saw through a fallback column keeps the
    # scorer-first class target another scan found for it. Ties keep the first pool.
    best: dict[str, dict] = {}
    for pool in pools:
        if not pool.exists():
            continue
        pool_manifest = _load(pool)
        prefiltered = _prefiltered_for_current_benchmarks(pool_manifest)
        for source in pool_manifest["tables"]:
            if _table_id(source) in rejected_ids:
                continue
            # Every new table must carry the bottom-k sketches used by the
            # current three-suite contamination policy. Older records without
            # sketches are omitted rather than admitted under a weaker check.
            if source.get("column_sketches") is None:
                continue
            origin = source.get("task_origin", "native")
            # A scan with its regression quota met already records binned
            # regression tables as classification with their quartile edges.
            classification = (
                source["task_type"] == "classification"
                and origin in ("native", "fallback_class_target", "binned_regression")
            )
            binned = (
                source["task_type"] == "regression"
                and origin in ("native", "fallback_numeric_target")
                and bool(source.get("bin_edges"))
            )
            if not classification and not binned:
                continue
            e = dict(source)
            if binned:
                e.update(task_type="classification",
                         task_origin="binned_regression" if origin == "native" else f"binned_{origin}",
                         n_classes=len(e["bin_edges"]) + 1)
            path = _original_path(e)
            fp = e["fingerprint"]
            if path in taken_paths or str(Path(path).resolve()) in taken_paths or fp in taken_fingerprints:
                continue
            tier = ORIGIN_TIERS[e["task_origin"] if "task_origin" in e else "native"]
            if fp in best and ORIGIN_TIERS[best[fp].get("task_origin", "native")] <= tier:
                continue
            if not prefiltered and overlap.blocking_table(e.get("schema"), e["column_sketches"]):
                continue
            best[fp] = dict(e, path=str(Path(e["path"]).resolve()), original_path=path, pool=str(pool))
    out = list(best.values())
    out.sort(key=lambda e: (
        ORIGIN_TIERS[e.get("task_origin", "native")],
        stable_id("classification-scale-ladder-rank", {"seed": SEED, "path": e["original_path"]}),
    ))
    return out


def prepare(output: Path, sizes: list[int], dry_run: bool, base_dir: Path = BASE,
            budget: str = "train", exclude_base: Path | None = None,
            pools: list[Path] = POOLS, reserve: int = 0, shards: int = 1,
            row_copy_cap: int = 0, workers: int = 32) -> None:
    base = base_table_count(base_dir) - len(excluded_base_tables(exclude_base))
    ranked = candidates(pools)
    if row_copy_cap:
        ranked = cap_row_copies(ranked, row_copy_cap, workers)
    need = max(sizes) - base
    print(f"base {base} tables; {len(ranked)} new candidates from {Counter(e['pool'] for e in ranked)}; "
          f"largest size {max(sizes)} needs {need}")
    if len(ranked) < need:
        print(f"SHORT by {need - len(ranked)} tables; the largest reachable size is {base + len(ranked)}")
    if dry_run:
        return
    if len(ranked) < need:
        raise SystemExit(2)
    # The reserve is rendered with the rung so compose can backfill a table that
    # fails to render or that the trainer would refuse.
    chosen = ranked[:need + reserve]
    print(f"task origins of the {need} ranked tables: {dict(Counter(e.get('task_origin', 'native') for e in chosen[:need]))}; "
          f"reserve {len(chosen) - need}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(_load(POOLS[0]))
    manifest.update({"format_version": "t4-classification-ladder-delta-v1", "parent_manifests": [str(p) for p in pools],
                     "seed": SEED, "tables": chosen, "packaged_count": len(chosen),
                     "evaluation_fingerprint_sources": [str(p) for p in EVAL_FINGERPRINTS],
                     "binned_regression_count": sum(
                         e.get("task_origin") == "binned_regression" for e in chosen
                     ),
                     "task_origin_counts": dict(Counter(e.get("task_origin", "native") for e in chosen)),
                     "task_mix": {"classification": len(chosen), "regression": 0}})
    manifest["shards"] = shards
    write_json_atomic(output / "manifest.json", manifest)

    def write_materialization(tables: list[dict], suffix: str) -> Path:
        """Manifest, split and materialization config of one render job."""
        if suffix:
            write_json_atomic(output / f"manifest{suffix}.json", dict(manifest, tables=tables,
                                                                     packaged_count=len(tables)))
        records = [TableRecord(table_id=_table_id(e), source_family_id=_table_id(e),
                               task_type=TaskType.CLASSIFICATION, split="train",
                               row_count=int(e.get("row_count") or 1),
                               feature_count=int(e.get("feature_count") or 1), class_count=int(e["n_classes"]))
                   for e in tables]
        split = TableSplitManifest.build(records, seed=SEED, generation_version="t4-classification-ladder-delta-v1")
        write_json_atomic(output / f"split{suffix}.json", split.to_dict())
        config = {"split_manifest_path": str(output / f"split{suffix}.json"), "split": "train",
                  "source_output_dir": str(output / f"source{suffix}"),
                  "rendered_output_dir": str(output / f"rendered{suffix}"),
                  "t4_corpus_manifest": str(output / f"manifest{suffix}.json"), "shard_size": 10000,
                  "sampling": {"balance_classification_support": True, "global_seed": 20260818,
                               "permute_class_symbols": True, "permute_features": True,
                               "sample_tables_without_replacement": True,
                               "support_sizes": [4, 8, 16, 32], "total_episodes": len(tables)},
                  "rendering": rendering(budget)}
        path = output / f"materialize{suffix}.json"
        write_json_atomic(path, config)
        return path

    if shards == 1:
        path = write_materialization(chosen, "")
        how = f"run tabgym materialize --config {path}"
    else:
        # Contiguous rank slices, so the reserve sits in the last shard and each
        # shard loads only its own slice of the table manifest.
        per_shard = -(-len(chosen) // shards)
        for index in range(shards):
            write_materialization(chosen[index * per_shard:(index + 1) * per_shard], f"-{index:02d}")
        how = f"render {shards} shards with ops/materialize_classification_ladder_box.sh {output}"
    write_json_atomic(output / "rank.json", [_table_id(e) for e in chosen])
    print(f"prepared {output}: {len(chosen)} tables; {how}")


def _origin_counts(output: Path, selected) -> dict[str, int]:
    """Task origin of every new table of a rung, read from the delta manifest."""
    origin = {_table_id(e): e.get("task_origin", "native") for e in _load(output / "manifest.json")["tables"]}
    return dict(Counter(origin.get(e.source_episode.table_id, "native") for e in selected))


def compose(output: Path, sizes: list[int], drop: Path | None = None, verify: bool = True,
            base_dir: Path = BASE, exclude_base: Path | None = None) -> None:
    base_manifest = load_rendered_manifest(base_dir)
    excluded = excluded_base_tables(exclude_base)
    base = [e for e in iter_rendered_examples(base_dir, base_manifest)
            if e.source_episode.table_id not in excluded]
    if len(excluded) != base_table_count(base_dir) - len(base):
        raise ValueError("some excluded base tables are absent from the corpus")
    rendered = [output / "rendered"] if (output / "rendered").exists() else \
        sorted(p for p in output.glob("rendered-*") if (p / "manifest.json").exists())
    expected = _load(output / "manifest.json").get("shards", 1)
    if len(rendered) != expected:
        raise ValueError(f"{len(rendered)} of {expected} delta shards are rendered")
    by_table, delta_ids, delta_sources = {}, [], []
    for directory in rendered:
        delta_manifest = load_rendered_manifest(directory)
        if delta_manifest.rendering_contract_id != base_manifest.rendering_contract_id:
            raise ValueError(f"{directory.name} rendered under a different contract than {base_dir.name}")
        delta_ids.append(delta_manifest.manifest_id)
        delta_sources.append(delta_manifest.source_episode_manifest_id)
        by_table.update((e.source_episode.table_id, e) for e in iter_rendered_examples(directory, delta_manifest))
    delta_id = delta_ids[0] if len(delta_ids) == 1 else stable_id("classification-ladder-delta-shards", delta_ids)
    delta_source = delta_sources[0] if len(delta_sources) == 1 else \
        stable_id("classification-ladder-delta-shard-sources", delta_sources)
    rank = _load(output / "rank.json")
    # A ranked table the renderer could not load is backfilled from the reserve,
    # like one the trainer would refuse.
    missing = [t for t in rank if t not in by_table]
    print(f"{len(by_table)} rendered of {len(rank)} ranked; {len(missing)} not rendered")
    ordered = [by_table[t] for t in rank if t in by_table]
    # The render budget is measured with a different tokenizer than training
    # uses, so a few prompts land past the training max_length and lose their
    # answer spans. Skip them and backfill from the ranked reserve rather than
    # truncating an answer or leaving the rung short of its nominal size.
    dropped = {row[1] for row in _load(drop)} if drop is not None else set()
    if verify:
        over = over_max_length(base + ordered)
        print(f"{len(over)} examples exceed the training max_length: {sorted(over.items(), key=lambda kv: -kv[1])[:5]}")
        dropped |= set(over)
    for size in sorted(sizes):
        needed = size - len(base)
        eligible = [e for e in ordered if e.source_episode.table_id not in dropped]
        if len(eligible) < needed:
            raise ValueError(f"cannot reach {size}: {len(base)} base + {len(eligible)} eligible new")
        selected = eligible[:needed]
        examples = base + selected
        ids = [e.source_episode.table_id for e in examples]
        if len(ids) != len(set(ids)):
            raise ValueError("a table appears twice")
        corpus = CORPORA / f"classification-{size // 1000}k"
        written = materialize_rendered_examples(
            examples, corpus,
            source_episode_manifest_id=stable_id("classification-scale-ladder-source", {
                "base": base_manifest.source_episode_manifest_id, "delta": delta_source,
                "episodes": [e.source_episode.episode_id for e in examples]}),
            rendering_contract_id=base_manifest.rendering_contract_id)
        audit = {"base_manifest_id": base_manifest.manifest_id, "base_tables": len(base),
                 "excluded_base_table_ids": sorted(excluded),
                 "delta_manifest_id": delta_id, "new_tables": len(examples) - len(base),
                 "nominal_size": size, "tables": len(examples), "manifest_id": written.manifest_id,
                 "dropped_over_max_length": sorted(dropped),
                 "not_rendered": sorted(missing),
                 "task_origin_counts": _origin_counts(output, selected),
                 "replacement_table_ids": sorted(
                     {e.source_episode.table_id for e in selected} - set(rank[:needed])
                 ),
                 "support_histogram": dict(Counter(e.realized_support_count for e in examples))}
        write_json_atomic(corpus / "audit.json", audit)
        print(f"{corpus}: {len(examples)} tables (nominal {size}), {written.manifest_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "compose"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--sizes", default="32000,64000")
        p.add_argument("--base", default=BASE.name,
                       help="corpus under scale-end-v1/corpora that the new rungs extend (classification-25k or -64k)")
        p.add_argument("--exclude-base", type=Path, default=None,
                       help="evaluation-overlap audit whose matched base tables are removed")
        if name == "prepare":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--budget", choices=sorted(BUDGET_TOKENIZERS), default="train",
                           help="which tokenizer counts the prompt budget; 'ladder' joins the frozen rendering-171c1e04 ladder")
            p.add_argument("--candidate-pools", default=",".join(str(path) for path in POOLS),
                           help="comma-separated T4 manifests supplying new tables")
            p.add_argument("--reserve", type=int, default=0,
                           help="ranked tables past the largest size, rendered as replacements")
            p.add_argument("--shards", type=int, default=1, help="independent render jobs")
            p.add_argument("--row-copy-cap", type=int, default=0,
                           help="keep at most this many tables per row-copy group, each with its own "
                                "target name (tabgym/data/t4/row_dedup.py); 0 keeps every copy")
            p.add_argument("--workers", type=int, default=32, help="processes that hash table rows")
        else:
            p.add_argument("--drop", type=Path, default=None,
                           help="JSON list of [episode_id, table_id, tokens] rows to leave out (over max_length)")
            p.add_argument("--no-verify", action="store_true",
                           help="skip re-tokenizing every example with the training tokenizer")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s]
    base_dir = CORPORA / args.base
    if args.command == "prepare":
        prepare(args.output, sizes, args.dry_run, base_dir=base_dir, budget=args.budget,
                exclude_base=args.exclude_base,
                pools=[Path(path) for path in args.candidate_pools.split(",") if path],
                reserve=args.reserve, shards=args.shards,
                row_copy_cap=args.row_copy_cap, workers=args.workers)
    else:
        compose(args.output, sizes, args.drop, verify=not args.no_verify, base_dir=base_dir,
                exclude_base=args.exclude_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
