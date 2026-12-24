"""Export frozen classification episodes under the Qwen3.5 token budget."""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from tabgym.data.pipeline import MaterializationJobConfig
from tabgym.data.t4.tables import load_packaged_table
from tabgym.prompting.render import render_training_example
from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SUITES = ("multabench", "strable", "beyondarena")
SHOTS = (4, 8, 16, 32, 64, 128)
#: The one released card format: Gemini at the 512-token cap with the reviewed
#: real-target Target lines, and the Qwen writers at the 512-token cap under
#: table-card-v3. Paths are relative to the table-cards root.
CARD_SUITES = ("beyondarena", "strable", "multabench", "multabench-binned")
CARD_SOURCES = {
    "gemini-3.8-flash": lambda suite: ("multabench-binned/cards-real-target.json" if suite == "multabench-binned"
                                       else f"gemini-cap512/{suite}/cards-real-target.json"),
    "qwen3.5-9b": lambda suite: f"qwen3.5-9b-cap512-v3/{suite}/cards.json",
    "qwen3.5-27b": lambda suite: f"qwen3.5-27b-cap512-v3/{suite}/cards.json",
}
#: The T4 cards are in the repository `anonymous-org/t4_training_corpora` (config
#: `t4-cards`) since 2026-11-27; `export_t4_cards` writes the files for it.
#: T4 cards, in the cap-256 table-card-v2 format that the schema-card training
#: run read. The T4 prompts named the real target, so the writer saw it.
T4_CARD_SOURCES = {
    "training": {"gemini-3.8-flash": "classification-256k/cards.json",
                 "qwen3.5-9b": "qwen3.5-9b/classification-256k/cards.json"},
    "validation": {"gemini-3.8-flash": "validation-kmix-4-32/cards.json",
                   "qwen3.5-9b": "qwen3.5-9b/validation-kmix-4-32/cards.json"},
}
T4_CARDS_README = (
    "## T4 schema cards\n\n"
    "The `t4-cards` config holds the schema cards of the T4 tables: the 256,000 training tables of the "
    "schema-card training run (`training`) and the 100 validation tables (`validation`), from Gemini 3.8 Flash "
    "and Qwen3.5-9B. The writer prompt is the one of the benchmark cards, and the T4 prompts name the real "
    "target. These cards are at most 256 Qwen3.5-9B tokens, and the writer prompt has the version "
    "`table-card-v2`. `task_id` is the T4 table id. The T4 tables are not in this repository.\n"
)
CARDS_README = (
    "## Schema cards\n\n"
    "The `cards` config holds one schema-only description of each task, from three writers: "
    "Gemini 3.8 Flash, Qwen3.5-9B and Qwen3.5-27B. A writer saw the column names, the kind of each column "
    "and the class values, and no rows. Each card has a Table line, one line per column (at most 20) and a "
    "Target line that names the real target, and is at most 512 Qwen3.5-9B tokens. A filter refused a card "
    "that uses a forbidden word (such as correlate, predict or indicates), states a count or a percentage, "
    "names a class value outside the Target line or names a benchmark dataset. A refused card has `fallback` true and an empty `text`; its prompt keeps the generic task line "
    "`A tabular prediction task drawn from web tables.` A card replaces that line in the prompt. Join on "
    "`benchmark` and `task_id`. The `multabench-binned` rows describe the MulTaBench regression tables cut into "
    "four quantile bins.\n"
)


class _BatchTokenCounter:
    def __init__(self, rendering):
        import os
        os.environ.setdefault("RAYON_NUM_THREADS", "4")
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            rendering.budget_tokenizer_name, revision=rendering.budget_tokenizer_revision)
        self.cache = {}

    def __call__(self, text):
        if text in self.cache:
            return self.cache[text]
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def batched(self, examples):
        from itertools import islice
        classified = (e for e in examples if e.source_episode.task_type.value == "classification")
        while batch := list(islice(classified, 64)):
            prompts = [e.prompt for e in batch]
            encoded = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
            self.cache = {prompt: len(ids) for prompt, ids in zip(prompts, encoded, strict=True)}
            yield from batch
        self.cache.clear()


def prepare_release(output: str, artifact_root: str, repo_root: str) -> None:
    import fcntl
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_release(output, artifact_root, repo_root)


def _prepare_release(output: str, artifact_root: str, repo_root: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out, artifacts, repo = Path(output), Path(artifact_root).expanduser(), Path(repo_root)
    out.mkdir(parents=True, exist_ok=True)
    cells = []
    counter = None
    for suite in SUITES:
        corpus_path = repo / "results/corpora" / f"{suite}-core/manifest.json"
        corpus = json.loads(corpus_path.read_text())
        entries = {t["table_id"]: t for t in corpus["tables"]}
        for k in SHOTS:
            source = artifacts / f"{suite}-core-budget64k/k{k}/rendered"
            manifest = load_rendered_manifest(source)
            # Both published scale checkpoints must identify this frozen input.
            for run in ("tables-256k", "tables-512k"):
                evaluation = json.loads((repo / "results/aggregations/scale-end-v1/runs" / run /
                    f"evaluations/{suite}-budget64k/k{k}/evaluation.json").read_text())
                if evaluation["eval_manifest_id"] != manifest.manifest_id:
                    raise ValueError(f"evaluation manifest mismatch: {suite} k{k} {run}")
            cfg = MaterializationJobConfig.from_json(repo / f"configs/benchmark/{suite}_budget64k_k{k}.json")
            rendering = replace(cfg.rendering, budget_tokenizer_name="Qwen/Qwen3.5-9B",
                                budget_tokenizer_revision=REVISION)
            if counter is None:
                counter = _BatchTokenCounter(rendering)
            dest = out / "data" / suite / f"k{k}.parquet"
            audit_path = dest.with_suffix(".json")
            if audit_path.exists():
                audit = json.loads(audit_path.read_text())
                if (audit["input_manifest_id"] != manifest.manifest_id or
                    audit["rendering_contract_id"] != rendering.contract_id or
                    sha256(dest.read_bytes()).hexdigest() != audit["sha256"]):
                    raise ValueError(f"existing release cell mismatch: {dest}")
                cells.append(audit)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(".parquet.tmp")
            writer, rows, tables, seen = None, [], {}, set()
            count = changed = dropped = 0
            try:
                examples = iter_rendered_examples(source, manifest)
                if manifest.rendering_contract_id != rendering.contract_id:
                    examples = counter.batched(examples)
                for old in examples:
                    ep = old.source_episode
                    if ep.task_type.value != "classification":
                        continue
                    if ep.episode_id in seen:
                        raise ValueError(f"duplicate episode {ep.episode_id}")
                    seen.add(ep.episode_id)
                    if ep.table_id not in tables:
                        tables[ep.table_id] = load_packaged_table(entries[ep.table_id], corpus_path.parent,
                                                                 keep_blank_labels=True)
                    table, partition = tables[ep.table_id]
                    if partition is None or not set(ep.support_row_ids) <= set(partition[0]) or ep.query_row_id not in partition[1]:
                        raise ValueError(f"invalid train/test provenance: {ep.episode_id}")
                    if str(table.target.loc[ep.query_row_id]) != ep.query_target:
                        raise ValueError(f"query target mismatch: {ep.episode_id}")
                    if tuple(str(table.target.loc[r]) for r in ep.support_row_ids) != ep.support_targets:
                        raise ValueError(f"support target mismatch: {ep.episode_id}")
                    # An identical content-addressed contract can reuse its validated rendering.
                    if manifest.rendering_contract_id == rendering.contract_id:
                        new = old
                    elif (manifest.rendering_contract_id == cfg.rendering.contract_id and
                          old.realized_support_count == len(ep.support_row_ids) and
                          counter(old.prompt) <= rendering.max_prompt_tokens):
                        # Only the budget tokenizer changed, and every demonstration still fits.
                        new = replace(old, rendering_contract_id=rendering.contract_id,
                                      prompt_token_count=counter(old.prompt), exceeds_budget=False)
                    else:
                        new = render_training_example(table, ep, rendering, token_counter=counter)
                    new.validate()
                    if new.exceeds_budget:
                        raise ValueError(f"query alone exceeds budget: {ep.episode_id}")
                    changed += new.prompt != old.prompt
                    dropped += len(new.dropped_support_row_ids)
                    entry = entries[ep.table_id]
                    rows.append({"episode_id": ep.episode_id, "benchmark": suite,
                        "task_id": ep.table_id, "dataset": entry["dataset"],
                        "problem_type": entry["problem_type"], "eval_metric": entry["eval_metric"],
                        "fold": str(entry.get("fold", entry.get("split"))),
                        "requested_k": k, "realized_k": new.realized_support_count,
                        "prompt": new.prompt, "completion": new.direct_completion,
                        "gold_answer": new.gold_answer, "answer_choices": new.answer_choices,
                        "label_to_answer": [{"label": label, "answer": answer} for label, answer in new.answer_by_label.items()],
                        "prompt_token_count": new.prompt_token_count,
                        "dropped_support_row_ids": list(new.dropped_support_row_ids),
                        "source_episode_json": json.dumps(ep.to_dict(), ensure_ascii=False),
                        "rendering_contract_id": rendering.contract_id,
                        "input_manifest_id": manifest.manifest_id})
                    count += 1
                    if len(rows) >= 256:
                        batch = pa.Table.from_pylist(rows)
                        batch = batch.set_column(batch.schema.get_field_index("dropped_support_row_ids"), "dropped_support_row_ids", pa.array([r["dropped_support_row_ids"] for r in rows], type=pa.list_(pa.string())))
                        if writer is None:
                            writer = pq.ParquetWriter(temporary, batch.schema)
                        writer.write_table(batch.cast(writer.schema))
                        rows.clear()
                if count != manifest.classification_count:
                    raise ValueError("classification count mismatch")
                if rows:
                    batch = pa.Table.from_pylist(rows)
                    batch = batch.set_column(batch.schema.get_field_index("dropped_support_row_ids"), "dropped_support_row_ids", pa.array([r["dropped_support_row_ids"] for r in rows], type=pa.list_(pa.string())))
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, batch.schema)
                    writer.write_table(batch.cast(writer.schema))
            finally:
                if writer is not None:
                    writer.close()
            temporary.replace(dest)
            audit = {"suite": suite, "k": k, "count": count, "changed_prompts": changed,
                "dropped_demonstrations": dropped, "input_manifest_id": manifest.manifest_id,
                "rendering_contract_id": rendering.contract_id, "rendering": asdict(rendering),
                "file": str(dest.relative_to(out)), "sha256": sha256(dest.read_bytes()).hexdigest()}
            audit_path.write_text(json.dumps(audit, indent=2) + "\n")
            cells.append(audit)
            print(f"complete {suite} k{k}: {count} episodes, {changed} changed prompts", flush=True)
    (out / "release.json").write_text(json.dumps({"format_version": "hf-episodes-v1", "cells": cells}, indent=2) + "\n")
    metadata = "---\nconfigs:\n" + "".join(
        f"- config_name: {s}\n  data_files:\n  - split: test\n    path: data/{s}/*.parquet\n" for s in SUITES) + "---\n"
    (out / "README.md").write_text(metadata + "\n# TabGym few-shot classification evaluation episodes\n\n"
        "Frozen classification source episodes from MulTaBench text, STRABLE and BeyondArena, "
        "rendered with the Qwen3.5-9B tokenizer at revision `" + REVISION + "` and a 65,536-token prompt budget. "
        "Support sizes are 4, 8, 16, 32, 64 and 128. Support comes from task train partitions; queries come from test partitions.\n\n"
        "The source episodes match the 256k/512k scale evaluations. These Qwen3.5-budgeted prompts "
        "are validated against the frozen input manifests; consult the per-cell audit for contract identities and prompt changes. "
        "Per-cell prompt changes and provenance are recorded in `release.json`.\n\n"
        "Prompts use `tabgym-natural-v2`, with at most 400 characters per cell, ten significant digits "
        "for numerical values, and `<MISSING>` for missing values. The evaluation seed is 20260820; "
        "sampling requests 32 queries per class and enforces a maximum of ten classes. "
        "Task folds follow each upstream suite's protocol. The test split contains evaluation queries "
        "with labeled support examples embedded in each prompt; it is not a training split.\n\n"
        "Load a suite with `load_dataset(\"anonymous-org/few_shot_tabular_benchmarks\", "
        "\"strable\", split=\"test\")` and filter `requested_k` to select a support size. "
        "`source_episode_json` preserves the original structured episode metadata.\n\n"
        "`completion` preserves the leading space for plain prompt continuation. "
        "Classification labels are permuted per episode; score the ordered `answer_choices` and use `label_to_answer` "
        "to recover class probabilities. All three suites use the BeyondArena protocol: ROC AUC for binary tasks "
        "and log loss for multiclass tasks. Aggregate by task before comparing models.\n\n"
        "Source suites: https://huggingface.co/datasets/TabArena/BeyondArena, "
        "https://huggingface.co/datasets/inria-soda/STRABLE-benchmark, https://github.com/alanarazi7/MulTaBench.\n\n"
        "Publication status: local release candidate. Underlying table redistribution terms and required "
        "attributions must be verified before public upload.\n")


def export_table_cards(output: str, cards_root: str) -> dict:
    """Write the released schema cards to `cards/<benchmark>.parquet` and add them to the README."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tabgym.data.table_cards import TableCardManifest

    out, root = Path(output), Path(cards_root).expanduser()
    counts = {}
    for suite in CARD_SUITES:
        rows = []
        for writer, source in CARD_SOURCES.items():
            path = root / source(suite)
            manifest = TableCardManifest.load(path)
            header = manifest.header
            if header["card_tokens"] != 512:
                raise ValueError(f"{path}: card cap {header['card_tokens']}, the release uses 512")
            for card in sorted(manifest.cards.values(), key=lambda c: c.table_id):
                rows.append({"benchmark": suite, "task_id": card.table_id, "writer": writer,
                             "text": "" if card.fallback else card.text, "fallback": card.fallback,
                             "truncated": card.truncated, "token_count": card.token_count,
                             "instruction_version": header["instruction_version"],
                             "manifest_id": manifest.manifest_id})
        dest = out / "cards" / f"{suite}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), dest)
        counts[suite] = len(rows)
    readme = out / "README.md"
    text = readme.read_text()
    if "config_name: cards" not in text:
        text = text.replace("---\n\n#", "- config_name: cards\n  data_files:\n  - split: test\n"
                            "    path: cards/*.parquet\n---\n\n#", 1)
    if "## Schema cards" not in text:
        text = text.rstrip("\n") + "\n\n" + CARDS_README
    readme.write_text(text)
    return counts


def export_t4_cards(output: str, cards_root: str) -> dict:
    """Write the T4 schema cards to `t4-cards/<split>.parquet` and add them to the README."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tabgym.data.table_cards import TableCardManifest

    out, root = Path(output), Path(cards_root).expanduser()
    counts = {}
    for split, sources in T4_CARD_SOURCES.items():
        dest = out / "t4-cards" / f"{split}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        count = 0
        for name, source in sources.items():
            manifest = TableCardManifest.load(root / source)
            header, manifest_id = manifest.header, manifest.manifest_id  # a property that hashes every card
            cards = sorted(manifest.cards.values(), key=lambda c: c.table_id)
            for start in range(0, len(cards), 50_000):
                batch = pa.Table.from_pylist([{
                    "split": split, "task_id": c.table_id, "writer": name,
                    "text": "" if c.fallback else c.text, "fallback": c.fallback, "truncated": c.truncated,
                    "token_count": c.token_count, "card_tokens": header["card_tokens"],
                    "instruction_version": header["instruction_version"],
                    "manifest_id": manifest_id} for c in cards[start:start + 50_000]])
                if writer is None:
                    writer = pq.ParquetWriter(dest, batch.schema)
                writer.write_table(batch)
                count += len(batch)
        writer.close()
        counts[split] = count
    readme = out / "README.md"
    text = readme.read_text()
    if "config_name: t4-cards" not in text:
        text = text.replace("---\n\n#", "- config_name: t4-cards\n  data_files:\n"
                            "  - split: training\n    path: t4-cards/training.parquet\n"
                            "  - split: validation\n    path: t4-cards/validation.parquet\n---\n\n#", 1)
    if "## T4 schema cards" not in text:
        text = text.rstrip("\n") + "\n\n" + T4_CARDS_README
    readme.write_text(text)
    return counts


def publish_release(output: str, repo_id: str, private: bool = False) -> str:
    """Upload a validated release.

    A public upload needs the recorded source redistribution review. A private
    upload does not, and it makes the repository private before it uploads.
    """
    from huggingface_hub import HfApi

    root = Path(output)
    release = json.loads((root / "release.json").read_text())
    review = json.loads((root / "license-review.json").read_text())
    if not private and review.get("publication_ready") is not True:
        raise ValueError("source redistribution review is incomplete; see license-review.json")
    expected = {(s, k) for s in SUITES for k in SHOTS}
    if {(c["suite"], c["k"]) for c in release["cells"]} != expected:
        raise ValueError("release must cover all 18 suite/support-size cells")
    for cell in release["cells"]:
        if sha256((root / cell["file"]).read_bytes()).hexdigest() != cell["sha256"]:
            raise ValueError(f"release file changed: {cell['file']}")
    validate_release(output)
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=private)
    if private:
        api.update_repo_settings(repo_id, repo_type="dataset", private=True)
        if not api.repo_info(repo_id, repo_type="dataset").private:
            raise RuntimeError(f"{repo_id} is still public; refusing to upload")
    commit = api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=root,
        allow_patterns=["README.md", "release.json", "validation.json", "license-review.json", "*-attribution.json", "data/**/*.parquet", "data/**/*.json", "cards/*.parquet", "t4-cards/*.parquet"],
        commit_message="Release Qwen3.5-budgeted few-shot classification episodes")
    return commit.oid


def validate_release(output: str) -> dict:
    """Check exported records and checksums without loading prompt text into memory."""
    import pyarrow.parquet as pq

    root = Path(output)
    release = json.loads((root / "release.json").read_text())
    expected = {(s, k) for s in SUITES for k in SHOTS}
    cells = release["cells"]
    if len(cells) != len(expected) or {(c["suite"], c["k"]) for c in cells} != expected:
        raise ValueError("release cell coverage mismatch")
    total = 0
    for cell in cells:
        file = root / cell["file"]
        if sha256(file.read_bytes()).hexdigest() != cell["sha256"]:
            raise ValueError(f"checksum mismatch: {file}")
        table = pq.read_table(file, columns=["episode_id", "requested_k", "realized_k", "prompt_token_count", "gold_answer", "completion", "answer_choices", "rendering_contract_id", "input_manifest_id"])
        if len(table) != cell["count"]:
            raise ValueError(f"count mismatch: {file}")
        seen = set()
        for row in table.to_pylist():
            if row["episode_id"] in seen:
                raise ValueError(f"duplicate episode: {file}")
            seen.add(row["episode_id"])
            if (row["requested_k"] != cell["k"] or not 0 <= row["realized_k"] <= cell["k"] or
                row["prompt_token_count"] is None or row["prompt_token_count"] > 65536 or
                row["completion"].strip() != row["gold_answer"] or
                row["gold_answer"] not in row["answer_choices"] or
                row["rendering_contract_id"] != cell["rendering_contract_id"] or
                row["input_manifest_id"] != cell["input_manifest_id"]):
                raise ValueError(f"invalid exported record: {row['episode_id']}")
        total += len(table)
    result = {"validated_cells": len(cells), "validated_episodes": total}
    (root / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="schema cards and private upload of the episode release")
    sub = parser.add_subparsers(dest="command", required=True)
    cards = sub.add_parser("cards", help="write cards/<benchmark>.parquet and t4-cards/<split>.parquet into a prepared release")
    cards.add_argument("--output", required=True)
    cards.add_argument("--cards-root", default="~/tabgym-artifacts/table-cards")
    publish = sub.add_parser("publish-private", help="make the repository private, then upload the release")
    publish.add_argument("--output", required=True)
    publish.add_argument("--repo-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "cards":
        print(export_table_cards(args.output, args.cards_root))
        print(export_t4_cards(args.output, args.cards_root))
    else:
        print(publish_release(args.output, args.repo_id, private=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
