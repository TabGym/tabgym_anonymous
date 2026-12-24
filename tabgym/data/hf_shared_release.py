"""Export the shared-support evaluation episodes as the benchmark release.

A shared-support corpus pairs every query row of a task with each of S support
draws: 8 draws up to k=32, 4 draws at k=64 and k=128, and 2 draws at k=256.
Classification cells come from the real-target renders, and regression cells
from the bins100 renders. The release has three versions of each suite:

- `64k`: the prompts at a budget of 65,536 tokens, k=4 to 128.
- `full`: the same episodes at a budget of 262,000 tokens, k=4 to 256. A task
  that the 64k budget cut comes from the full-context render of the same
  episodes (`tools/full_context_renders.py`); every other task keeps its 64k
  prompts, which a larger budget renders the same.
- `llama128k`: the episodes of `full` whose prompt fits the 131,072-token
  context of Llama 3.1, counted with its tokenizer.

The exporter copies finished renders; it renders nothing.

    python -m tabgym.data.hf_shared_release prepare --output DIR [--workers 12]
    python -m tabgym.data.hf_shared_release validate --output DIR
    python -m tabgym.data.hf_shared_release publish --output DIR --repo-id anonymous-org/few_shot_tabular_benchmarks
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

from tabgym.data.hf_release import CARDS_README

SHOTS = (4, 8, 16, 32, 64, 128)
FULL_SHOTS = (*SHOTS, 256)
SUITES = ("beyondarena", "strable", "multabench")
FORMAT_VERSION = "hf-shared-episodes-v2"
BUDGETS = {"64k": 65536, "full": 262000}
#: The renderer fits a prompt with the word "target" in the task line and then writes the real
#: target name, so a prompt can be a few tokens over its budget (20 at most in the release).
NAME_SLACK = 32
LLAMA_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
LLAMA_CONTEXT = 131072
#: Room for a chat template and the answer tokens inside the Llama context.
LLAMA_MARGIN = 128
#: A prompt below this many Qwen3.5 tokens fits the Llama context without a count
#: (the Llama tokenizer gives at most 0.98 times the Qwen3.5 count on a sample of full-context prompts).
LLAMA_SKIP_BELOW = 100000
SUFFIX = {"64k": "", "full": "-full", "llama128k": "-llama128k"}
#: Corpus root of each suite and task type, without the draw count.
ROOTS = {
    ("beyondarena", "classification"): "beyondarena-core-shared{sets}-real-target-budget64k",
    ("beyondarena", "regression"): "beyondarena-core-shared{sets}-real-target-budget64k",
    ("strable", "classification"): "strable-core-shared{sets}-real-target-v2-budget64k",
    ("strable", "regression"): "strable-core-shared{sets}-real-target-v2-budget64k",
    ("multabench", "classification"): "multabench-full-shared{sets}-real-target-budget64k",
    ("multabench", "regression"): "multabench-core-shared{sets}-real-target-budget64k",
}
#: Corpus manifest that gives the dataset, the fold and the metric of each task.
TASK_MANIFESTS = {
    ("beyondarena", "classification"): "beyondarena-core",
    ("beyondarena", "regression"): "beyondarena-core",
    ("strable", "classification"): "strable-core",
    ("strable", "regression"): "strable-core",
    ("multabench", "classification"): "multabench-full",
    ("multabench", "regression"): "multabench-core",
}


def support_sets(k: int) -> int:
    """Return the reported number of support draws at support size `k`."""
    return 2 if k > 128 else 8 if k <= 32 else 4


def config_name(suite: str, task_type: str, variant: str = "64k") -> str:
    base = suite if task_type == "classification" else f"{suite}-regression"
    return base + SUFFIX[variant]


def shared_cells(artifact_root: Path) -> list[dict]:
    """Return the 64k cells: one for each suite, task type and support size, with its rendered directory."""
    cells = []
    for suite in SUITES:
        for task_type in ("classification", "regression"):
            for k in SHOTS:
                sets = support_sets(k)
                leaf = f"k{k}" if task_type == "classification" else f"k{k}-5digit-qwen35-bins100"
                cells.append({
                    "suite": suite, "task_type": task_type, "k": k, "support_sets": sets,
                    "base": str(Path(artifact_root) / ROOTS[suite, task_type].format(sets=sets) / leaf / "rendered"),
                    "cut": [], "parts": [], "outputs": {"64k": f"data/{config_name(suite, task_type)}/k{k}.parquet"},
                })
    return cells


def full_cells() -> list[dict]:
    """Return the full-context cells; each one writes the `full` and the `llama128k` file."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.full_context_renders import full_cells as cells

    out = []
    for cell in cells():
        suite, task_type, k = cell["suite"], cell["task_type"], cell["k"]
        out.append({**cell, "outputs": {
            variant: f"data/{config_name(suite, task_type, variant)}/k{k}.parquet" for variant in ("full", "llama128k")}})
    return out


def _set_id(table_id: str, support_row_ids) -> str:
    return sha256(json.dumps([table_id, list(support_row_ids)]).encode()).hexdigest()[:16]


def _content_key(episode) -> tuple:
    return (episode.table_id, tuple(episode.support_row_ids), episode.query_row_id, episode.episode_seed,
            tuple(episode.feature_ids))


_LLAMA = None


def llama_fits(prompt: str, completion: str, qwen_tokens: int) -> bool:
    """Return True if the prompt and its answer fit the Llama 3.1 context with room for a chat template."""
    global _LLAMA
    if qwen_tokens < LLAMA_SKIP_BELOW:
        return True
    if _LLAMA is None:
        from transformers import AutoTokenizer

        _LLAMA = AutoTokenizer.from_pretrained(LLAMA_MODEL, revision=LLAMA_REVISION)
    count = len(_LLAMA(prompt + completion, add_special_tokens=True)["input_ids"])
    return count <= LLAMA_CONTEXT - LLAMA_MARGIN


class _Writer:
    def __init__(self, path: Path):
        self.path, self.temporary = path, path.with_suffix(".parquet.tmp")
        self.writer, self.schema, self.rows, self.count = None, None, [], 0
        self.tasks: dict[str, set] = {}
        self.over_budget = 0

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.count += 1
        self.over_budget += bool(row["exceeds_budget"])
        self.tasks.setdefault(row["task_id"], set()).add(row["support_set"])
        if len(self.rows) >= 256:
            self.flush()

    def flush(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not self.rows:
            return
        batch = pa.Table.from_pylist(self.rows, schema=self.schema)
        if self.writer is None:
            self.schema = batch.schema
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.temporary, self.schema, compression="zstd", compression_level=9)
        self.writer.write_table(batch)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        if self.writer is None:
            raise ValueError(f"no rows for {self.path}")
        self.writer.close()
        self.temporary.replace(self.path)


def _row(example, cell: dict, entry: dict, episode_id: str, index: int, set_id: str, manifest) -> dict:
    episode = example.source_episode
    answers = dict(example.answer_by_label) if cell["task_type"] == "classification" else {}
    return {
        "episode_id": episode_id, "benchmark": cell["suite"], "task_id": episode.table_id,
        "dataset": str(entry.get("dataset", "")), "problem_type": str(entry.get("problem_type", cell["task_type"])),
        "fold": str(entry.get("fold", entry.get("split", ""))),
        "task_type": cell["task_type"], "requested_k": cell["k"], "realized_k": example.realized_support_count,
        "support_set": index, "support_set_id": set_id,
        "prompt": example.prompt, "completion": example.direct_completion,
        "gold_answer": example.direct_completion.strip(),
        "answer_choices": list(example.answer_choices) if cell["task_type"] == "classification" else [],
        "label_to_answer": [{"label": str(label), "answer": str(answer)} for label, answer in answers.items()],
        "answer_transform": example.answer_transform or "",
        "query_target": str(episode.query_target),
        "prompt_token_count": example.prompt_token_count,
        "exceeds_budget": bool(example.exceeds_budget),
        "dropped_support_rows": len(example.dropped_support_row_ids),
        "source_episode_json": json.dumps(episode.to_dict(), ensure_ascii=False, default=str),
        "rendering_contract_id": manifest.rendering_contract_id, "input_manifest_id": manifest.manifest_id,
    }


def export_cell(cell: dict, output: str, repo_root: str) -> list[dict]:
    """Write the files of one cell and return one audit record for each file."""
    from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest

    out, repo = Path(output), Path(repo_root)
    audits = [out / path.replace(".parquet", ".json") for path in cell["outputs"].values()]
    if all(path.exists() for path in audits) and all(
            _sha256(out / json.loads(p.read_text())["file"]) == json.loads(p.read_text())["sha256"] for p in audits):
        return [json.loads(p.read_text()) for p in audits]
    corpus = json.loads((repo / "results/corpora" / TASK_MANIFESTS[cell["suite"], cell["task_type"]] / "manifest.json").read_text())
    entries = {t["table_id"]: t for t in corpus["tables"]}
    writers = {variant: _Writer(out / path) for variant, path in cell["outputs"].items()}
    cut = set(cell["cut"])
    seen: set[str] = set()
    sets: dict[str, dict[str, int]] = {}
    base_ids: dict[tuple, str] = {}
    inputs = []

    def emit(example, episode_id: str, manifest) -> None:
        episode = example.source_episode
        if episode.task_type.value != cell["task_type"]:
            return
        if episode_id in seen:
            raise ValueError(f"duplicate episode {episode_id}")
        seen.add(episode_id)
        if cell["task_type"] == "regression" and example.answer_transform != "bins100":
            raise ValueError(f"regression cell is not a bins100 render: {cell}")
        set_id = _set_id(episode.table_id, episode.support_row_ids)
        task_sets = sets.setdefault(episode.table_id, {})
        index = task_sets.setdefault(set_id, len(task_sets))
        if index >= cell["support_sets"]:
            raise ValueError(f"{episode.table_id} has more than {cell['support_sets']} support draws")
        row = _row(example, cell, entries.get(episode.table_id, {}), episode_id, index, set_id, manifest)
        for variant, writer in writers.items():
            if variant == "llama128k" and not llama_fits(row["prompt"], row["completion"], row["prompt_token_count"]):
                continue
            writer.add(row)

    try:
        if cell["base"]:
            manifest = load_rendered_manifest(Path(cell["base"]))
            inputs.append(manifest.manifest_id)
            for example in iter_rendered_examples(Path(cell["base"]), manifest):
                episode = example.source_episode
                if episode.table_id in cut:
                    base_ids[_content_key(episode)] = episode.episode_id
                    continue
                emit(example, episode.episode_id, manifest)
        for part in cell["parts"]:
            manifest = load_rendered_manifest(Path(part))
            inputs.append(manifest.manifest_id)
            for example in iter_rendered_examples(Path(part), manifest):
                episode = example.source_episode
                if episode.task_type.value != cell["task_type"]:
                    continue
                episode_id = episode.episode_id
                if cell["base"]:
                    # A part holds the 64k episodes of a cut task; keep their 64k ids.
                    episode_id = base_ids.pop(_content_key(episode))
                emit(example, episode_id, manifest)
        if base_ids:
            raise ValueError(f"{len(base_ids)} episodes of the cut tasks are not in the parts of {cell['outputs']}")
        for writer in writers.values():
            writer.close()
    finally:
        for writer in writers.values():
            if writer.writer is not None and writer.temporary.exists():
                writer.writer.close()
    records = []
    for (variant, path), audit_path in zip(cell["outputs"].items(), audits):
        writer = writers[variant]
        audit = {"suite": cell["suite"], "task_type": cell["task_type"], "k": cell["k"], "variant": variant,
                 "config": Path(path).parent.name, "support_sets": cell["support_sets"], "file": path,
                 "count": writer.count, "tasks": len(writer.tasks),
                 "tasks_with_all_draws": sum(len(s) == cell["support_sets"] for s in writer.tasks.values()),
                 "over_budget": writer.over_budget, "full_context_tasks": len(cut) if variant != "64k" else 0,
                 "input_manifest_ids": inputs, "sha256": _sha256(out / path)}
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")
        records.append(audit)
    print(f"complete {cell['suite']} {cell['task_type']} k{cell['k']}: "
          + ", ".join(f"{a['variant']} {a['count']}" for a in records), flush=True)
    return records


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def card(cells: list[dict]) -> str:
    """Return the dataset card of the release."""
    order = [config_name(s, t, v) for v in ("64k", "full", "llama128k") for t in ("classification", "regression") for s in SUITES]
    configs = [name for name in order if any(cell["config"] == name for cell in cells)]
    metadata = "---\nconfigs:\n" + "".join(
        f"- config_name: {name}\n  data_files:\n  - split: test\n    path: data/{name}/*.parquet\n" for name in configs)
    metadata += "- config_name: cards\n  data_files:\n  - split: test\n    path: cards/*.parquet\n---\n"
    by = {(cell["config"], cell["k"]): cell for cell in cells}
    header = "| Config | " + " | ".join(f"k={k}" for k in FULL_SHOTS) + " |\n|---|" + "---|" * len(FULL_SHOTS) + "\n"
    table = header + "".join(
        f"| `{name}` | " + " | ".join(
            f"{by[name, k]['count']:,} ({by[name, k]['tasks']})" if (name, k) in by else "" for k in FULL_SHOTS) + " |\n"
        for name in configs)
    return (metadata + "\n# TabGym few-shot evaluation episodes with shared support sets\n\n"
        "Frozen few-shot evaluation problems from BeyondArena, STRABLE and MulTaBench. Each task has a small number of "
        "support draws, and every query row of the task is paired with each draw. The problems of one draw share "
        "their prompt prefix (the labeled rows), so a scorer with a prefix cache computes that prefix one time. "
        "A task has 8 support draws at support sizes 4, 8, 16 and 32, 4 draws at 64 and 128, and 2 draws at 256. "
        "Support rows come only from the train partition of a task, and query rows only from its test partition.\n\n"
        "The prompts use the template `tabgym-natural-v2` and the real name of the target column in the task line. "
        "The prompt budget is counted with the `Qwen/Qwen3.5-9B` tokenizer. If the labeled rows do not fit the budget, "
        "the prompt holds fewer rows than `requested_k`; `realized_k` gives the number.\n\n"
        "## Versions\n\n"
        "Each suite has three versions with the same problems.\n\n"
        "| Version | Config suffix | Budget | Support sizes |\n|---|---|---|---|\n"
        "| 64k | none | 65,536 tokens | 4 to 128 |\n"
        "| Full context | `-full` | 262,000 tokens | 4 to 256 |\n"
        "| Llama 128k | `-llama128k` | the problems of `-full` that fit 131,072 Llama 3.1 tokens | 4 to 256 |\n\n"
        "A full-context problem is the same problem as its 64k twin, with the same `episode_id`. Where the 64k budget "
        "did not drop a labeled row, the two prompts are identical. Where it did, the full-context prompt holds more "
        "rows. At k=256 there is no 64k version, and the 262,000-token budget still drops rows on the widest tables. "
        f"The Llama 128k version keeps a problem if its prompt and answer take at most {LLAMA_CONTEXT - LLAMA_MARGIN:,} "
        f"tokens of the `{LLAMA_MODEL}` tokenizer, which leaves {LLAMA_MARGIN} tokens for a chat template. A task can "
        "then have fewer support draws than the other versions; with one draw it has no cross-draw ROC AUC.\n\n"
        "## Configs\n\n"
        "A config without `-regression` holds the classification tasks of a suite. For MulTaBench it holds the native "
        "classification tasks and the regression tables cut into four quantile bins. A `-regression` config holds the "
        "regression tasks. A regression answer is the two-digit index of one of 100 sinh-spaced bins of the target, "
        "after the target is centred on the median of the support targets and divided by their scale (`bins100`).\n\n"
        "Each cell gives the number of problems and, in brackets, the number of tasks.\n\n"
        + table + "\n"
        "## Fields\n\n"
        "- `prompt`: the rendered prompt. It ends at `Answer:` for the query row.\n"
        "- `completion`: the target answer, with its leading space. `gold_answer` is the same text without the space.\n"
        "- `answer_choices`, `label_to_answer` (classification): the candidate answers of the problem. The class "
        "letters are permuted in each problem; score the choices and use `label_to_answer` to get class probabilities.\n"
        "- `answer_transform`, `query_target` (regression): `bins100` and the target value as a string. To decode a "
        "bin index, map it to the centre of its bin, then undo the median and the scale of the support targets "
        "(`regression_fallback` and `regression_scale` in `source_episode_json`).\n"
        "- `support_set`: the index of the support draw inside its task. `support_set_id` identifies the draw.\n"
        "- `prompt_token_count`: Qwen3.5-9B tokens of the prompt. The prompt is fitted to the budget with the word "
        "`target` in the task line, and the real target name is written after the fit, so a prompt can be up to 20 "
        "tokens over its budget.\n"
        "- `exceeds_budget`: true if the query row alone is longer than the budget. Such a prompt has no labeled row "
        "and is longer than the budget.\n"
        "- `task_id`, `dataset`, `fold`, `problem_type`, `requested_k`, `realized_k`, `prompt_token_count` (Qwen3.5 tokens), "
        "`dropped_support_rows`.\n"
        "- `source_episode_json`: the structured problem (row ids, feature ids, targets, seed).\n\n"
        "## Scoring\n\n"
        "All suites use the BeyondArena protocol: ROC AUC for binary tasks, log loss for multiclass tasks and "
        "normalized RMSE for regression tasks. Compute the metric for each task, then compare models. For ROC AUC, count "
        "only the pairs of rows that come from different support draws: two rows of one draw share a context and rank "
        "higher than two rows with independent contexts.\n\n"
        "## Load\n\n"
        "```python\nfrom datasets import load_dataset\n"
        "episodes = load_dataset(\"anonymous-org/few_shot_tabular_benchmarks\", \"strable-full\", split=\"test\")\n"
        "k256 = episodes.filter(lambda row: row[\"requested_k\"] == 256)\n```\n\n"
        "`release.json` records the input manifests and the checksum of each file.\n\n"
        "Source suites: https://huggingface.co/datasets/TabArena/BeyondArena, "
        "https://huggingface.co/datasets/inria-soda/STRABLE-benchmark, https://github.com/alanarazi7/MulTaBench.\n\n"
        + CARDS_README
        + "\nThe schema cards of the T4 training tables are in `anonymous-org/t4_training_corpora` (config `t4-cards`).\n")


def all_cells(artifact_root: Path) -> list[dict]:
    return shared_cells(artifact_root) + full_cells()


def prepare(output: str, artifact_root: str, repo_root: str, workers: int = 8) -> list[dict]:
    """Export each cell and write `release.json` and the card."""
    from concurrent.futures import ProcessPoolExecutor

    cells = all_cells(Path(artifact_root).expanduser())
    missing = [d for cell in cells for d in [cell["base"], *cell["parts"]] if d and not (Path(d) / "manifest.json").is_file()]
    if missing:
        raise FileNotFoundError("renders are missing:\n" + "\n".join(missing))
    # The largest cells first, so the long ones do not start last.
    cells.sort(key=lambda c: -sum(_size(d) for d in [c["base"], *c["parts"]] if d))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits = [a for result in pool.map(export_cell, cells, [output] * len(cells), [repo_root] * len(cells)) for a in result]
    out = Path(output)
    (out / "release.json").write_text(json.dumps({"format_version": FORMAT_VERSION, "cells": audits}, indent=2) + "\n")
    (out / "README.md").write_text(card(audits))
    return audits


def _size(directory: str) -> int:
    return sum(p.stat().st_size for p in Path(directory).glob("rendered-*.jsonl"))


def validate(output: str) -> dict:
    """Check each file against `release.json`: checksum, counts, unique ids, draws and the budget of each version."""
    import pyarrow.parquet as pq

    root = Path(output)
    release = json.loads((root / "release.json").read_text())
    expected = {(config_name(s, t), k) for s in SUITES for t in ("classification", "regression") for k in SHOTS}
    expected |= {(config_name(s, t, v), k) for s in SUITES for t in ("classification", "regression")
                 for v in ("full", "llama128k") for k in FULL_SHOTS}
    if {(c["config"], c["k"]) for c in release["cells"]} != expected:
        raise ValueError("release cell coverage mismatch")
    ids: dict[tuple, set] = {}
    total = 0
    for cell in release["cells"]:
        file = root / cell["file"]
        if _sha256(file) != cell["sha256"]:
            raise ValueError(f"checksum mismatch: {file}")
        table = pq.read_table(file, columns=["episode_id", "task_id", "requested_k", "realized_k", "support_set",
                                             "prompt_token_count", "exceeds_budget", "completion", "gold_answer",
                                             "answer_choices"])
        if len(table) != cell["count"]:
            raise ValueError(f"count mismatch: {file}")
        episode_ids = table.column("episode_id").to_pylist()
        if len(set(episode_ids)) != len(episode_ids):
            raise ValueError(f"duplicate episode: {file}")
        ids[cell["variant"], cell["suite"], cell["task_type"], cell["k"]] = set(episode_ids)
        budget = BUDGETS.get(cell["variant"], BUDGETS["full"])
        for row in table.to_pylist():
            if (row["requested_k"] != cell["k"] or not 0 <= row["realized_k"] <= cell["k"]
                    or row["support_set"] >= cell["support_sets"]
                    or (row["prompt_token_count"] > budget + NAME_SLACK and not row["exceeds_budget"])
                    or row["completion"].strip() != row["gold_answer"]
                    or (cell["task_type"] == "classification" and row["gold_answer"] not in row["answer_choices"])):
                raise ValueError(f"invalid record {row['episode_id']} in {file}")
        total += len(table)
    for (variant, suite, task_type, k), found in ids.items():
        if variant == "full" and k in SHOTS and found != ids["64k", suite, task_type, k]:
            raise ValueError(f"full and 64k episodes differ: {suite} {task_type} k{k}")
        if variant == "llama128k" and not found <= ids["full", suite, task_type, k]:
            raise ValueError(f"llama128k has episodes outside full: {suite} {task_type} k{k}")
    result = {"validated_cells": len(release["cells"]), "validated_episodes": total}
    (root / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def publish(output: str, repo_id: str) -> str:
    """Replace the episode files of the private repository with this release, in one commit."""
    from huggingface_hub import HfApi

    root = Path(output)
    validate(output)
    api = HfApi()
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError(f"{repo_id} is public; this command uploads only to a private repository")
    commit = api.upload_folder(
        repo_id=repo_id, repo_type="dataset", folder_path=root,
        allow_patterns=["README.md", "release.json", "validation.json", "data/**/*.parquet", "data/**/*.json"],
        delete_patterns=["data/**"],
        commit_message="Shared-support episodes: 64k, full context to k=256, and Llama 128k (classification and bins100 regression)")
    return commit.oid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "validate", "publish"):
        command = sub.add_parser(name)
        command.add_argument("--output", required=True)
        if name == "prepare":
            command.add_argument("--artifact-root", default=os.environ.get("TABGYM_ARTIFACT_ROOT", "~/tabgym-artifacts"))
            command.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
            command.add_argument("--workers", type=int, default=8)
        if name == "publish":
            command.add_argument("--repo-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(f"{len(prepare(args.output, args.artifact_root, args.repo_root, args.workers))} files")
    elif args.command == "validate":
        print(validate(args.output))
    else:
        print(publish(args.output, args.repo_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
