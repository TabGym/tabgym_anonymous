"""Write the full-context (262,000-token) renders of the shared-support benchmark.

The full-context set keeps the episodes of the 64k shared-support grid (8 draws
up to k=32, 4 draws at k=64 and k=128). A task whose 64k prompts dropped a
support row, or whose query row alone is over the 64k budget, gets the same
episodes rendered with a budget of 262,000 tokens. Every other task keeps its
64k episodes: a larger budget renders them the same. Regression is in bins100.
At k=256 there is no 64k render, so every task is rendered at 262,000 tokens
with 2 draws (the draws of the full-context k=256 cells).

    python tools/full_context_renders.py scan [--workers 36]
    python tools/full_context_renders.py write
    python tools/full_context_renders.py pending
    python tools/full_context_renders.py rest [--suite S] [--k K]

`scan` writes `full-context/scan.json` in the artifact root: the cut tasks of
each 64k cell. `write` writes the splits and the render configs
(`configs/benchmark/full_context/`) of those tasks and of the k=256 regression
tasks, in parts of 8 or 16 tasks, because one render is one process.
`pending` prints the part configs whose render does not exist yet. `rest`
writes the shared-support bins100 regression render of the tasks that the 64k
budget did not cut, with the draws of FINAL_SETS, so that a full-context
evaluation scores each task one time.
"""

from __future__ import annotations

from tabgym.core.artifacts import open_shard_text

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tabgym.data.hf_shared_release import SHOTS, SUITES, support_sets  # noqa: E402
from tabgym.core.manifests import TableSplitManifest  # noqa: E402
from tabgym.core.paths import resolve_artifact_path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs" / "benchmark"
FULL_BUDGET = 262000
#: The tokenizer that counts the full-context budget: the one that Qwen3.5 models score with.
BUDGET_TOKENIZER = "Qwen/Qwen3.5-9B"
BUDGET_TOKENIZER_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
K256_SETS = 2
#: Tasks per render part. A render is one process, so parts run in parallel.
PART_TASKS = 8
K256_PART_TASKS = 16
PART_CONFIGS = CONFIGS / "full_context"
_PREFIX = {
    ("beyondarena", "classification"): "beyondarena_shared{sets}_real_target_budget64k_k{k}",
    ("strable", "classification"): "strable_shared{sets}_real_target_v2_budget64k_k{k}",
    ("multabench", "classification"): "multabench_full_shared{sets}_real_target_budget64k_k{k}",
    ("beyondarena", "regression"): "beyondarena_5digit_qwen35_shared{sets}_real_target_budget64k_k{k}",
    ("strable", "regression"): "strable_5digit_qwen35_shared{sets}_real_target_v2_budget64k_k{k}",
    ("multabench", "regression"): "multabench_5digit_qwen35_shared{sets}_real_target_budget64k_k{k}",
}
_K256_CLS = {
    "beyondarena": "beyondarena_shared2_real_target_budget256k_k256_cls",
    "strable": "strable_shared2_real_target_v2_budget256k_k256_cls",
    "multabench": "multabench_full_shared2_real_target_budget256k_k256_cls",
}


def scan_root() -> Path:
    return Path(resolve_artifact_path("${TABGYM_ARTIFACT_ROOT}/full-context"))


def config_64k(suite: str, task_type: str, k: int) -> Path:
    return CONFIGS / (_PREFIX[suite, task_type].format(sets=support_sets(k), k=k) + ".json")


def full_name(name_64k: str, task_type: str) -> str:
    """Return the config name of the 262,000-token render of the cut tasks of a 64k config."""
    name = name_64k.replace("budget64k", "budget256k_full")
    return name.replace("5digit_qwen35_", "5digit_qwen35_bins100_") if task_type == "regression" else name


def full_dir(rendered_64k: str, task_type: str) -> str:
    """Return the rendered directory of the 262,000-token render of a 64k rendered directory."""
    path = rendered_64k.replace("-budget64k/", "-budget256k-full/")
    return path.replace("-5digit-qwen35/rendered", "-5digit-qwen35-bins100/rendered") if task_type == "regression" else path


def cut_tasks(rendered: str, task_type: str) -> dict:
    """Return the tasks of one task type of a render that dropped a support row or are over the budget, with counts."""
    manifest = json.loads((Path(rendered) / "manifest.json").read_text())
    cut, over, episodes = set(), set(), 0
    for shard in manifest["shards"]:
        with open_shard_text(Path(rendered) / shard["relative_path"]) as handle:
            for line in handle:
                record = json.loads(line)
                if record["source_episode"]["task_type"] != task_type:
                    continue
                table = record["source_episode"]["table_id"]
                episodes += 1
                if record["dropped_support_row_ids"]:
                    cut.add(table)
                if record["exceeds_budget"]:
                    over.add(table)
    return {"episodes": episodes, "cut": sorted(cut | over), "over_budget": sorted(over)}


def _scan_one(item: tuple[str, str, int]) -> dict:
    suite, task_type, k = item
    config = json.loads(config_64k(suite, task_type, k).read_text())
    rendered = resolve_artifact_path(config["rendered_output_dir"])
    if task_type == "regression":
        rendered = rendered.replace("-5digit-qwen35/rendered", "-5digit-qwen35-bins100/rendered")
    result = cut_tasks(rendered, task_type)
    print(f"{suite} {task_type} k{k}: {len(result['cut'])} cut tasks", flush=True)
    return {"suite": suite, "task_type": task_type, "k": k, "rendered": rendered, **result}


def scan(workers: int) -> list[dict]:
    items = [(s, t, k) for s in SUITES for t in ("classification", "regression") for k in SHOTS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cells = list(pool.map(_scan_one, items))
    scan_root().mkdir(parents=True, exist_ok=True)
    (scan_root() / "scan.json").write_text(json.dumps(cells, indent=1) + "\n")
    return cells


def _subset_split(base_path: str, tables: list[str], out_path: Path, version: str) -> str:
    base = TableSplitManifest.from_dict(json.loads(Path(resolve_artifact_path(base_path)).read_text()))
    wanted = set(tables)
    records = [record for record in base.records if record.table_id in wanted]
    if {record.table_id for record in records} != wanted:
        raise ValueError(f"{base_path} lacks {sorted(wanted - {r.table_id for r in records})}")
    split = TableSplitManifest.build(records, seed=base.seed, generation_version=version)
    if out_path.exists():
        old = TableSplitManifest.from_dict(json.loads(out_path.read_text()))
        if {r.table_id for r in old.records} != wanted:
            raise ValueError(f"{out_path} exists with another task set")
        return old.manifest_id
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split.to_dict(), indent=2))
    return split.manifest_id


def _portable(path: str) -> str:
    root = resolve_artifact_path("${TABGYM_ARTIFACT_ROOT}")
    return path.replace(root, "${TABGYM_ARTIFACT_ROOT}", 1)


def _write_config(path: Path, config: dict) -> Path:
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[key] != config[key] for key in ("split_manifest_path", "evaluation_sampling", "rendering")):
            raise ValueError(f"{path} exists with another split, sampling or rendering")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def _parts(tables: list[str], size: int) -> list[list[str]]:
    return [tables[i:i + size] for i in range(0, len(tables), size)]


def _write_parts(name: str, config: dict, tables: list[str], base_split: str, split_dir: Path,
                 rendered: str, size: int) -> list[Path]:
    """Write one split and one render config for each part of `size` tasks."""
    paths = []
    for index, part in enumerate(_parts(sorted(tables), size)):
        part_dir = split_dir.parent / f"{split_dir.name}-p{index:02d}"
        _subset_split(base_split, part, part_dir / "split.json", f"{split_dir.parent.name}-{part_dir.name}-v1")
        out = Path(rendered).parent.with_name(f"{Path(rendered).parent.name}-p{index:02d}")
        part_config = json.loads(json.dumps(config))
        part_config["split_manifest_path"] = _portable(str(part_dir / "split.json"))
        part_config["source_output_dir"] = _portable(str(out / "source"))
        part_config["rendered_output_dir"] = _portable(str(out / "rendered"))
        paths.append(_write_config(PART_CONFIGS / f"{name}_p{index:02d}.json", part_config))
    return paths


def write() -> list[Path]:
    cells = json.loads((scan_root() / "scan.json").read_text())
    written = []
    for cell in cells:
        if not cell["cut"]:
            continue
        suite, task_type, k = cell["suite"], cell["task_type"], cell["k"]
        base_path = config_64k(suite, task_type, k)
        config = json.loads(base_path.read_text())
        kind = "cls" if task_type == "classification" else "reg"
        split_dir = Path(resolve_artifact_path(config["split_manifest_path"])).parent / f"k{k}-full-{kind}"
        config["rendering"]["max_prompt_tokens"] = FULL_BUDGET
        # The 64k configs of some suites budget with the Qwen2.5 tokenizer,
        # which counts up to 2.6% fewer tokens than Qwen3.5 on numeric tables.
        # At 262,000 tokens that puts prompts over the 262,144 positions of
        # Qwen3.5, so the full-context parts always budget with Qwen3.5.
        config["rendering"]["budget_tokenizer_name"] = BUDGET_TOKENIZER
        config["rendering"]["budget_tokenizer_revision"] = BUDGET_TOKENIZER_REVISION
        if task_type == "regression":
            config["rendering"]["target_transform"] = "bins100"
        rendered = full_dir(resolve_artifact_path(config["rendered_output_dir"]), task_type)
        written += _write_parts(full_name(base_path.stem, task_type), config, cell["cut"], config["split_manifest_path"],
                                split_dir, rendered, PART_TASKS)
    for suite in SUITES:
        written += _write_k256_regression(suite)
    return written


def _k256_regression_name(suite: str) -> str:
    name = config_64k(suite, "regression", 32).stem.replace("shared8", f"shared{K256_SETS}")
    return name.replace("5digit_qwen35_", "5digit_qwen35_bins100_").replace("budget64k_k32", "budget256k_k256_reg")


def _write_k256_regression(suite: str) -> list[Path]:
    template = json.loads(config_64k(suite, "regression", 32).read_text())
    core = Path(resolve_artifact_path(template["split_manifest_path"])).parent
    full = json.loads((core / "k256" / "split.json").read_text())
    tables = [r["table_id"] for r in full["records"]
              if r["task_type"] == "regression" and r.get("split") == "evaluation" and not r.get("exclusion_reason")]
    root = Path(resolve_artifact_path(template["rendered_output_dir"])).parents[1].name
    root = root.replace("shared8", f"shared{K256_SETS}").replace("-budget64k", "-budget256k")
    out = Path(resolve_artifact_path("${TABGYM_ARTIFACT_ROOT}")) / root / "k256-reg-bins100" / "rendered"
    template["evaluation_sampling"]["support_size"] = 256
    template["evaluation_sampling"]["shared_support_sets"] = K256_SETS
    template["rendering"]["max_prompt_tokens"] = FULL_BUDGET
    template["rendering"]["target_transform"] = "bins100"
    return _write_parts(_k256_regression_name(suite), template, tables, str(core / "k256" / "split.json"),
                        core / "k256-reg", str(out), K256_PART_TASKS)


def _part_dirs(name: str) -> list[str]:
    paths = sorted(PART_CONFIGS.glob(f"{name}_p[0-9][0-9].json"))
    if not paths:
        raise FileNotFoundError(f"no part configs for {name}")
    configs = [json.loads(p.read_text()) for p in paths]
    for path, config in zip(paths, configs):
        if config["rendering"].get("budget_tokenizer_name") != BUDGET_TOKENIZER:
            raise ValueError(f"{path.name}: the full-context budget must use {BUDGET_TOKENIZER}")
    return [resolve_artifact_path(config["rendered_output_dir"]) for config in configs]


def full_cells() -> list[dict]:
    """Return each cell of the full-context set.

    `base` is the 64k render, or None at k=256. `parts` are the 262,000-token renders: of the
    cut tasks of `base`, or of every task at k=256.
    """
    cells = json.loads((scan_root() / "scan.json").read_text())
    out = []
    for cell in cells:
        parts = []
        if cell["cut"]:
            parts = _part_dirs(full_name(config_64k(cell["suite"], cell["task_type"], cell["k"]).stem, cell["task_type"]))
        out.append({"suite": cell["suite"], "task_type": cell["task_type"], "k": cell["k"],
                    "support_sets": support_sets(cell["k"]), "base": cell["rendered"], "cut": cell["cut"],
                    "parts": parts})
    for suite in SUITES:
        cls = json.loads((CONFIGS / f"{_K256_CLS[suite]}.json").read_text())
        out.append({"suite": suite, "task_type": "classification", "k": 256, "support_sets": K256_SETS, "base": None,
                    "cut": [], "parts": [resolve_artifact_path(cls["rendered_output_dir"])]})
        out.append({"suite": suite, "task_type": "regression", "k": 256, "support_sets": K256_SETS, "base": None,
                    "cut": [], "parts": _part_dirs(_k256_regression_name(suite))})
    return out


def pending() -> list[Path]:
    missing = []
    for path in sorted(PART_CONFIGS.glob("*.json")):
        config = json.loads(path.read_text())
        if not (Path(resolve_artifact_path(config["rendered_output_dir"])) / "manifest.json").exists():
            missing.append(path)
    return missing


#: Support draws of the full-context evaluation of a final checkpoint (user, 2026-11-28):
#: half of the draws of the 64k shared-support grid.
FINAL_SETS = {4: 4, 8: 4, 16: 4, 32: 4, 64: 2, 128: 2}


def rest_config(suite: str, k: int) -> Path:
    """Return the config of the shared-support rest render of a suite and k (bins100 regression)."""
    stem = config_64k(suite, "regression", k).stem.replace("5digit_qwen35_", "5digit_qwen35_bins100_")
    stem = stem.replace(f"shared{support_sets(k)}", f"shared{FINAL_SETS[k]}")
    return CONFIGS / (stem.replace("_budget64k_k", "_budget64k_rest_k") + ".json")


def rest(suite: str, k: int) -> Path:
    """Write the shared-support rest render of one suite and k. Return its config.

    A full-context evaluation scores each task one time, on the shared-support
    protocol with FINAL_SETS[k] draws. A task that the 64k budget cut (`scan`)
    gets its 262,000-token part. Every other regression task gets this render:
    the first FINAL_SETS[k] draws of the 64k bins100 shared-support render,
    without the cut tasks and without the classification tasks. The episodes,
    the prompts and the episode ids are those of the 64k render.
    """
    from tabgym.core.artifacts import load_typed_json, write_json_atomic
    from tabgym.data.materialize import materialize_source_episodes
    from tabgym.data.pipeline import MaterializationJobConfig
    from tabgym.core.ids import stable_seed
    from tabgym.post_training.materialize import (
        iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
    )

    cells = json.loads((scan_root() / "scan.json").read_text())
    cut = {table for cell in cells if cell["suite"] == suite and cell["k"] == k for table in cell["cut"]}
    config = json.loads(config_64k(suite, "regression", k).read_text())
    bins_dir = Path(full_dir(resolve_artifact_path(config["rendered_output_dir"]), "regression").replace(
        "-budget256k-full/", "-budget64k/"))
    sets = FINAL_SETS[k]
    sampling = config["evaluation_sampling"]
    sampling["shared_support_sets"] = sets
    config["rendering"]["target_transform"] = "bins100"
    root = bins_dir.parents[1]
    out = root.with_name(root.name.replace(f"-shared{support_sets(k)}-", f"-shared{sets}-")) / f"{bins_dir.parent.name}-rest"
    config["source_output_dir"] = _portable(str(out / "source"))
    config["rendered_output_dir"] = _portable(str(out / "rendered"))
    path = _write_config(rest_config(suite, k), config)
    if (out / "rendered" / "manifest.json").exists():
        return path
    target = MaterializationJobConfig.from_json(path)
    manifest = load_rendered_manifest(bins_dir)
    if manifest.rendering_contract_id != target.rendering.contract_id:
        raise ValueError(f"{bins_dir} has contract {manifest.rendering_contract_id}, not {target.rendering.contract_id}")
    seeds: dict[str, set[int]] = {}

    def kept(episode) -> bool:
        if episode.task_type != "regression" or episode.table_id in cut:
            return False
        if episode.table_id not in seeds:
            seeds[episode.table_id] = {stable_seed(sampling["global_seed"], episode.table_id, s) for s in range(sets)}
        return episode.episode_seed in seeds[episode.table_id]

    # Each rendered record holds its source episode, so the 64k render alone gives the kept episodes.
    examples = [r for r in iter_rendered_examples(bins_dir, manifest) if kept(r.source_episode)]
    split = load_typed_json(target.split_manifest_path, TableSplitManifest.from_dict)
    source = materialize_source_episodes(
        [r.source_episode for r in examples], target.source_output_dir, split_manifest_id=split.manifest_id,
        episode_config_id=target.evaluation_sampling.config_id, shard_size=target.shard_size,
    )
    rendered = materialize_rendered_examples(
        examples, target.rendered_output_dir, source_episode_manifest_id=source.manifest_id,
        rendering_contract_id=target.rendering.contract_id, shard_size=target.shard_size,
    )
    write_json_atomic(out / "rest.json", {
        "source_rendered_dir": _portable(str(bins_dir)), "rendered_manifest_id": manifest.manifest_id,
        "source_episode_manifest_id": manifest.source_episode_manifest_id, "left_out_tables": sorted(cut),
        "shared_support_sets": sets, "task_type": "regression",
    })
    print(f"{suite} k{k}: kept {len(examples)} regression episodes ({sets} draws), left out {len(cut)} cut tasks "
          f"-> {rendered.manifest_id}", flush=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("scan", "write", "pending", "rest"))
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--suite", choices=SUITES, help="rest: one suite (default: all)")
    parser.add_argument("--k", type=int, help="rest: one support size (default: all)")
    args = parser.parse_args()
    if args.command == "rest":
        for suite in [args.suite] if args.suite else SUITES:
            for k in [args.k] if args.k else SHOTS:
                print(rest(suite, k).relative_to(REPO), flush=True)
        return 0
    if args.command == "scan":
        for cell in scan(args.workers):
            print(cell["suite"], cell["task_type"], cell["k"], len(cell["cut"]), "cut of", cell["episodes"], "episodes")
    elif args.command == "write":
        for path in write():
            print(path.relative_to(REPO))
    else:
        for path in pending():
            print(path.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
