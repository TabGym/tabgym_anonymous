#!/usr/bin/env python
"""Original-test-frequency sensitivity of multiclass log loss, without inference.

First reconstruct original test class counts from pinned local source tables,
checking the reconstructed test-pool labels against every packaged task. Counts
from a capped pool must never be used as original population frequencies.

    .venv/bin/python tools/class_frequency_robustness.py counts --output DIR

The score subcommand reads a JSON specification with a list of ``cells``. Each
cell has ``suite``, ``model``, ``k`` and ``paths`` (complete saved prediction
files; JSON episode outputs or native prediction shards). It writes scores per
task and class frequencies, and contrasts on common tasks for every model pair.
Files may hold more tasks than the count index; binary and regression tasks are
ignored. ``evaluation.json`` must report completion for a native prediction
shard. Episode files must declare all predictions completed without errors.

    .venv/bin/python tools/class_frequency_robustness.py score --counts DIR/test-class-counts.json \
        --spec SPEC.json --output DIR

The labeled rows and prediction probabilities are never altered. Queries are
scored individually across support draws; their probabilities are not averaged.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from tabgym.core.artifacts import open_shard_text, write_json_atomic
from tabgym.benchmark.class_frequency import frequency_log_loss
from tabgym.core.paths import artifact_root, resolve_artifact_path


def source_test_labels(suite, manifest, entry, cache):
    """Original test labels and their positions, with pinned source provenance."""
    from tabgym.data import beyondarena_corpus as B, strable_corpus as S, multabench_corpus as M

    dataset = entry["dataset"]
    if suite == "beyondarena":
        if "beyondarena-meta" not in cache:
            cache["beyondarena-meta"] = B.load_reference()[0]
        meta = cache["beyondarena-meta"]
        rows = meta[meta.dataset_name == dataset]
        first = rows.iloc[0]
        if (suite, dataset) not in cache:
            from huggingface_hub import constants

            snapshot = Path(constants.HF_HUB_CACHE) / "datasets--TabArena--BeyondArena" / "snapshots" / manifest["repo_sha"]
            uri = str(first.data_foundry_uri)
            files = list((snapshot / uri).glob("*"))
            parquet = next(p for p in files if "dataset.parquet" in p.name)
            experiment_path = next(p for p in files if "experiment_metadata" in p.name)
            target = str(first.target_name)
            frame = pd.read_parquet(parquet, columns=[target])
            frame["__dummy_feature__"] = 0
            cache[suite, dataset] = frame, target, json.loads(experiment_path.read_text()), str(parquet)
        frame, target, experiment, path = cache[suite, dataset]
        repeat, fold = B.split_position(int(entry["split"]), B.fold_count(rows))
        indices = np.array(experiment["splits"][str(repeat)][str(fold)][1])
    elif suite == "strable":
        if (suite, dataset) not in cache:
            from huggingface_hub import hf_hub_download

            revision = manifest["repo_sha"]
            path = hf_hub_download(S.REPO, f"{dataset}/data.parquet", repo_type="dataset", revision=revision,
                                   local_files_only=True)
            config_path = hf_hub_download(S.REPO, f"{dataset}/config.json", repo_type="dataset", revision=revision,
                                          local_files_only=True)
            target = str(json.loads(Path(config_path).read_text())["target_name"])
            frame = pd.read_parquet(path, columns=[target])
            frame["__dummy_feature__"] = 0
            cache[suite, dataset] = frame, target, None, str(path)
        frame, target, _, path = cache[suite, dataset]
        _, indices = S.fold_positions(frame, target, entry["problem_type"], int(entry["fold"]))
    elif suite == "multabench":
        if (suite, dataset) not in cache:
            import kagglehub

            path = Path(kagglehub.config.get_cache_folder()) / "datasets" / M.KAGGLE_OWNER / entry["slug"] / "versions" / str(entry["kaggle_version"])
            # Do not fetch a newer version or reconstruct from a different file.
            target = str(M.load_reference().set_index("slug").loc[entry["slug"], "target"])
            frame = pd.read_csv(path / "data.csv", usecols=[target])
            frame["__dummy_feature__"] = 0
            cache[suite, dataset] = frame, target, None, str(path / "data.csv")
        frame, target, _, path = cache[suite, dataset]
        _, indices = M.fold_positions(frame, target, True, int(entry["fold"]))
    else:
        raise ValueError(suite)
    if len(indices) != int(entry["test_split_rows"]):
        raise ValueError(f"{entry['table_id']}: reconstructed test-split size differs")
    pool_indices = B.stratified_positions(
        frame, indices, target, "classification", int(manifest["test_pool_cap"]),
        int(manifest["seed"]) + int(entry.get("split", entry.get("fold"))) + 1,
        int(manifest.get("test_class_floor", 0)),
    )
    original = frame.iloc[indices][target]
    pooled = frame.iloc[pool_indices][target]
    if suite == "multabench":
        from tabgym.data.label_corrections import corrected

        family = entry["source_family_id"]
        original = original.map(lambda value: corrected(family, value))
        pooled = pooled.map(lambda value: corrected(family, value))
    return original, pooled, path, indices


def clean_labels(values):
    return values[values.notna() & values.astype(str).str.strip().ne("")].astype(str)


def build_counts(args):
    cache, records = {}, {}
    roots = args.corpus or [artifact_root() / name for name in ("beyondarena-core", "strable-core", "multabench-full")]
    for root in roots:
        manifest = json.loads((root / "manifest.json").read_text())
        suite = manifest["suite"]
        for entry in manifest["tables"]:
            if entry["task_type"] != "classification" or int(entry.get("n_classes") or 0) <= 2 or entry.get("binning"):
                continue
            original, pooled, path, indices = source_test_labels(suite, manifest, entry, cache)
            frame = pd.read_parquet(root / entry["path"], columns=["target", "__role__"])
            stored = frame.loc[frame["__role__"].eq("test"), "target"]
            if clean_labels(pooled).tolist() != clean_labels(stored).tolist():
                raise ValueError(f"{entry['table_id']}: reconstructed test-pool labels differ from packaged task")
            labels = clean_labels(original)
            counts = {str(label): int(count) for label, count in labels.value_counts().items()}
            table = entry["table_id"]
            records[table] = {
                "suite": suite, "dataset": dataset_group(entry), "test_class_counts": counts,
                "test_split_rows": len(original), "valid_test_rows": len(labels),
                "test_pool_verified": True, "source_file": path,
                "source_revision": manifest.get("repo_sha", entry.get("kaggle_version")),
                "test_positions_sha256": sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
                "test_labels_sha256": sha256(json.dumps(labels.tolist(), ensure_ascii=False).encode()).hexdigest(),
            }
            print(f"{table}: {counts}", flush=True)
        cache.clear()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output / "test-class-counts.json", {"format_version": "original-test-class-counts-v1", "tables": records})
    print(f"Verified original counts for {len(records)} multiclass tasks", flush=True)


def dataset_group(entry):
    return entry["source_family_id"]


def read_predictions(path):
    """Only complete prediction artifacts, normalized to original class labels."""
    if path.name.endswith((".jsonl", ".jsonl.zst")):
        parent = path.parent.parent
        evaluation_path = parent / "evaluation.json"
        evaluation = json.loads(evaluation_path.read_text())
        if evaluation.get("status") != "complete":
            raise ValueError(f"incomplete evaluation: {parent}")
        with open_shard_text(path) as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != evaluation.get("prediction_count"):
            raise ValueError(f"incomplete native prediction shard: {path}")
    else:
        payload = json.loads(path.read_text())
        rows = payload.get("predictions", [])
        if len(rows) != payload.get("episode_count") or payload.get("succeeded") != len(rows):
            raise ValueError(f"incomplete or error-bearing predictions: {path}")
    for row in rows:
        if "error" in row:
            raise ValueError(f"prediction error in {path}")
        if row.get("task_type") != "classification":
            continue
        if "probabilities_by_label" not in row:
            row = {**row, "probabilities_by_label": row["probabilities"], "gold_label": row["gold"]}
        yield row


def score(args):
    counts = json.loads(args.counts.read_text())["tables"]
    spec = json.loads(args.spec.read_text())
    from tools.export_model_explorer import dataset_key, memorized_datasets

    known = {key for keys in memorized_datasets().values() for key in keys}
    output, audit = [], []
    for cell in spec["cells"]:
        by_table = defaultdict(dict)
        for raw_path in cell["paths"]:
            path = Path(resolve_artifact_path(raw_path))
            for row in read_predictions(path):
                table = row["table_id"]
                if table not in counts:
                    continue
                episode = row["episode_id"]
                if episode in by_table[table]:
                    raise ValueError(f"overlapping predictions for {table}: {episode}")
                by_table[table][episode] = row
            audit.append({**{key: cell[key] for key in ("suite", "model", "k")}, "path": str(path),
                          "size": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()})
        for table, by_episode in sorted(by_table.items()):
            population = counts[table]
            if population["suite"] != cell["suite"]:
                raise ValueError(f"source benchmark mismatch: {table}")
            rows = list(by_episode.values())
            # Reject a partial task even if all classes happen to be represented.
            # New native files carry query ids; repeated draws must score the
            # same query panel, and each query must have the same draw count.
            query_counts = None
            if all(row.get("query_row_id") is not None for row in rows):
                from collections import Counter

                query_counts = Counter(str(row["query_row_id"]) for row in rows)
                if len(set(query_counts.values())) != 1:
                    raise ValueError(f"unequal numbers of support draws per query: {table}")
            metrics = frequency_log_loss(rows, population["test_class_counts"])
            record = {key: cell[key] for key in ("suite", "model", "k")}
            record.update(table=table, dataset=population["dataset"], predictions=len(rows),
                          excluded_memorization=dataset_key(population["dataset"]) in known,
                          queries=None if query_counts is None else len(query_counts), **metrics)
            output.append(record)
        print(f"{cell['suite']} {cell['model']} k={cell['k']}: {len(by_table)} multiclass tasks", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output / "task-scores.json", {"format_version": "class-frequency-log-loss-v1", "tables": output,
                                                        "inputs": audit, "spec": spec})
    frame = pd.DataFrame(output)
    frame.drop(columns=["prediction_class_counts", "test_class_counts"]).to_csv(args.output / "task-scores.csv", index=False)
    contrasts = paired_contrasts(frame[~frame.excluded_memorization], args.replicates)
    contrasts.to_csv(args.output / "contrasts.csv", index=False)
    print(contrasts.to_string(index=False))


def paired_contrasts(frame, replicates):
    """Compare weights on identical task intersections, then average splits."""
    rng, records = np.random.default_rng(0), []
    metrics = ("sampled_log_loss", "original_frequency_log_loss")
    for (suite, k), block in frame.groupby(["suite", "k"]):
        for a, b in itertools.combinations(sorted(block.model.unique()), 2):
            common = block[block.model.isin([a, b])].pivot(index=["dataset", "table"], columns="model", values=list(metrics)).dropna()
            if not len(common):
                continue
            # Share one unit of weight across splits of a dataset.
            datasets = common.groupby(level="dataset").mean()
            indices = rng.integers(len(datasets), size=(replicates, len(datasets)))
            for metric in metrics:
                diff = (datasets[metric][a] - datasets[metric][b]).to_numpy()
                boot = diff[indices].mean(axis=1)
                low, high = np.percentile(boot, [2.5, 97.5])
                records.append({"suite": suite, "k": k, "model_a": a, "model_b": b, "metric": metric,
                                "datasets": len(datasets), "tasks": len(common),
                                "mean_a": datasets[metric][a].mean(), "mean_b": datasets[metric][b].mean(),
                                "a_minus_b": diff.mean(), "lo": low, "hi": high,
                                "task_wins_a": int((common[metric][a] < common[metric][b]).sum()),
                                "task_wins_b": int((common[metric][a] > common[metric][b]).sum()),
                                "replicates": replicates})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    counts = commands.add_parser("counts")
    counts.add_argument("--corpus", type=Path, nargs="+")
    counts.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--counts", type=Path, required=True)
    scoring.add_argument("--spec", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    (build_counts if args.command == "counts" else score)(args)


if __name__ == "__main__":
    main()
