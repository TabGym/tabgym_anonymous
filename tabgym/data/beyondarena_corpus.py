#!/usr/bin/env python
"""Package BeyondArena as a task-level episode corpus, on the benchmark's own terms.

BeyondArena defines a *task* as a `(dataset, split)` pair, not a dataset. The
upstream benchmark's 142 datasets carry predefined splits stored as
`splits[repeat][fold] = [train_idx, test_idx]`, and its recommended protocol --
`core` -- names 507 of those pairs. Our benchmark caps multiclass problems at 10
classes, leaving 139 datasets and 499 core tasks. The upstream task list is
committed and vendored here, then filtered before any dataset is downloaded.

The split is the whole point of the benchmark. Of the eligible datasets, 21 are
split temporally and 16 by group; sampling support rows from anywhere would take
support from after the query (temporal) or from the query's own group (grouped),
which leaks in exactly the direction that makes a method look good. So the
partition is carried through into the corpus: **support may only come from
`train_idx`, queries only from `test_idx`**. That holds for iid tables too,
where it costs nothing, which keeps one code path for all three regimes.

Few-shot episodes need far fewer rows than a full-data fit, so a task stores
pools rather than whole splits: a capped, class-stratified sample of the train
side to draw support from and of the test side to draw queries from. Sampling
preserves original row order, so a temporal task's pools still span its horizon
in sequence. Order inside the support set is not load-bearing -- the episode
sampler shuffles it regardless -- what matters is that support precedes test,
which `train_idx` already guarantees.

Scoring metric travels with the task: BeyondArena scores binary by ROC AUC,
multiclass by log loss, and regression by RMSE, and those are not interchangeable.

`--full-train-sidecar <corpus>` adds, next to a built corpus, the train rows
the full-dataset reference fits on (the split, or its fixed-seed
FULL_TRAIN_MAX_ROWS draw), `tasks/<task_id>.train.parquet` listed in
`full-train.json`; the pools are untouched.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from tabgym.core.artifacts import read_json
from pathlib import Path

REPO = "TabArena/BeyondArena"
REFERENCE = Path(__file__).parent / "reference"

#: Upstream's committed `(dataset, split)` core task list and task metadata.
CORE_TASKS_CSV = REFERENCE / "BeyondArena_core_tasks.csv"
TASKS_METADATA_CSV = REFERENCE / "BeyondArena_tasks_metadata.csv"

#: Support candidates retained per task. A support set is tens of rows; this
#: leaves ample room to draw a class-balanced one at any seed without storing
#: splits that reach 1M rows.
TRAIN_POOL_CAP = 1024

#: Query candidates retained per task. The evaluation sampler takes
#: `queries_per_class` of these per class, so this only has to exceed the query
#: budget, not the test split.
TEST_POOL_CAP = 512

#: BeyondArena's per-problem-type scoring metric, carried onto every task.
EVAL_METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "root_mean_squared_error"}

PROBLEM_TASK_TYPES = {"binary": "classification", "multiclass": "classification", "regression": "regression"}

#: Highly multiclass tasks do not fit the benchmark's prediction interface or
#: evaluation budget. The cap is inclusive: ten-class datasets remain eligible.
MAX_MULTICLASS_CLASSES = 10


def read_rows(path, positions):
    """Read just `positions` from a parquet file, one row group at a time.

    BeyondArena ships 9.7 GB of parquet, one file of 3.5 GB, which pandas would
    expand well past this machine's RAM -- and an OOM kill arrives as SIGKILL,
    so there is nothing to catch. A task keeps at most a couple of thousand rows
    anyway, so stream the file and hold only those.
    """

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    wanted = np.sort(np.asarray(positions, dtype=np.int64))
    reader = pq.ParquetFile(path)
    chunks, start = [], 0
    for batch in reader.iter_batches(batch_size=65536):
        stop = start + batch.num_rows
        hits = wanted[(wanted >= start) & (wanted < stop)]
        if len(hits):
            chunks.append(batch.take(hits - start))
        start = stop
        if start > wanted[-1]:
            break
    if not chunks:
        return pd.DataFrame()
    import pyarrow as pa
    return pa.Table.from_batches(chunks).to_pandas()


def load_reference():
    """Load, join, and apply this benchmark's multiclass eligibility rule."""

    import pandas as pd

    meta = pd.read_csv(TASKS_METADATA_CSV)
    core = pd.read_csv(CORE_TASKS_CSV)
    name_of = dict(zip(meta.tabarena_task_name, meta.dataset_name))
    core = core.assign(dataset_name=core.dataset.map(name_of))
    unresolved = core[core.dataset_name.isna()]
    if len(unresolved):
        raise SystemExit(f"{len(unresolved)} core tasks do not join to task metadata")

    too_highly_multiclass = meta.problem_type.eq("multiclass") & meta.num_classes.gt(
        MAX_MULTICLASS_CLASSES
    )
    excluded = set(meta.loc[too_highly_multiclass, "dataset_name"])
    meta = meta.loc[~meta.dataset_name.isin(excluded)].reset_index(drop=True)
    core = core.loc[~core.dataset_name.isin(excluded)].reset_index(drop=True)
    return meta, core


def fold_count(meta_rows) -> int:
    """Folds per repeat, recovered from the `r{repeat}f{fold}` split labels."""

    return int(meta_rows.split_index.str.extract(r"f(\d+)")[0].astype(int).max()) + 1


def split_position(split: int, n_folds: int) -> tuple[int, int]:
    """Upstream's integer split ordinal back to `(repeat, fold)`.

    Their metadata frame builds the ordinal as `n_folds * repeat + fold`
    (`TaskMetadataCollection`), so `core`'s integers are only meaningful against
    the dataset's own fold count.
    """

    return split // n_folds, split % n_folds


def stratified_positions(frame, positions, target: str, task_type: str, cap: int, seed: int,
                         class_floor: int = 0):
    """Cap `positions` to `cap`, keeping class proportions and original order.

    Order is preserved so a temporal task's pool still runs forward in time; the
    sample is spread across the split rather than taken from one end.

    With `class_floor`, every class first keeps `class_floor` rows, or all of
    its rows when it has fewer, and the rest of the cap fills in proportion to
    the rows that remain. A rare class then keeps enough rows for the per-class
    query cap and for a balanced support draw. When the floors of all classes
    exceed the cap, the floor shrinks to an equal share of the cap, so a task
    with many classes keeps every class. With the default of 0 the cut is the
    proportional one, byte for byte, so the corpora built before the floor keep
    their identity.
    """

    import numpy as np

    positions = np.asarray(positions)
    if len(positions) <= cap:
        return positions
    rng = np.random.RandomState(seed % (2 ** 32))
    if task_type != "classification":
        return np.sort(rng.choice(positions, size=cap, replace=False))
    labels = frame[target].iloc[positions].astype(str).to_numpy()
    if class_floor <= 0:
        keep: list[int] = []
        for label in sorted(set(labels)):
            member = positions[labels == label]
            share = min(len(member), max(1, int(round(len(member) * cap / len(positions)))))
            keep.extend(int(p) for p in rng.choice(member, size=share, replace=False))
        return np.sort(np.asarray(keep[:cap]))
    classes = sorted(set(labels))
    members = {label: positions[labels == label] for label in classes}
    floor = min(class_floor, cap // len(classes))
    share = {label: min(len(members[label]), floor) for label in classes}
    rest = cap - sum(share.values())
    if rest > 0:
        spare = {label: len(members[label]) - share[label] for label in classes}
        total_spare = sum(spare.values())
        if total_spare > 0:
            exact = {label: spare[label] * rest / total_spare for label in classes}
            extra = {label: min(spare[label], int(exact[label])) for label in classes}
            left = rest - sum(extra.values())
            # Largest remainder first, so the fill lands on `cap` exactly.
            for label in sorted(classes, key=lambda c: (exact[c] - int(exact[c]), c), reverse=True):
                if left <= 0:
                    break
                if extra[label] < spare[label]:
                    extra[label] += 1
                    left -= 1
            for label in classes:
                share[label] += extra[label]
    keep = []
    for label in classes:
        keep.extend(int(p) for p in rng.choice(members[label], size=share[label], replace=False))
    return np.sort(np.asarray(keep[:cap]))


FULL_TRAIN_SIDECAR_FORMAT = "full-train-sidecar-v1"


def write_full_train_sidecars(corpus: Path) -> int:
    """Write, next to a built corpus, the train rows each task's full-dataset fit uses.

    The full-dataset reference fits on a task's whole train split, or on
    `full_train_sample`'s fixed-seed draw of FULL_TRAIN_MAX_ROWS of its rows
    when the split is larger; BeyondArena's splits reach hundreds of thousands
    of rows of wide tables, so the sidecar holds that draw rather than the whole
    split. The split is re-derived from the pinned upstream revision and the
    pool's train rows are checked to be its packaged sample first. The draw is
    made the way the scorer makes it: the split's targets go through
    `load_packaged_table`, so the rows it would filter are filtered, and the
    survivors are sampled with the scorer's own function and seed. The sidecar
    (`tasks/<task_id>.train.parquet`, listed in `full-train.json` with the cap)
    then loads back to exactly those rows in split order, which the scorer
    keeps whole; it refuses a sidecar sampled at a cap other than its own.
    """

    import tempfile

    import numpy as np
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    from tabgym.data.t4.tables import load_packaged_table
    from tabgym.benchmark.episode_baselines import FULL_TRAIN_MAX_ROWS, full_train_sample

    manifest = json.loads((corpus / "manifest.json").read_text())
    revision = manifest["repo_sha"]
    meta, _ = load_reference()
    info = HfApi().dataset_info(REPO, revision=revision)
    paths: dict[str, dict[str, str]] = {}
    for sibling in info.siblings:
        parts = sibling.rfilename.split("/")
        if len(parts) < 3:
            continue
        prefix = "/".join(parts[:-1])
        for kind in ("dataset.parquet", "experiment_metadata"):
            if kind in parts[-1]:
                paths.setdefault(prefix, {})[kind] = sibling.rfilename
                paths.setdefault(parts[0], {}).setdefault(kind, sibling.rfilename)
    entries: dict[str, dict] = {}
    for entry in manifest["tables"]:
        dataset = entry["dataset"]
        rows = meta[meta.dataset_name == dataset]
        first = rows.iloc[0]
        uri = str(first.get("data_foundry_uri") or "").strip()
        store = paths.get(uri) or paths.get(dataset)
        parquet = hf_hub_download(REPO, store["dataset.parquet"], repo_type="dataset", revision=revision)
        experiment = read_json(hf_hub_download(REPO, store["experiment_metadata"],
                                               repo_type="dataset", revision=revision))
        target = str(first.target_name)
        repeat, fold = split_position(int(entry["split"]), fold_count(rows))
        train_idx = np.asarray(experiment["splits"][str(repeat)][str(fold)][0], dtype=np.int64)
        labels = pd.read_parquet(parquet, columns=[target])
        train_pos = stratified_positions(labels, train_idx, target, entry["task_type"],
                                         int(manifest["train_pool_cap"]),
                                         int(manifest["seed"]) + int(entry["split"]),
                                         int(manifest.get("train_class_floor", 0)))
        rebuilt = read_rows(parquet, train_pos)
        if target != "target":
            rebuilt = rebuilt.rename(columns={target: "target"})
        pool = pd.read_parquet(corpus / entry["path"])
        pool_train = pool[pool["__role__"] == "train"].drop(columns="__role__").reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(pool_train, rebuilt.reset_index(drop=True), check_dtype=False)
        except AssertionError as error:
            raise ValueError(f"{entry['table_id']}: the pool is not the packaged sample of the "
                             f"re-derived split: {str(error)[:200]}") from None
        with tempfile.TemporaryDirectory() as scratch:
            probe = pd.DataFrame({"split_position": np.arange(len(train_idx)),
                                  "target": labels[target].to_numpy()[train_idx]})
            probe.to_parquet(Path(scratch) / "probe.parquet", index=False)
            probe_entry = {key: value for key, value in entry.items() if key != "bin_edges"}
            probe_entry.update({"path": "probe.parquet", "target": "target"})
            kept = load_packaged_table(probe_entry, Path(scratch))[0].features["split_position"].tolist()
        del labels
        side_ids = [f"f{i}" for i in range(len(kept))]
        drawn = full_train_sample(side_ids, entry["table_id"], FULL_TRAIN_MAX_ROWS)
        positions = train_idx[[kept[int(row_id[1:])] for row_id in drawn]]
        sample = read_rows(parquet, positions)
        # read_rows returns rows in file order; the split's order is the draw's.
        sample = sample.iloc[np.argsort(np.argsort(positions))].reset_index(drop=True)
        if target != "target":
            sample = sample.rename(columns={target: "target"})
        relative = f"tasks/{entry['table_id']}.train.parquet"
        sample.to_parquet(corpus / relative, index=False)
        entries[entry["table_id"]] = {"path": relative, "rows": int(len(sample)),
                                      "split_rows": int(len(kept)),
                                      "train_split_rows": int(entry["train_split_rows"])}
        print(f"  {entry['table_id']:58} {len(sample):>6} of {len(kept):>7} train rows", flush=True)
    (corpus / "full-train.json").write_text(json.dumps(
        {"format_version": FULL_TRAIN_SIDECAR_FORMAT, "suite": "beyondarena",
         "sample_cap": FULL_TRAIN_MAX_ROWS, "tables": entries}, indent=2))
    print(f"wrote {len(entries)} full-train sidecars under {corpus}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="corpus directory to build")
    parser.add_argument("--full-train-sidecar", type=Path, default=None, metavar="CORPUS",
                        help="write the full-dataset reference's train rows next to the built "
                             "corpus at CORPUS instead of building one")
    parser.add_argument("--protocol", choices=["core", "lite", "all"], default="core",
                        help="upstream subset: core is their recommended default")
    parser.add_argument("--task-types", nargs="+", default=["classification", "regression"])
    parser.add_argument("--split-regimes", nargs="+", default=["random", "temporal", "grouped"])
    parser.add_argument("--train-pool-cap", type=int, default=TRAIN_POOL_CAP)
    parser.add_argument("--test-pool-cap", type=int, default=TEST_POOL_CAP)
    parser.add_argument("--train-class-floor", type=int, default=0,
                        help="rows every class keeps in the train pool before the proportional fill")
    parser.add_argument("--test-class-floor", type=int, default=0,
                        help="rows every class keeps in the test pool before the proportional fill")
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--limit", type=int, default=0, help="ingest at most N tasks")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="restrict to these dataset names (testing)")
    args = parser.parse_args()
    if args.full_train_sidecar:
        return write_full_train_sidecars(args.full_train_sidecar)
    if not args.output:
        parser.error("--output is required")

    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    meta, core = load_reference()
    api = HfApi()
    info = api.dataset_info(REPO)
    # Files are keyed by their storage prefix, not by dataset name. The ten
    # million-row variants carry their own dataset name and splits but reuse the
    # base dataset's directory, so `data_foundry_uri` is the only thing that
    # resolves them -- keying on the name alone silently dropped all ten.
    paths: dict[str, dict[str, str]] = {}
    for sibling in info.siblings:
        parts = sibling.rfilename.split("/")
        if len(parts) < 3:
            continue
        prefix = "/".join(parts[:-1])
        for kind in ("dataset.parquet", "task_metadata", "experiment_metadata"):
            if kind in parts[-1]:
                paths.setdefault(prefix, {})[kind] = sibling.rfilename
                paths.setdefault(parts[0], {}).setdefault(kind, sibling.rfilename)

    out = Path(args.output)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    entries, skipped = [], []

    for dataset in sorted(core.dataset_name.unique()):
        # Checked before any download: the parquet files reach several GB, so a
        # limited run must stop fetching rather than fetch and discard.
        if args.limit and len(entries) >= args.limit:
            break
        if args.datasets and dataset not in args.datasets:
            continue
        rows = meta[meta.dataset_name == dataset]
        first = rows.iloc[0]
        regime, problem = str(first.task_type), str(first.problem_type)
        task_type = PROBLEM_TASK_TYPES[problem]
        if regime not in args.split_regimes or task_type not in args.task_types:
            skipped.append((dataset, None, f"{regime}/{problem} outside requested subset"))
            continue
        uri = str(first.get("data_foundry_uri") or "").strip()
        store = paths.get(uri) or paths.get(dataset)
        if not store or "dataset.parquet" not in store:
            skipped.append((dataset, None, "dataset.parquet absent"))
            continue

        wanted = sorted(core[core.dataset_name == dataset].split.tolist())
        if args.protocol == "lite":
            wanted = [s for s in wanted if s == 0]
        n_folds = fold_count(rows)
        try:
            parquet = hf_hub_download(REPO, store["dataset.parquet"], repo_type="dataset")
            experiment = read_json(
                hf_hub_download(REPO, store["experiment_metadata"], repo_type="dataset"))
        except Exception as error:
            skipped.append((dataset, None, f"{type(error).__name__}: {str(error)[:70]}"))
            print(f"  SKIP  {dataset}: {type(error).__name__}", flush=True)
            continue
        target = str(first.target_name)
        import pyarrow.parquet as pq
        columns = set(pq.ParquetFile(parquet).schema.names)
        if target not in columns:
            skipped.append((dataset, None, f"target {target!r} absent"))
            print(f"  SKIP  {dataset}: target {target!r} absent", flush=True)
            continue

        # Only the label column is needed to stratify, and it is small even
        # for the multi-gigabyte tables.
        labels = pd.read_parquet(parquet, columns=[target])
        for split in wanted:
            if args.limit and len(entries) >= args.limit:
                break
            repeat, fold = split_position(split, n_folds)
            try:
                train_idx, test_idx = experiment["splits"][str(repeat)][str(fold)]
            except (KeyError, TypeError, ValueError):
                skipped.append((dataset, split, f"no split payload for r{repeat}f{fold}"))
                continue
            seed = args.seed + split
            train_pos = stratified_positions(labels, train_idx, target, task_type, args.train_pool_cap, seed,
                                             args.train_class_floor)
            test_pos = stratified_positions(labels, test_idx, target, task_type, args.test_pool_cap, seed + 1,
                                            args.test_class_floor)

            train_rows = read_rows(parquet, train_pos).assign(__role__="train")
            test_rows = read_rows(parquet, test_pos).assign(__role__="test")
            pool = pd.concat([train_rows, test_rows], ignore_index=True)
            if target != "target":
                pool = pool.rename(columns={target: "target"})
            task_id = f"ba-{dataset}-s{split}"
            relative = f"tasks/{task_id}.parquet"
            pool.to_parquet(out / relative, index=False)

            classes = None if task_type == "regression" else int(pool["target"].nunique())
            entries.append({
                "path": relative,
                "table_id": task_id,
                # Splits of one dataset are the same underlying data; grouping them
                # keeps aggregate metrics from counting a dataset once per split.
                "source_family_id": f"ba-{dataset}",
                "dataset": dataset,
                "split": int(split),
                "split_index": f"r{repeat}f{fold}",
                "task_type": task_type,
                "problem_type": problem,
                "split_regime": regime,
                "eval_metric": EVAL_METRICS[problem],
                "target": "target",
                "train_pool_rows": int(len(train_pos)),
                "test_pool_rows": int(len(test_pos)),
                "train_split_rows": int(len(train_idx)),
                "test_split_rows": int(len(test_idx)),
                "row_count": int(len(pool)),
                "feature_count": int(len(pool.columns) - 2),
                "n_classes": classes,
                "group_labels": None if pd.isna(first.get("group_labels")) else str(first.get("group_labels")),
                "suite": "beyondarena",
                "protocol": args.protocol,
            })
            print(f"  accept {task_id:58} {regime:8} {problem:10} "
                  f"train {len(train_pos):>5}/{len(train_idx):<8} test {len(test_pos):>4}/{len(test_idx)}",
                  flush=True)

    manifest = {
        "format_version": "beyondarena-corpus-v3",
        "repo": REPO,
        "repo_sha": info.sha,
        "suite": "beyondarena",
        "protocol": args.protocol,
        "max_multiclass_classes": MAX_MULTICLASS_CLASSES,
        "train_pool_cap": args.train_pool_cap,
        "test_pool_cap": args.test_pool_cap,
        "train_class_floor": args.train_class_floor,
        "test_class_floor": args.test_class_floor,
        "seed": args.seed,
        "size": len(entries),
        "datasets": sorted({e["dataset"] for e in entries}),
        "tables": entries,
        "skipped": [{"dataset": d, "split": s, "reason": r} for d, s, r in skipped],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\npackaged {len(entries)} tasks over {len(manifest['datasets'])} datasets -> {out}")
    print("by split regime:", dict(Counter(entry["split_regime"] for entry in entries)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
