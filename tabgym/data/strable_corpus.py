#!/usr/bin/env python
"""Package STRABLE as a task-level episode corpus, on the benchmark's own terms.

STRABLE (Blayer et al. 2026) is 108 tables of strings and numbers, shipped as
`<name>/data.parquet` plus `<name>/config.json` on the Hugging Face hub.
Upstream evaluates every table with 3-fold cross-validation,
`RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=1234)` for
classification and `RepeatedKFold` with the same arguments for regression, and
`fold_index` picks the fold. Classification targets are label-encoded to
integer codes before the split (`embed_table` in `src/encoding.py` runs them
through `LabelEncoder` ahead of `set_split_cv`), which is how a float-typed
target such as half-star ratings still stratifies. A task here is one `(table,
fold)`: train side is
the fold's two thirds, test side its third, and the corpus carries that as a
`__role__` partition so **support may only come from the train side and queries
only from the test side**.

The pools hold at most 1,024 train and 512 test rows of a fold.
`--full-train-sidecar <corpus>` adds, next to a built corpus, the fold's whole
train split per task (`tasks/<task_id>.train.parquet`, listed in
`full-train.json`) for the full-dataset baseline reference.

Tables were already subsampled to 75,000 rows and regression targets skew-
transformed upstream; they are taken as shipped. The multiclass cap the other
suites use applies: a table with more than ten classes is ineligible and the
vendored task list says so, before any download.

Each task records the upstream `eval_metric` (ROC AUC for binary, macro
one-vs-rest ROC AUC for multiclass, R² for regression). The scorers use the
BeyondArena protocol from `tabgym.benchmark.protocols` instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabgym.data.beyondarena_corpus import MAX_MULTICLASS_CLASSES, stratified_positions
from tabgym.core.artifacts import read_json

REPO = "inria-soda/STRABLE-benchmark"
REPO_SHA = "335c0a77595d4a9ddd86f46dc9c3b414f63a09a8"
REFERENCE = Path(__file__).parent / "reference"
TASKS_CSV = REFERENCE / "STRABLE_tasks.csv"

N_FOLDS = 3
CV_SEED = 1234
TRAIN_POOL_CAP = 1024
TEST_POOL_CAP = 512

PROBLEM_OF_TASK = {"classification": "binary", "m-classification": "multiclass", "regression": "regression"}
TASK_TYPE_OF_PROBLEM = {"binary": "classification", "multiclass": "classification", "regression": "regression"}
EVAL_METRICS = {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"}


def fold_positions(frame, target: str, problem: str, fold: int):
    """Upstream's fold, as positional train and test indices.

    Calls the same sklearn splitter with the same arguments on the same inputs,
    so the fold is the one upstream trained and tested on. For classification,
    upstream's `embed_table` (soda-inria/strable, `src/encoding.py:33-38`) runs
    `LabelEncoder().fit_transform(data[target])` before calling `set_split_cv`,
    so the splitter always sees integer class codes, never the raw target
    (float half-star ratings included). We label-encode the same way here.
    `RepeatedStratifiedKFold` builds its inner `StratifiedKFold` with
    `shuffle=True`, so the fold assignment depends on the per-class row sets and
    on how much randomness the splitter draws. `LabelEncoder` and the
    `np.unique` call inside `StratifiedKFold` order the classes the same way,
    so both are identical under the encoded and the raw target and the fold a
    row lands in cannot change.
    """

    import numpy as np
    from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
    from sklearn.preprocessing import LabelEncoder

    features = frame.drop(columns=target)
    if problem == "regression":
        labels = np.array(frame[target])
        cv = RepeatedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
    else:
        labels = LabelEncoder().fit_transform(frame[target].to_numpy())
        cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
    train_idx, test_idx = list(cv.split(features, labels))[fold]
    return np.asarray(train_idx), np.asarray(test_idx)


def load_reference():
    """The vendored task list: one row per table, eligibility decided offline."""

    import pandas as pd

    tasks = pd.read_csv(TASKS_CSV, keep_default_na=False)
    tasks["eligible"] = tasks["eligible"].astype(str).str.lower().eq("true")
    tasks["n_classes"] = pd.to_numeric(tasks["n_classes"], errors="coerce")
    return tasks


def _download(name: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, f"{name}/{filename}", repo_type="dataset", revision=REPO_SHA))


def write_reference(out: Path = TASKS_CSV) -> int:
    """Build the task list from every config.json and target column at REPO_SHA."""

    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    names = sorted({
        s.rfilename.split("/")[0] for s in HfApi().dataset_info(REPO, revision=REPO_SHA).siblings
        if s.rfilename.endswith("/config.json")
    })
    rows = []
    for name in names:
        config = read_json(_download(name, "config.json"))
        parquet = _download(name, "data.parquet")
        schema = pq.ParquetFile(parquet)
        target = str(config["target_name"])
        # Upstream config.json spells binary classification "b-classification";
        # PROBLEM_OF_TASK keys it "classification" for the two-way task-string
        # split the rest of this module (and its consumers) use.
        task_key = "classification" if config["task"] == "b-classification" else str(config["task"])
        problem = PROBLEM_OF_TASK[task_key]
        n_classes = ""
        if problem != "regression":
            n_classes = int(pd.read_parquet(parquet, columns=[target])[target].nunique())
        eligible, reason = True, ""
        if problem == "multiclass" and int(n_classes) > MAX_MULTICLASS_CLASSES:
            eligible, reason = False, f"{n_classes} classes exceed the {MAX_MULTICLASS_CLASSES}-class cap"
        rows.append({
            "dataset": name, "target_name": target, "task": config["task"], "problem_type": problem,
            "n_rows": schema.metadata.num_rows, "n_features": len(schema.schema.names) - 1,
            "n_classes": n_classes, "source": config.get("source", ""),
            "eligible": eligible, "exclusion_reason": reason,
        })
        print(f"  {name:55} {problem:10} rows {schema.metadata.num_rows:>6} classes {n_classes}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} tasks -> {out}")
    return 0


FULL_TRAIN_SIDECAR_FORMAT = "full-train-sidecar-v1"


def write_full_train_sidecars(corpus: Path, *, download=None) -> int:
    """Write each packaged task's whole train split next to its pool.

    The fold is re-derived from the upstream table with `fold_positions`, and
    the pool's train rows are rebuilt with the manifest's cap and seed and
    checked against the packaged pool before anything is written. The sidecar
    (`tasks/<task_id>.train.parquet`, listed in `full-train.json`) carries the
    features and the target under the pool's column names and no role column;
    the pools are untouched, so every episode keeps its rows.
    """

    import pandas as pd

    download = download or _download
    manifest = json.loads((corpus / "manifest.json").read_text())
    raw_targets = {row.dataset: str(row.target_name) for row in load_reference().itertuples(index=False)}
    entries: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    for entry in manifest["tables"]:
        dataset = entry["dataset"]
        if dataset not in frames:
            frames.clear()
            frames[dataset] = pd.read_parquet(download(dataset, "data.parquet"))
        frame = frames[dataset]
        raw_target = raw_targets[dataset]
        train_idx, _ = fold_positions(frame, raw_target, entry["problem_type"], int(entry["fold"]))
        split = frame.iloc[train_idx].reset_index(drop=True)
        if raw_target != "target":
            split = split.rename(columns={raw_target: "target"})
        pool = pd.read_parquet(corpus / entry["path"])
        pool_train = pool[pool["__role__"] == "train"].drop(columns="__role__").reset_index(drop=True)
        train_pos = stratified_positions(frame, train_idx, raw_target, entry["task_type"],
                                         int(manifest["train_pool_cap"]),
                                         int(manifest["seed"]) + int(entry["fold"]),
                                         int(manifest.get("train_class_floor", 0)))
        rebuilt = frame.iloc[train_pos].rename(columns={raw_target: "target"}).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(pool_train, rebuilt, check_dtype=False)
        except AssertionError as error:
            raise ValueError(f"{entry['table_id']}: the pool is not the packaged sample of the "
                             f"re-derived split: {str(error)[:200]}") from None
        relative = f"tasks/{entry['table_id']}.train.parquet"
        split.to_parquet(corpus / relative, index=False)
        entries[entry["table_id"]] = {"path": relative, "rows": int(len(split)),
                                      "train_split_rows": int(entry["train_split_rows"])}
        print(f"  {entry['table_id']:58} {len(split):>7} train rows", flush=True)
    (corpus / "full-train.json").write_text(json.dumps(
        {"format_version": FULL_TRAIN_SIDECAR_FORMAT, "suite": "strable", "tables": entries},
        indent=2))
    print(f"wrote {len(entries)} full-train sidecars under {corpus}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="corpus directory")
    parser.add_argument("--write-reference", action="store_true",
                        help="rebuild the vendored task list instead of packaging")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--task-types", nargs="+", default=["classification", "regression"])
    parser.add_argument("--train-pool-cap", type=int, default=TRAIN_POOL_CAP)
    parser.add_argument("--test-pool-cap", type=int, default=TEST_POOL_CAP)
    parser.add_argument("--train-class-floor", type=int, default=0,
                        help="rows every class keeps in the train pool before the proportional fill")
    parser.add_argument("--test-class-floor", type=int, default=0,
                        help="rows every class keeps in the test pool before the proportional fill")
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--limit", type=int, default=0, help="package at most N tasks")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--full-train-sidecar", type=Path, default=None, metavar="CORPUS",
                        help="write each task's whole train split next to the built corpus at CORPUS, "
                             "for the full-dataset reference")
    args = parser.parse_args()
    if args.write_reference:
        return write_reference()
    if args.full_train_sidecar:
        return write_full_train_sidecars(args.full_train_sidecar)
    if not args.output:
        parser.error("--output is required")

    import pandas as pd

    tasks = load_reference()
    out = Path(args.output)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    entries, skipped = [], []
    for task in tasks.itertuples(index=False):
        if args.limit and len(entries) >= args.limit:
            break
        if args.datasets and task.dataset not in args.datasets:
            continue
        problem = str(task.problem_type)
        task_type = TASK_TYPE_OF_PROBLEM[problem]
        if not task.eligible:
            skipped.append((task.dataset, None, str(task.exclusion_reason)))
            continue
        if task_type not in args.task_types:
            skipped.append((task.dataset, None, f"{task_type} outside requested subset"))
            continue
        try:
            frame = pd.read_parquet(_download(task.dataset, "data.parquet"))
        except Exception as error:
            skipped.append((task.dataset, None, f"{type(error).__name__}: {str(error)[:70]}"))
            print(f"  SKIP  {task.dataset}: {type(error).__name__}", flush=True)
            continue
        target = str(task.target_name)
        if target not in frame.columns:
            skipped.append((task.dataset, None, f"target {target!r} absent"))
            continue
        for fold in args.folds:
            if args.limit and len(entries) >= args.limit:
                break
            train_idx, test_idx = fold_positions(frame, target, problem, fold)
            seed = args.seed + fold
            train_pos = stratified_positions(frame, train_idx, target, task_type, args.train_pool_cap, seed,
                                             args.train_class_floor)
            test_pos = stratified_positions(frame, test_idx, target, task_type, args.test_pool_cap, seed + 1,
                                            args.test_class_floor)
            pool = pd.concat([
                frame.iloc[train_pos].assign(__role__="train"),
                frame.iloc[test_pos].assign(__role__="test"),
            ], ignore_index=True)
            if target != "target":
                if "target" in pool.columns:
                    raise ValueError(
                        f"{task.dataset}: renaming {target!r} to 'target' would overwrite an "
                        f"existing feature column named 'target'"
                    )
                pool = pool.rename(columns={target: "target"})
            task_id = f"st-{task.dataset}-f{fold}"
            relative = f"tasks/{task_id}.parquet"
            pool.to_parquet(out / relative, index=False)
            classes = None if problem == "regression" else int(pool["target"].nunique())
            entries.append({
                "path": relative, "table_id": task_id, "source_family_id": f"st-{task.dataset}",
                "dataset": task.dataset, "fold": int(fold), "task_type": task_type,
                "problem_type": problem, "split_regime": "random", "eval_metric": EVAL_METRICS[problem],
                "target": "target", "train_pool_rows": int(len(train_pos)), "test_pool_rows": int(len(test_pos)),
                "train_split_rows": int(len(train_idx)), "test_split_rows": int(len(test_idx)),
                "row_count": int(len(pool)), "feature_count": int(len(pool.columns) - 2),
                "n_classes": classes, "suite": "strable",
            })
            print(f"  accept {task_id:58} {problem:10} train {len(train_pos):>5}/{len(train_idx):<6} "
                  f"test {len(test_pos):>4}/{len(test_idx)}", flush=True)

    manifest = {
        "format_version": "strable-corpus-v1", "repo": REPO, "repo_sha": REPO_SHA, "suite": "strable",
        "n_folds": N_FOLDS, "cv_seed": CV_SEED, "max_multiclass_classes": MAX_MULTICLASS_CLASSES,
        "train_pool_cap": args.train_pool_cap, "test_pool_cap": args.test_pool_cap, "train_class_floor": args.train_class_floor,
        "test_class_floor": args.test_class_floor, "seed": args.seed,
        "size": len(entries), "datasets": sorted({e["dataset"] for e in entries}), "tables": entries,
        "skipped": [{"dataset": d, "fold": f, "reason": r} for d, f, r in skipped],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\npackaged {len(entries)} tasks over {len(manifest['datasets'])} datasets -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
