#!/usr/bin/env python
"""Package the text half of MulTaBench as a task-level episode corpus.

MulTaBench (Arazi et al. 2026) curates 40 multimodal tabular datasets on
Kaggle, 20 text-tabular and 20 image-tabular, each `data.csv` plus
`metadata.json`. `--modality text` (default) packages the text half. `--modality image`
packages the image half: each image goes through `tabgym.data.images.cache_image`
into `<output>/images` (only for the rows of a pool), the cell holds the marker `<image:<sha16>>`, and a row
whose image file is missing or unreadable leaves the table before the fold is
drawn (`skipped_missing_images` in the manifest entry). An image task is
`mt-<dataset>-img-f<fold>` and has the suite `multabench-image`.

Upstream's fold `f` first subsamples the dataset to `10_000 + min(0.1 n, 2000)`
rows with `do_split(..., fold=f)` and then splits it with the same function so
the test side is `min(0.1 n, 2000)` rows and the train side at most 10,000.
`do_split` seeds `train_test_split` with `42 + fold`, stratifies classification
and reserves one row per class for a binary task's test side. The identical
function is `tabgym.data.row_splits.do_split`, so the fold is reproduced
from our own code, and the corpus carries it as a `__role__` partition:
**support may only come from the train side and queries only from the test
side**. The paper reports five seeds; folds 0..4 are packaged.

The pools hold 1,024 train and 512 test rows of a fold. `--full-train-sidecar
<corpus>` adds, next to a built corpus, the fold's whole train split per task
(`tasks/<task_id>.train.parquet`, listed in `full-train.json`) for the
full-dataset baseline reference, which fits on the split the benchmark trains
on rather than on the pool the few-shot episodes draw from. The pools are
untouched, so every episode keeps its rows.

Each task records the upstream `eval_metric` (ROC AUC for binary, macro
one-vs-rest ROC AUC for multiclass, R² for regression). The scorers use the
BeyondArena protocol from `tabgym.benchmark.protocols` instead.

`--bin-regression N` turns each regression task into a classification task
with N quantile bins. The bin edges are quantiles of the fold's whole train
split, so the test side has no effect on them. The fold and the pool rows are
the rows of the regression task; only the target changes. A binned task is
`mt-<dataset>-q<N>-f<fold>` and its manifest entry records the edges under
`binning`. Equal quantiles merge, so a target with many tied values can get
fewer than N bins. A binned task has the suite `multabench-binned`, so its rows
never enter the fit of the plain `multabench` label. The loader pools them with
the classification rows of `multabench` under `multabench-cls-binned`
(`tabgym.leaderboard.aggregate_suites.pool_multabench_binned`), so the native
classification tasks need no new scores. `metadata.json.dataset_id` names the
tabgym registry table the dataset was curated from and is the contamination key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabgym.data.beyondarena_corpus import MAX_MULTICLASS_CLASSES, stratified_positions
from tabgym.core.artifacts import read_json

KAGGLE_OWNER = "chico89"
UPSTREAM_REPO = "alanarazi7/MulTaBench"
UPSTREAM_COMMIT = "3eec2eb2679f734403ca3b2b54e258071a0b54af"
REFERENCE = Path(__file__).parent / "reference"
TASKS_CSV = REFERENCE / "MulTaBench_text_tasks.csv"
IMAGE_TASKS_CSV = REFERENCE / "MulTaBench_image_tasks.csv"

#: `MULTABENCH_CORE_TEXT` at UPSTREAM_COMMIT, as Kaggle slugs.
TEXT_SLUGS: tuple[str, ...] = (
    "multabench-fake-job-posting", "multabench-jigsaw-toxicity", "multabench-kickstarter-funding",
    "multabench-data-scientist-salary", "multabench-michelin-restaurants", "multabench-product-sentiment",
    "multabench-spotify-genres", "multabench-us-accidents", "multabench-wine-review",
    "multabench-women-clothing-review", "multabench-babies-prices", "multabench-book-price",
    "multabench-book-readability", "multabench-mercari-marketplace", "multabench-montgomery-salaries",
    "multabench-scimagojr-impact", "multabench-rotten-tomatoes", "multabench-vancouver-salaries",
    "multabench-video-games-sales", "multabench-zomato-restaurants",
)

#: The 20 image-tabular datasets of upstream's core image set, as Kaggle slugs.
IMAGE_SLUGS: tuple[str, ...] = tuple(f"multabench-{name}" for name in (
    "amazon-bestseller", "amazon-packages", "cbis-ddsm", "celeb-attractiveness", "chexpert",
    "csgo-skin", "flower-bouquets", "glaucoma-smdg", "hateful-meme", "hnm-fashion",
    "hubmap-hpa", "justin-instagram", "khaadi-clothes", "letterboxd-movies", "mammography-cmmd",
    "mango-mass", "mkphoto-bots", "painting-price", "petfinder", "zooscan-zooplankton",
))

#: The Kaggle dataset version each slug is downloaded at, so a later upload by
#: the owner cannot silently change the tables a built corpus was scored on.
#: These are the versions the vendored task list and the built corpus describe.
KAGGLE_VERSIONS: dict[str, int] = dict.fromkeys(TEXT_SLUGS, 1)
IMAGE_KAGGLE_VERSIONS: dict[str, int] = dict.fromkeys(IMAGE_SLUGS, 1)

N_FOLDS = 5
TRAIN_EXAMPLES = 10_000
TEST_RATIO = 0.1
MAX_TEST_SIZE = 2000
TRAIN_POOL_CAP = 1024
TEST_POOL_CAP = 512
EVAL_METRICS = {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"}
TASK_TYPE_OF_PROBLEM = {"binary": "classification", "multiclass": "classification", "regression": "regression"}
BINNING_METHOD = "train-split-quantiles-v1"
BINNED_SUITE = "multabench-binned"
IMAGE_SUITE = "multabench-image"

#: `MulTaBenchDatasetID` names at UPSTREAM_COMMIT, for the image datasets whose
#: metadata.json has no `dataset_id`. A `dataset_id` in the metadata wins.
IMAGE_REGISTRY_IDS: dict[str, str] = {
    "multabench-celeb-attractiveness": "BIN_IMAGE_CELEB_ATTRACTIVENESS",
    "multabench-hateful-meme": "BIN_IMAGE_HATEFUL_MEME",
    "multabench-mammography-cmmd": "BIN_IMAGE_MAMMOGRAPHY_CMMD",
    "multabench-cbis-ddsm": "MUL_IMAGE_CBIS_DDSM",
    "multabench-chexpert": "MUL_IMAGE_CHEXPERT",
    "multabench-csgo-skin": "MUL_IMAGE_CSGO_SKIN_PRICE",
    "multabench-flower-bouquets": "MUL_IMAGE_FLOWER_BOUQUETS",
    "multabench-glaucoma-smdg": "MUL_IMAGE_GLAUCOMA_SMDG",
    "multabench-hubmap-hpa": "MUL_IMAGE_HUBMAP_HPA",
    "multabench-justin-instagram": "MUL_IMAGE_JUSTIN_INSTAGRAM",
    "multabench-petfinder": "MUL_IMAGE_PETFINDER",
    "multabench-zooscan-zooplankton": "MUL_IMAGE_ZOOSCAN_ZOOPLANKTON",
    "multabench-amazon-bestseller": "REG_IMAGE_AMAZON_BEST_SELLER",
    "multabench-amazon-packages": "REG_IMAGE_AMAZON_PACKAGES",
    "multabench-hnm-fashion": "REG_IMAGE_HNM_FASHION",
    "multabench-khaadi-clothes": "REG_IMAGE_KHAADI_CLOTHES",
    "multabench-letterboxd-movies": "REG_IMAGE_LETTERBOXD_MOVIES",
    "multabench-mango-mass": "REG_IMAGE_MANGO_MASS",
    "multabench-mkphoto-bots": "REG_IMAGE_MKPHOTO_BOTS",
    "multabench-painting-price": "REG_IMAGE_PAINTING_PRICE",
}


def quantile_edges(values, n_bins: int) -> list[float]:
    """The inner bin edges of `n_bins` quantile bins of `values`.

    Equal quantiles merge. An edge at or above the maximum would leave the top
    bin empty on the train split, so the function removes it.
    """

    import numpy as np

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("no finite target values to bin")
    inner = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    edges = [float(e) for e in np.unique(inner) if e < values.max()]
    if not edges:
        raise ValueError("the target has one value; it gives no bins")
    return edges


def _format_edge(value: float, digits: int) -> str:
    import numpy as np

    return np.format_float_positional(value, precision=digits, unique=False, fractional=False, trim="-")


def bin_labels(edges: list[float]) -> list[str]:
    """One class name per bin: `<= a`, `(a, b]`, ..., `> z`.

    The edges show with 4 significant digits, or with more if two edges would
    otherwise show as the same number.
    """

    for digits in range(4, 18):
        shown = [_format_edge(e, digits) for e in edges]
        if len(set(shown)) == len(shown):
            break
    labels = [f"<= {shown[0]}"]
    labels += [f"({lo}, {hi}]" for lo, hi in zip(shown, shown[1:])]
    labels.append(f"> {shown[-1]}")
    return labels


def apply_bins(series, edges: list[float]):
    """The bin name of each value of `series`; bins are closed on the right."""

    import numpy as np
    import pandas as pd

    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("the target has a missing or infinite value; it cannot be binned")
    labels = np.asarray(bin_labels(edges), dtype=object)
    return pd.Series(labels[np.searchsorted(np.asarray(edges), values, side="left")], index=series.index)


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp", ".jpe")


def path_columns(frame, keep, min_share: float = 0.5) -> list[str]:
    """Columns, outside `keep`, where at least `min_share` of the non-missing values are image-path strings."""

    found = []
    for column in frame.columns:
        if column in keep:
            continue
        values = frame[column].dropna()
        if not len(values):
            continue
        share = values.map(lambda v: isinstance(v, str) and v.lower().endswith(IMAGE_SUFFIXES)).mean()
        if share >= min_share:
            found.append(str(column))
    return found


def fold_positions(frame, target: str, is_cls: bool, fold: int):
    """Upstream's train and test rows for `fold`, as positional indices.

    Two `do_split` calls in upstream's order: `subsample_dataset` keeps
    `TRAIN_EXAMPLES + test_examples` rows, `split_to_test` then carves the test
    side. The frame's index must be the CSV row order, which is what
    `pd.read_csv` gives, so index labels are positions.
    """

    import numpy as np
    import pandas as pd
    from tabgym.data.row_splits import do_split

    x = frame.drop(columns=[target])
    y = pd.Series(frame[target], index=x.index)
    test_examples = min(int(len(y) * TEST_RATIO), MAX_TEST_SIZE)
    if len(y) > TRAIN_EXAMPLES + test_examples:
        x, _, y, _ = do_split(x=x, y=y, test_size=len(y) - TRAIN_EXAMPLES - test_examples,
                              is_cls=is_cls, fold=fold)
    test_size = min(int(len(y) * TEST_RATIO), MAX_TEST_SIZE)
    if len(x) > TRAIN_EXAMPLES:
        test_size = len(x) - TRAIN_EXAMPLES
    x_train, x_test, _, _ = do_split(x=x, y=y, test_size=test_size, is_cls=is_cls, fold=fold)
    return np.sort(x_train.index.to_numpy()), np.sort(x_test.index.to_numpy())


FULL_TRAIN_SIDECAR_FORMAT = "full-train-sidecar-v1"


def write_full_train_sidecars(corpus: Path, *, download=None) -> int:
    """Write each packaged task's whole train split next to its pool.

    The split is re-derived from the raw CSV with `fold_positions`, so it is the
    same rows the pool was drawn from; the pool's train rows are checked to be
    a subset of it before anything is written. The sidecar carries the features
    and the target under the pool's column names and no role column.
    """

    import pandas as pd

    download = download or _download
    manifest = json.loads((corpus / "manifest.json").read_text())
    if manifest.get("modality") == "image":
        raise ValueError(f"{corpus}: an image corpus has no full-train sidecars (its raw rows hold image file paths)")
    # The pool renamed the upstream target column to "target"; its name is in
    # the vendored task list.
    raw_targets = {row.slug: str(row.target) for row in load_reference().itertuples(index=False)}
    entries: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    for entry in manifest["tables"]:
        slug = entry["slug"]
        if slug not in frames:
            frames.clear()
            frames[slug] = pd.read_csv(download(slug) / "data.csv")
        frame = frames[slug]
        raw_target = raw_targets[slug]
        binning = entry.get("binning")
        # A binned task keeps the rows of its regression task.
        pool_type = "regression" if binning else entry["task_type"]
        is_cls = pool_type == "classification"
        train_idx, _ = fold_positions(frame, raw_target, is_cls, int(entry["fold"]))
        split = frame.iloc[train_idx].reset_index(drop=True)
        if raw_target != "target":
            split = split.rename(columns={raw_target: "target"})
        # The pool must be the packaged sample of this very split: rebuild it
        # positionally with the manifest's cap and seed and compare frames.
        pool = pd.read_parquet(corpus / entry["path"])
        pool_train = pool[pool["__role__"] == "train"].drop(columns="__role__").reset_index(drop=True)
        train_pos = stratified_positions(frame, train_idx, raw_target, pool_type,
                                         int(manifest["train_pool_cap"]), int(manifest["seed"]) + int(entry["fold"]),
                                         int(manifest.get("train_class_floor", 0)))
        rebuilt = frame.iloc[train_pos].rename(columns={raw_target: "target"}).reset_index(drop=True)
        split, rebuilt = (_correct_labels(entry["source_family_id"], part) for part in (split, rebuilt))
        if binning:
            split, rebuilt = (part.assign(target=apply_bins(part["target"], binning["edges"]))
                              for part in (split, rebuilt))
        try:
            pd.testing.assert_frame_equal(pool_train, rebuilt, check_dtype=False)
        except AssertionError as error:
            raise ValueError(f"{entry['table_id']}: the pool is not the packaged sample of the "
                             f"re-derived split: {str(error)[:200]}") from None
        relative = f"tasks/{entry['table_id']}.train.parquet"
        split.to_parquet(corpus / relative, index=False)
        entries[entry["table_id"]] = {"path": relative, "rows": int(len(split)),
                                      "train_split_rows": int(entry["train_split_rows"])}
        print(f"  {entry['table_id']:45} {len(split):>6} train rows", flush=True)
    (corpus / "full-train.json").write_text(json.dumps(
        {"format_version": FULL_TRAIN_SIDECAR_FORMAT, "suite": "multabench", "tables": entries},
        indent=2))
    print(f"wrote {len(entries)} full-train sidecars under {corpus}")
    return 0


def _correct_labels(family: str, frame):
    """Correct the class names `tabgym.data.label_corrections` lists for this table."""

    from tabgym.data.label_corrections import correct_series, is_corrected_family

    if not is_corrected_family(family):
        return frame
    return frame.assign(target=correct_series(family, frame["target"]))


def _download(slug: str) -> Path:
    """Download one slug at its pinned version.

    A slug with no pinned version is refused rather than downloaded at
    whatever the owner has published, which would make the corpus's contents
    unattributable to a version number.
    """

    import kagglehub

    try:
        version = {**KAGGLE_VERSIONS, **IMAGE_KAGGLE_VERSIONS}[slug]
    except KeyError:
        raise ValueError(f"{slug} has no pinned Kaggle version") from None
    return Path(kagglehub.dataset_download(f"{KAGGLE_OWNER}/{slug}/versions/{version}"))


def load_reference(path: Path | None = None):
    import pandas as pd

    tasks = pd.read_csv(path or TASKS_CSV, keep_default_na=False)
    tasks["eligible"] = tasks["eligible"].astype(str).str.lower().eq("true")
    tasks["num_classes"] = pd.to_numeric(tasks["num_classes"], errors="coerce")
    return tasks


def write_reference(out: Path | None = None, modality: str = "text", metadata_dir: Path | None = None) -> int:
    """Build the task list from every slug's metadata.json.

    With `metadata_dir`, the file of each slug is `<metadata_dir>/<name>/metadata.json`
    where `<name>` is the slug without its `multabench-` prefix. Without it, the
    function downloads each dataset.
    """

    import pandas as pd

    image = modality == "image"
    versions = IMAGE_KAGGLE_VERSIONS if image else KAGGLE_VERSIONS
    out = out or (IMAGE_TASKS_CSV if image else TASKS_CSV)
    rows = []
    for slug in (IMAGE_SLUGS if image else TEXT_SLUGS):
        if metadata_dir is not None:
            meta_path = Path(metadata_dir) / slug.removeprefix("multabench-") / "metadata.json"
        else:
            meta_path = _download(slug) / "metadata.json"
        meta = read_json(meta_path)
        classes = meta.get("num_classes")
        if meta["task_type"] == "reg":
            problem, classes = "regression", ""
        else:
            problem = "binary" if int(classes) == 2 else "multiclass"
        eligible, reason = True, ""
        if problem == "multiclass" and int(classes) > MAX_MULTICLASS_CLASSES:
            eligible, reason = False, f"{classes} classes exceed the {MAX_MULTICLASS_CLASSES}-class cap"
        rows.append({
            "slug": slug, "dataset_id": meta.get("dataset_id") or (IMAGE_REGISTRY_IDS.get(slug, "") if image else ""), "target": meta["target"],
            "task_type": meta["task_type"], "problem_type": problem, "num_rows": meta["num_rows"],
            "num_features": meta["num_features"], "num_classes": classes, "modality": modality,
            "eligible": eligible, "exclusion_reason": reason,
            "kaggle_version": versions[slug],
            **({"image_col": meta["image_col"]} if image else {}),
        })
        print(f"  {slug:40} {meta.get('dataset_id', ''):50} {problem}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} tasks -> {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="corpus directory to write (required unless --write-reference)")
    parser.add_argument("--write-reference", action="store_true",
                        help="rebuild the vendored task list from each slug's metadata.json and exit")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--task-types", nargs="+", default=["classification", "regression"],
                        help="package only tasks of these problem types")
    parser.add_argument("--train-pool-cap", type=int, default=TRAIN_POOL_CAP)
    parser.add_argument("--test-pool-cap", type=int, default=TEST_POOL_CAP)
    parser.add_argument("--train-class-floor", type=int, default=0,
                        help="rows every class keeps in the train pool before the proportional fill")
    parser.add_argument("--test-class-floor", type=int, default=0,
                        help="rows every class keeps in the test pool before the proportional fill")
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many packaged tasks; 0 packages all of them")
    parser.add_argument("--datasets", nargs="+", default=None, help="restrict to these slugs")
    parser.add_argument("--bin-regression", type=int, default=0, metavar="N",
                        help="package each regression task as a classification task with N quantile bins")
    parser.add_argument("--modality", choices=["text", "image"], default="text",
                        help="package the text datasets or the image datasets")
    parser.add_argument("--metadata-dir", type=Path, default=None,
                        help="with --write-reference, read each metadata.json from this folder")
    parser.add_argument("--full-train-sidecar", type=Path, default=None, metavar="CORPUS",
                        help="write each task's whole train split next to the pools of this built corpus")
    args = parser.parse_args()
    if args.write_reference:
        return write_reference(modality=args.modality, metadata_dir=args.metadata_dir)
    if args.full_train_sidecar:
        return write_full_train_sidecars(args.full_train_sidecar)
    if not args.output:
        parser.error("--output is required")
    if args.bin_regression == 1 or args.bin_regression > MAX_MULTICLASS_CLASSES:
        parser.error(f"--bin-regression must be 0 or 2..{MAX_MULTICLASS_CLASSES}")

    import pandas as pd

    image = args.modality == "image"
    versions = IMAGE_KAGGLE_VERSIONS if image else KAGGLE_VERSIONS
    tasks = load_reference(IMAGE_TASKS_CSV if image else None)
    out = Path(args.output)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    entries, skipped = [], []
    for task in tasks.itertuples(index=False):
        if args.limit and len(entries) >= args.limit:
            break
        if args.datasets and task.slug not in args.datasets:
            continue
        problem = str(task.problem_type)
        binned = bool(args.bin_regression) and problem == "regression"
        task_type = "classification" if binned else TASK_TYPE_OF_PROBLEM[problem]
        if not task.eligible:
            skipped.append((task.slug, None, str(task.exclusion_reason)))
            continue
        if task_type not in args.task_types:
            skipped.append((task.slug, None, f"{task_type} outside requested subset"))
            continue
        try:
            download = _download(task.slug)
            frame = pd.read_csv(download / "data.csv")
        except Exception as error:
            skipped.append((task.slug, None, f"{type(error).__name__}: {str(error)[:70]}"))
            print(f"  SKIP  {task.slug}: {type(error).__name__}", flush=True)
            continue
        target = str(task.target)
        if target not in frame.columns:
            skipped.append((task.slug, None, f"target {target!r} absent"))
            continue
        skipped_images = 0
        if image:
            from tabgym.data.images import is_readable_image

            image_col = str(task.image_col)
            if image_col not in frame.columns:
                skipped.append((task.slug, None, f"image column {image_col!r} absent"))
                continue
            # A missing cell stays missing. A file that is absent or unreadable drops its row.
            # Only the rows of a pool get a cached 448 px copy (see below).
            # A cell is a path relative to the dataset folder ("images/x.jpg") or a bare file name.
            def image_path(value, base=Path(download)):
                direct = base / str(value)
                return direct if direct.exists() else base / "images" / str(value)

            readable = {v: is_readable_image(image_path(v)) for v in frame[image_col].dropna().unique()}
            keep = frame[image_col].isna() | frame[image_col].map(lambda v: readable.get(v, False))
            skipped_images = int((~keep).sum())
            frame = frame[keep].reset_index(drop=True)
            markers: dict = {}
            # A column of image paths other than the image column has no files behind it.
            # Its values would reach the prompt as text and name the source dataset.
            dropped_path_columns = path_columns(frame, [image_col, target])
            frame = frame.drop(columns=dropped_path_columns)
        name = task.slug.removeprefix("multabench-")
        for fold in args.folds:
            if args.limit and len(entries) >= args.limit:
                break
            # A binned task draws the split and the pool as its regression task does.
            pool_type = TASK_TYPE_OF_PROBLEM[problem]
            train_idx, test_idx = fold_positions(frame, target, pool_type == "classification", fold)
            seed = args.seed + fold
            train_pos = stratified_positions(frame, train_idx, target, pool_type, args.train_pool_cap, seed,
                                             args.train_class_floor)
            test_pos = stratified_positions(frame, test_idx, target, pool_type, args.test_pool_cap, seed + 1,
                                            args.test_class_floor)
            pool = pd.concat([
                frame.iloc[train_pos].assign(__role__="train"),
                frame.iloc[test_pos].assign(__role__="test"),
            ], ignore_index=True)
            decode_failed_images = 0
            if image:
                from tabgym.data.images import cache_image

                for value in pool[image_col].dropna().unique():
                    if value not in markers:
                        markers[value] = cache_image(image_path(value), out / "images")
                had_image = pool[image_col].notna()
                pool[image_col] = pool[image_col].map(lambda v: v if pd.isna(v) else markers[v])
                # A file can pass verify() and then fail to decode. Its cell becomes
                # missing, and the manifest counts such rows per table.
                decode_failed_images = int((had_image & pool[image_col].isna()).sum())
            if target != "target":
                if "target" in pool.columns:
                    raise ValueError(
                        f"{task.slug}: renaming {target!r} to 'target' would overwrite an "
                        f"existing feature column named 'target'"
                    )
                pool = pool.rename(columns={target: "target"})
            # The rows are drawn under upstream's names, so the pool keeps the
            # same rows; only the names change.
            family = f"mt-{name}-img" if image else f"mt-{name}"
            pool = _correct_labels(family, pool)
            binning = None
            if binned:
                edges = quantile_edges(frame[target].iloc[train_idx], args.bin_regression)
                pool = pool.assign(target=apply_bins(pool["target"], edges))
                family = f"{family}-q{args.bin_regression}"
                binning = {"method": BINNING_METHOD, "requested_bins": args.bin_regression,
                           "n_bins": len(edges) + 1, "edges": edges, "labels": bin_labels(edges),
                           "source_problem_type": problem, "source_target": target}
                problem_of_task = "binary" if len(edges) == 1 else "multiclass"
            else:
                problem_of_task = problem
            task_id = f"{family}-f{fold}"
            relative = f"tasks/{task_id}.parquet"
            pool.to_parquet(out / relative, index=False)
            classes = None if problem_of_task == "regression" else int(pool["target"].nunique())
            entries.append({
                "path": relative, "table_id": task_id, "source_family_id": family,
                "dataset": name, "slug": task.slug, "registry_dataset_id": task.dataset_id, "fold": int(fold),
                "task_type": task_type, "problem_type": problem_of_task, "split_regime": "random",
                "modality": args.modality, "eval_metric": EVAL_METRICS[problem_of_task], "target": "target",
                "kaggle_version": versions[task.slug],
                "train_pool_rows": int(len(train_pos)), "test_pool_rows": int(len(test_pos)),
                "train_split_rows": int(len(train_idx)), "test_split_rows": int(len(test_idx)),
                "row_count": int(len(pool)), "feature_count": int(len(pool.columns) - 2),
                "n_classes": classes,
                "suite": IMAGE_SUITE if image else (BINNED_SUITE if binned else "multabench"),
                **({"image_col": image_col, "skipped_missing_images": skipped_images,
                    "decode_failed_images": decode_failed_images,
                    "dropped_path_columns": dropped_path_columns} if image else {}),
                **({"binning": binning} if binning else {}),
            })
            print(f"  accept {task_id:50} {problem_of_task:10} train {len(train_pos):>5}/{len(train_idx):<6} "
                  f"test {len(test_pos):>4}/{len(test_idx)}", flush=True)

    manifest = {
        "format_version": "multabench-corpus-v2" if image else "multabench-corpus-v1", "kaggle_owner": KAGGLE_OWNER,
        "upstream_repo": UPSTREAM_REPO, "upstream_commit": UPSTREAM_COMMIT,
        "suite": IMAGE_SUITE if image else "multabench",
        "kaggle_versions": dict(versions),
        "modality": args.modality, "n_folds": N_FOLDS, "train_examples": TRAIN_EXAMPLES,
        "max_multiclass_classes": MAX_MULTICLASS_CLASSES, "train_pool_cap": args.train_pool_cap,
        "test_pool_cap": args.test_pool_cap, "train_class_floor": args.train_class_floor,
        "test_class_floor": args.test_class_floor, "seed": args.seed, "bin_regression": args.bin_regression,
        "size": len(entries),
        **({"image_root": "images"} if image else {}),
        "datasets": sorted({e["dataset"] for e in entries}), "tables": entries,
        "skipped": [{"dataset": d, "fold": f, "reason": r} for d, f, r in skipped],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    from tabgym.data.label_corrections import write_correction_marker

    # `_correct_labels` wrote the corrected class names into every task file.
    write_correction_marker(out, [], note="the builder wrote the corrected class names")
    print(f"\npackaged {len(entries)} tasks over {len(manifest['datasets'])} datasets -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
