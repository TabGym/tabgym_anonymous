#!/usr/bin/env python
"""Build the filtered T4 validation set ``t4-validation-v2``.

The old validation set (``t4-corpus-2000/validation-kmix-4-32``) is older than
the content overlap filter, and 29 of its 100 tables match an evaluation table.
This tool selects 100 new T4 tables (50 classification, 50 regression) and
writes them as a packaged corpus. It changes no old artifact.

A table enters the set only if all these rules hold:

- No training corpus holds it. The training universe is every table id in a
  rendered training corpus, plus every table of the manifests that fed them.
  The table has a new path, a new fingerprint and a new schema hash. It shares
  fewer than two column content hashes with the training tables.
- It is not in the old validation set.
- The overlap filter of the training corpora (schema hash and column sketches,
  same thresholds) finds no match in a fingerprint file of ``EVAL_FINGERPRINTS``.
- ``select_corpus.inspect`` accepts it now, with the target of its scan
  (scorer-first target, no fallback, no binned target).
- A regression target has a tail ratio of 100 or less.
- It has at least ``MIN_USABLE_ROWS`` usable rows.

    python tools/make_validation_v2.py index --work DIR
    python tools/make_validation_v2.py select --work DIR
    python tools/make_validation_v2.py report --work DIR

``index`` reads every scan manifest and every rendered training corpus (about
one hour). ``select`` writes ``${TABGYM_ARTIFACT_ROOT}/t4-validation-v2``
(tables, ``manifest.json``, ``split.json``, ``selection.json``). ``report``
does the checks again on the packaged tables and writes
``results/validation-v2/overlap-report.json``.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

# The target selector loads torch. Without this line, each worker opens a CUDA
# context of about 550 MiB on GPU 0 of the box. The tool needs no GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tabgym.core.artifacts import write_json_atomic  # noqa: E402
from tabgym.core.manifests import TableRecord, TableSplitManifest  # noqa: E402
from tabgym.core.targets import TaskType  # noqa: E402
from tools.compose_classification_scale_ladder import EVAL_FINGERPRINTS  # noqa: E402
from tools.regression_target_tails import TAIL_CAP, tail_ratio  # noqa: E402

ROOT = Path.home() / "tabgym-artifacts"
OUTPUT = ROOT / "t4-validation-v2"
REPORT = REPO / "results/validation-v2/overlap-report.json"
SEED = 20261130
PER_TASK = 50
#: The largest support size is 128. A table keeps at least as many rows for
#: queries as the largest support set uses.
MIN_USABLE_ROWS = 256
#: Upper limit of the regression tables with a first-choice target. The scans
#: hold 251,164 such tables and 184,002 with a fallback numeric target (58% and
#: 42%), and the regression corpora rank the two kinds together.
REGRESSION_NATIVE = 29
FORMAT_VERSION = "t4-validation-v2"
OLD_VALIDATION = (ROOT / "t4-scale-2000/manifest.json", ROOT / "t4-scale-2000/split.json")

#: The T4 scans. Each manifest holds the tables that a scan accepted.
SCANS = ["t4_data/corpus-scale/manifest-final.json", "t4_data/corpus-scale/manifest.json",
         *(f"t4_data/corpus-scale-{i}/manifest.json" for i in (2, 3, 4, 5, 6)),
         "t4_data/corpus-scale-7-regression/manifest.json",
         "t4_data/corpus-scale-8-classification/manifest.json",
         "t4_data/corpus-v0-strict/manifest.json"]
#: Manifests of the tables that a training corpus was rendered from.
TRAINING_MANIFEST_GLOBS = ["t4-*/manifest*.json", "t4-primary-exact-v2/*manifest*.json",
                           "scale-end-v1/delta-*/manifest*.json",
                           "scale-end-v1/resampled-*/tables-manifest.json"]
#: Directories that hold rendered or source episodes of a training corpus.
TRAINING_CORPUS_GLOBS = ["scale-end-v1/corpora/*/", "scale-end-v1/delta-*/", "scale-end-v1/resampled-*/*/",
                         "t4-*/", "t4-*/*/", "t4-*/*/*/", "controlled-scale-v1/*/", "controlled-scale-v1/*/*/",
                         "data-source-v1/*/", "data-source-v1/*/*/", "direct-sft-study-v1/*/",
                         "direct-sft-study-v1/*/*/"]
NUMERIC_ID = re.compile(r"t4-\d{6}")


def _stem(entry: dict) -> str:
    return Path(str(entry.get("original_path") or entry["path"])).stem


def _training_manifests() -> list[str]:
    paths: list[str] = []
    for pattern in TRAINING_MANIFEST_GLOBS:
        paths.extend(sorted(glob.glob(str(ROOT / pattern))))
    return [p for p in dict.fromkeys(paths) if not p.startswith(str(OUTPUT))]


# ---------------------------------------------------------------- index


def _slim(path: str) -> list[tuple]:
    try:
        tables = json.loads(Path(path).read_text()).get("tables")
    except (OSError, ValueError):
        return []
    rows = []
    for entry in tables if isinstance(tables, list) else []:
        if not isinstance(entry, dict) or "path" not in entry:
            continue
        hashes = [s["hash"][:16] for s in entry.get("column_signatures") or [] if isinstance(s, dict)]
        rows.append((path, _stem(entry), str(entry.get("original_path") or entry["path"]), entry.get("target"),
                     entry.get("task_type"), entry.get("task_origin", "native"), entry.get("row_count"),
                     entry.get("fingerprint"), entry.get("schema"), hashes))
    print(f"{path}: {len(rows)} tables", flush=True)
    return rows


def _corpus_ids(directory: str) -> set[str]:
    """Table ids of the JSONL files of one corpus directory."""

    command = f"cat {directory}*.jsonl | grep -o '\"table_id\": \\?\"[^\"]*\"' | sort -u"
    out = subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout
    return {line.split('"')[-2] for line in out.splitlines() if line}


def index(work: Path, workers: int) -> None:
    import pandas as pd

    work.mkdir(parents=True, exist_ok=True)
    directories = []
    for pattern in TRAINING_CORPUS_GLOBS:
        directories.extend(d for d in sorted(glob.glob(str(ROOT / pattern)))
                           if glob.glob(d + "*.jsonl") and not d.startswith(str(OUTPUT)))
    with Pool(workers) as pool:
        ids = set().union(*pool.map(_corpus_ids, directories))
        rows = [row for part in pool.map(_slim, [*SCANS, *_training_manifests()]) for row in part]
    with gzip.open(work / "training-table-ids.txt.gz", "wt") as handle:
        handle.write("\n".join(sorted(ids)))
    write_json_atomic(work / "training-corpus-dirs.json", directories)
    columns = ["manifest", "stem", "original_path", "target", "task_type", "task_origin", "row_count",
               "fingerprint", "schema", "column_hashes"]
    pd.DataFrame(rows, columns=columns).to_parquet(work / "accepted-tables.parquet")
    print(f"{len(ids)} training table ids from {len(directories)} corpus directories; {len(rows)} manifest rows")


# ---------------------------------------------------------------- universe


class Universe:
    """The tables that a training corpus holds, by stem, fingerprint, schema and column hash."""

    def __init__(self, work: Path):
        import pandas as pd

        frame = pd.read_parquet(work / "accepted-tables.parquet")
        with gzip.open(work / "training-table-ids.txt.gz", "rt") as handle:
            ids = set(handle.read().split("\n")) - {""}
        self.training_ids = len(ids)
        self.corpus_dirs = json.loads((work / "training-corpus-dirs.json").read_text())
        self.manifests = sorted(set(frame.manifest))
        hashed = {i[3:] for i in ids if i.startswith("t4-") and not NUMERIC_ID.fullmatch(i)}
        is_scan = frame.manifest.isin(SCANS)
        # A numeric id (t4-000123) names a table of a packaged t4-* manifest.
        # Every table of every such manifest is in the universe.
        self.stems = hashed | set(frame[~is_scan].stem)
        used = frame[frame.stem.isin(self.stems)]
        self.fingerprints = set(used.fingerprint.dropna())
        self.schemas = set(used.schema.dropna())
        self.column_hashes = {h for hashes in used.column_hashes for h in hashes}
        self.scans = frame[is_scan]

    def reasons(self, stem: str, fingerprint: str, schema: str, column_hashes: list[str]) -> list[str]:
        found = []
        if stem in self.stems:
            found.append("path")
        if fingerprint in self.fingerprints:
            found.append("fingerprint")
        if schema in self.schemas:
            found.append("schema")
        if sum(1 for h in set(column_hashes) if h[:16] in self.column_hashes) >= 2:
            found.append("column_content")
        return found


def old_validation_stems() -> set[str]:
    manifest = json.loads(OLD_VALIDATION[0].read_text())
    split = json.loads(OLD_VALIDATION[1].read_text())
    held = {r["table_id"] for r in split["records"] if r["split"] == "validation"}
    stems = {_stem(e) for e in manifest["tables"] if f"t4-{Path(e['path']).stem}" in held}
    if len(stems) != len(held):
        raise ValueError(f"old validation split names {len(held)} tables, found {len(stems)}")
    return stems


# ---------------------------------------------------------------- checks

_OVERLAP = None


def _overlap():
    global _OVERLAP
    if _OVERLAP is None:
        from tabgym.data.t4.select_corpus import build_overlap_index

        missing = [str(p) for p in EVAL_FINGERPRINTS if not (REPO / p).exists()]
        if missing:
            raise FileNotFoundError(f"evaluation fingerprints missing: {missing}")
        _OVERLAP = build_overlap_index(",".join(str(REPO / p) for p in EVAL_FINGERPRINTS))
    return _OVERLAP


FALLBACK_ENV = {"fallback_class_target": "T4_CLASSIFICATION_TARGET_FALLBACK",
                "fallback_numeric_target": "T4_REGRESSION_TARGET_FALLBACK"}
#: How a table gets its target. ``native`` is the first choice of the target
#: selector. ``fallback_class_target`` is the class column of a table whose first
#: choice is not an eligible target (classification 512k corpus). ``class_column``
#: is the best-ranked class column of a table whose first choice is a regression
#: target; the manifest records it as ``fallback_class_target`` with its
#: ``primary_target``. ``binned_regression`` is the regression target in four
#: quantile bins (classification corpora from 32k tables up).
#: ``fallback_numeric_target`` is the numeric column of a table whose first
#: choice is not an eligible target (regression corpora).
KINDS = ("native", "fallback_class_target", "fallback_numeric_target", "class_column", "binned_regression")


def check_table(item: dict) -> dict:
    """Inspect one parquet with the current selection code and apply the rules that need its content.

    ``item`` has ``path``, ``kind``, ``task_type`` and ``target``. For
    ``class_column`` and ``binned_regression``, ``primary`` is the regression
    target of the scan and ``task_type`` is ``classification``; a
    ``class_column`` item with no ``target`` takes the column that the selector
    gives.
    """

    import pandas as pd

    from tabgym.data.t4.select_corpus import BIN_COUNT, _fallback_target, inspect
    from tabgym.data.t4.tables import load_packaged_table

    path, kind, task_type, target = item["path"], item["kind"], item["task_type"], item.get("target")
    for name in FALLBACK_ENV.values():
        os.environ.pop(name, None)
    if kind in FALLBACK_ENV:
        os.environ[FALLBACK_ENV[kind]] = "1"
    full = str(REPO / path) if not Path(path).is_absolute() else path
    record = inspect(full)
    out = {"path": path, "kind": kind, "reason": record.get("reason")}
    if out["reason"]:
        return out
    origin, primary, edges = kind, None, None
    if kind in ("native", "fallback_class_target", "fallback_numeric_target"):
        if record["task_type"] != task_type or record["target"] != target:
            return {**out, "reason": "target_changed"}
        class_count = record["n_classes"]
    else:
        primary = item["primary"]
        if record["task_type"] != "regression" or record["target"] != primary:
            return {**out, "reason": "target_changed"}
        if kind == "binned_regression":
            edges = record.get("bin_edges")
            if not edges or len(edges) != BIN_COUNT - 1:
                return {**out, "reason": "no_quantile_bins"}
            target, class_count = primary, BIN_COUNT
        else:
            os.environ[FALLBACK_ENV["fallback_class_target"]] = "1"
            found = _fallback_target(pd.read_parquet(full), primary, "numeric_primary")
            if found is None or (target is not None and found["target"] != target):
                return {**out, "reason": "no_class_column"}
            target, class_count, origin = found["target"], found["n_classes"], "fallback_class_target"
    blocked = _overlap().blocking_table(record.get("schema"), record["column_sketches"])
    if blocked is not None:
        return {**out, "reason": "evaluation_overlap", "blocked_by": list(blocked)}
    try:
        table, _ = load_packaged_table(
            {"path": full, "target": target, "task_type": task_type, "bin_edges": edges}, Path("/"))
    except Exception as error:
        return {**out, "reason": f"load_error:{type(error).__name__}"}
    usable = len(table.row_ids)
    if usable < MIN_USABLE_ROWS:
        return {**out, "reason": "too_few_usable_rows"}
    ratio = None
    if task_type == "regression":
        ratio = tail_ratio(pd.read_parquet(full, columns=[target])[target])
        if ratio is None or ratio > TAIL_CAP:
            return {**out, "reason": "target_tail"}
        class_count = None
    elif int(table.target.nunique()) != class_count:
        return {**out, "reason": "class_count_changed"}
    return {**out, "task_type": task_type, "target": target, "primary_target": primary,
            "row_count": record["row_count"], "usable_rows": usable, "feature_count": record["feature_count"],
            "n_classes": class_count, "bin_edges": edges, "fingerprint": record["fingerprint"],
            "schema": record["schema"], "column_hashes": [s["hash"] for s in record["column_signatures"]],
            "columns": record["columns"], "tail_ratio": ratio, "task_origin": origin}


def _rank(stem: str) -> str:
    return hashlib.sha256(f"{SEED}:{stem}".encode()).hexdigest()


# ---------------------------------------------------------------- census

CENSUS_PHASES = (("classification", "native"), ("classification", "fallback_class_target"),
                 ("regression", "native"), ("regression", "fallback_numeric_target"))


def _census_row(item: dict) -> dict:
    result = check_table(item)
    result.pop("columns", None)
    return {**result, "stem": item["stem"]}


def census(work: Path, workers: int) -> None:
    """Check every eligible scan table that no training corpus holds. A stopped run continues."""

    universe = Universe(work)
    scans = universe.scans.drop_duplicates(["stem", "task_type", "target"])
    free = scans[~scans.stem.isin(universe.stems) & ~scans.fingerprint.isin(universe.fingerprints)
                 & (scans.row_count >= MIN_USABLE_ROWS)]
    (work / "census").mkdir(exist_ok=True)
    for task_type, origin in CENSUS_PHASES:
        frame = free[(free.task_type == task_type) & (free.task_origin == origin)].drop_duplicates("stem")
        path = work / "census" / f"{task_type}-{origin}.jsonl"
        done = {json.loads(line)["stem"] for line in path.read_text().splitlines()} if path.exists() else set()
        todo = [{"path": r.original_path, "kind": origin, "task_type": task_type, "target": r.target, "stem": r.stem}
                for r in frame.itertuples() if r.stem not in done]
        with Pool(workers) as pool, path.open("a") as handle:
            for result in pool.imap_unordered(_census_row, todo, chunksize=4):
                if not result["reason"]:
                    result["training"] = universe.reasons(
                        result["stem"], result["fingerprint"], result["schema"], result.pop("column_hashes"))
                handle.write(json.dumps(result) + "\n")
                handle.flush()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        clean = sum(1 for r in rows if not r["reason"] and not r["training"])
        print(f"{task_type} {origin}: {len(rows)} tables, {dict(Counter(r['reason'] or 'ok' for r in rows))}, "
              f"{clean} with no training match", flush=True)


def census_counts(work: Path) -> dict:
    counts = {}
    for task_type, origin in CENSUS_PHASES:
        rows = [json.loads(line) for line in (work / "census" / f"{task_type}-{origin}.jsonl").read_text().splitlines()]
        passed = [r for r in rows if not r["reason"]]
        counts[f"{task_type}/{origin}"] = {
            "unused_tables_checked": len(rows),
            "rejections": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "pass_the_rules": len(passed),
            "training_match": dict(Counter(",".join(r["training"]) for r in passed if r["training"])),
            "clean": sum(1 for r in passed if not r["training"])}
    return counts


# ---------------------------------------------------------------- select


def _clean(work: Path, task_type: str, origin: str) -> list[dict]:
    rows = [json.loads(line) for line in (work / "census" / f"{task_type}-{origin}.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not r["reason"] and not r["training"]]
    return sorted(rows, key=lambda r: _rank(r["stem"]))


def select(work: Path, workers: int) -> None:
    if (OUTPUT / "manifest.json").exists():
        raise SystemExit(f"{OUTPUT} exists; this tool does not write a finished set again")
    universe = Universe(work)
    native = _clean(work, "regression", "native")
    # The regression corpora take first-choice and fallback numeric targets in one ranking.
    regression = sorted(native + _clean(work, "regression", "fallback_numeric_target"),
                        key=lambda r: _rank(r["stem"]))
    origin_of = {r["stem"]: "native" for r in native}
    classification = {origin: _clean(work, "classification", origin)
                      for origin in ("native", "fallback_class_target")}
    # Every check that a step can need, done one time.
    items = [{"path": r["path"], "kind": origin, "task_type": "classification", "target": r["target"]}
             for origin, rows in classification.items() for r in rows]
    for row in regression:
        items.append({"path": row["path"], "kind": "class_column", "task_type": "classification",
                      "primary": row["target"]})
        items.append({"path": row["path"], "kind": origin_of.get(row["stem"], "fallback_numeric_target"),
                      "task_type": "regression", "target": row["target"]})
        if row["stem"] in origin_of:
            items.append({"path": row["path"], "kind": "binned_regression", "task_type": "classification",
                          "primary": row["target"]})
    with Pool(workers) as pool:
        checked = {(item["path"], item["kind"]): result for item, result in zip(items, pool.map(check_table, items))}

    def assemble(native_regression: int) -> tuple[list[dict], Counter]:
        chosen: list[dict] = []
        skipped: Counter = Counter()
        used: set[str] = set()

        def count(task_type: str) -> int:
            return sum(1 for t in chosen if t["task_type"] == task_type)

        def take(row: dict, kind: str, task_type: str, limit: int = PER_TASK) -> None:
            """Add a table unless a rule fails or a selected table has its schema or two of its columns."""

            if row["stem"] in used or count(task_type) >= limit:
                return
            result = checked[(row["path"], kind)]
            if result["reason"]:
                skipped[f"{kind}:{result['reason']}"] += 1
                return
            if universe.reasons(row["stem"], result["fingerprint"], result["schema"], result["column_hashes"]):
                skipped[f"{kind}:training_match"] += 1
                return
            hashes = set(result["column_hashes"])
            for other in chosen:
                if other["schema"] == result["schema"] or len(hashes & set(other["column_hashes"])) >= 2:
                    skipped[f"{kind}:copy_of_selected_table"] += 1
                    return
            chosen.append({**result, "stem": row["stem"]})
            used.add(row["stem"])

        # 1. Classification tables of the scans: first-choice targets, then fallback class targets.
        for origin, rows in classification.items():
            for row in rows:
                take(row, origin, "classification")
        # 2. Class columns of the clean regression tables.
        for row in regression:
            take(row, "class_column", "classification")
        # 3. First-choice regression targets for the regression half.
        for row in native:
            take(row, "native", "regression", native_regression)
        # 4. Binned first-choice regression targets fill the classification half.
        for row in native:
            take(row, "binned_regression", "classification")
        # 5. Fallback numeric targets fill the regression half.
        for row in regression:
            take(row, origin_of.get(row["stem"], "fallback_numeric_target"), "regression")
        return chosen, skipped

    # The clean first-choice regression tables serve the regression half and the
    # binned targets of the classification half. Take the largest regression
    # share, up to the share of the scans, that leaves 50 classification tables.
    for native_regression in range(REGRESSION_NATIVE, -1, -1):
        chosen, skipped = assemble(native_regression)
        mix = Counter(t["task_type"] for t in chosen)
        if mix["classification"] >= PER_TASK and mix["regression"] >= PER_TASK:
            break
    else:
        raise SystemExit(f"the rules give {dict(mix)} tables: {dict(skipped)}")
    origins = Counter(f"{t['task_type']}/{t['kind']}" for t in chosen)
    print(dict(origins), dict(skipped), flush=True)

    (OUTPUT / "tables").mkdir(parents=True)
    tables, records = [], []
    for entry in sorted(chosen, key=lambda t: (t["task_type"], _rank(t["stem"]))):
        stem = entry.pop("stem")
        entry.pop("reason")
        shutil.copy2(REPO / entry["path"], OUTPUT / "tables" / f"{stem}.parquet")
        table_id = f"t4-{stem}"
        tables.append({**entry, "table_id": table_id, "original_path": entry["path"],
                       "path": f"tables/{stem}.parquet"})
        task = TaskType.CLASSIFICATION if entry["task_type"] == "classification" else TaskType.REGRESSION
        records.append(TableRecord(table_id=table_id, source_family_id=table_id, task_type=task,
                                   split="validation", row_count=entry["usable_rows"],
                                   feature_count=entry["feature_count"], class_count=entry["n_classes"]))
    write_json_atomic(OUTPUT / "manifest.json", {
        "format_version": FORMAT_VERSION, "seed": SEED, "path_root": "relative-to-archive",
        "task_mix": dict(Counter(t["task_type"] for t in tables)), "target_kinds": dict(origins),
        "min_usable_rows": MIN_USABLE_ROWS, "tail_cap": TAIL_CAP,
        "evaluation_fingerprint_sources": [str(p) for p in EVAL_FINGERPRINTS], "tables": tables})
    split = TableSplitManifest.build(records, seed=SEED, generation_version=FORMAT_VERSION)
    write_json_atomic(OUTPUT / "split.json", split.to_dict())
    write_json_atomic(OUTPUT / "selection.json", {
        "seed": SEED, "target_kinds": dict(origins), "skipped": dict(skipped),
        "census": census_counts(work), "training_table_ids": universe.training_ids,
        "training_universe_tables": len(universe.stems), "training_corpus_dirs": universe.corpus_dirs,
        "manifests": universe.manifests, "split_manifest_id": split.manifest_id})
    print(f"wrote {OUTPUT}: {len(tables)} tables, {split.manifest_id}")


# ---------------------------------------------------------------- report


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def report(work: Path, workers: int) -> None:
    universe = Universe(work)
    old = old_validation_stems()
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    items = [{"path": str(OUTPUT / t["path"]), "kind": t["kind"], "task_type": t["task_type"],
              "target": t["target"], "primary": t["primary_target"]} for t in manifest["tables"]]
    with Pool(workers) as pool:
        results = pool.map(check_table, items)
    rows, matches = [], []
    for table, result in zip(manifest["tables"], results):
        stem = Path(table["path"]).stem
        problems = []
        if result["reason"]:
            problems.append(result["reason"])
        else:
            problems.extend(f"training_{r}" for r in universe.reasons(
                stem, result["fingerprint"], result["schema"], result["column_hashes"]))
        if stem in old:
            problems.append("old_validation")
        rows.append({"table_id": table["table_id"], "task_type": table["task_type"], "target_kind": table["kind"],
                     "usable_rows": result.get("usable_rows"), "tail_ratio": result.get("tail_ratio"),
                     "problems": problems})
        if problems:
            matches.append({"table_id": table["table_id"], "problems": problems,
                            "blocked_by": result.get("blocked_by")})
    schemas = Counter(r["schema"] for r in results if not r["reason"])
    payload = {
        "validation_set": "t4-validation-v2", "seed": manifest["seed"],
        "tables_checked": len(rows), "task_mix": manifest["task_mix"], "target_kinds": manifest["target_kinds"],
        "matches": len(matches), "matched_tables": matches,
        "checks": {
            "evaluation_overlap": {
                "method": "schema hash and column sketches (tabgym/data/t4/content_overlap.py)",
                "fingerprint_files": {str(p): _digest(REPO / p) for p in EVAL_FINGERPRINTS},
                "evaluation_column_sketches": _overlap().size,
                "matches": sum("evaluation_overlap" in m["problems"] for m in matches)},
            "training_corpora": {
                "method": "path, fingerprint, schema hash, and two or more equal column content hashes",
                "training_table_ids": universe.training_ids,
                "training_universe_tables": len(universe.stems),
                "rendered_corpus_directories": len(universe.corpus_dirs),
                "table_manifests": len(universe.manifests),
                "matches": sum(any(p.startswith("training_") for p in m["problems"]) for m in matches)},
            "old_validation_set": {"tables": len(old),
                                   "matches": sum("old_validation" in m["problems"] for m in matches)},
            "selection_rules": {
                "min_usable_rows": MIN_USABLE_ROWS, "regression_tail_cap": TAIL_CAP,
                "tables_with_a_schema_of_another_table": sum(n - 1 for n in schemas.values()),
                "matches": sum(any(not p.startswith("training_") and p not in ("evaluation_overlap", "old_validation")
                                   for p in m["problems"]) for m in matches)},
        },
        "unused_eligible_tables": census_counts(work),
        "tables": rows,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(REPORT, payload)
    print(f"{REPORT}: {len(rows)} tables checked, {len(matches)} matches")
    if matches:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("index", "census", "select", "report"))
    parser.add_argument("--work", type=Path, required=True, help="directory of the index files")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    {"index": index, "census": census, "select": select, "report": report}[args.command](args.work, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
