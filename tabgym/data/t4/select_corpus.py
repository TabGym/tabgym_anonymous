#!/usr/bin/env python
"""Select, decontaminate, and normalize a T4 training corpus.

T4 is ~4M raw web tables with no marked target column. This walks a random
sample, picks a target with the deterministic model-based selector, applies the
same eligibility boundary the registry corpus uses, and writes normalized
parquet plus a frozen manifest.

Two kinds of contamination are handled, because T4 is web-scraped and can
contain copies of benchmark tables:

* internal duplicates -- T4 ships near-identical tables under different content
  hashes, so a schema/shape fingerprint keeps only the first copy; and
* evaluation overlap -- any table whose fingerprint matches a table from an
  evaluation suite is dropped, so training cannot see an evaluation table that
  arrived through a scrape instead of the registry.

The manifest records every accepted table, its selected target, and the reason
each rejected table was rejected, so the corpus is auditable without rerunning.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import warnings
from collections import Counter
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from pathlib import Path

from tabgym.core.ids import stable_id
from tabgym.data.t4.content_overlap import (
    COLUMN_MATCH_THRESHOLD,
    MIN_MATCHING_COLUMNS,
    SKETCH_SIZE,
    OverlapIndex,
    column_sketch,
)
from tabgym.data.t4.eval_fingerprints import (
    column_signatures,
    schema_signature,
)

warnings.filterwarnings("ignore")

# TRAINING eligibility. Deliberately looser than the frozen evaluation boundary,
# because two of its rules exist for evaluation and not for training:
#
#   min_class_rows=64  reserves 32 query rows per class plus a disjoint support
#                      reservoir. A training episode needs one query row and a
#                      K-row support set, so ~K/C rows per class suffices.
#   max_classes=10     applies the project-wide "highly multiclass" exclusion
#                      consistently to the T4 training corpus.
#
# Applying the evaluation boundary to training data rejected 1,995 usable tables
# in 6,000 inspected -- more than the corpus it accepted. Row and feature caps
# are kept: those are real prompt-budget limits.
MIN_ROWS = 64
MAX_ROWS = 250_000
MAX_FEATURES = 30
MAX_CLASSES = 10
MIN_CLASS_ROWS = 8
MIN_CLASS_PREVALENCE = 0.01

#: Quantile bins used when a regression table is repurposed as classification to
#: balance the task mix. Quartiles are roughly balanced by construction, which
#: avoids inventing a rare class.
BIN_COUNT = 4

#: With ``--regression-target-fallback`` a table whose scored target makes it
#: ineligible (too many classes, an identifier-like numeric, a class too small)
#: is retried on the scorer's next-ranked columns for a numeric target that
#: varies and is not an identifier. Such records carry
#: ``task_origin="fallback_numeric_target"`` together with the column the scorer
#: preferred and why it was refused, so a corpus can be restricted to scorer-first
#: targets. Carried by the environment so forked workers and isolated
#: interpreters see the same setting.
REGRESSION_TARGET_FALLBACK_ENV = "T4_REGRESSION_TARGET_FALLBACK"
FALLBACK_TARGET_ORIGIN = "fallback_numeric_target"
#: With ``--classification-target-fallback`` the same retry takes the first
#: next-ranked column that passes the classification rules (2 to MAX_CLASSES
#: classes, each with MIN_CLASS_ROWS rows and MIN_CLASS_PREVALENCE of the table),
#: recorded as ``task_origin="fallback_class_target"``. With both fallbacks on,
#: the higher-ranked eligible column wins.
CLASSIFICATION_TARGET_FALLBACK_ENV = "T4_CLASSIFICATION_TARGET_FALLBACK"
FALLBACK_CLASS_TARGET_ORIGIN = "fallback_class_target"
_FALLBACK_REJECTIONS = frozenset({
    "identifier_like_target", "too_many_classes", "too_few_class_rows",
    "rare_class", "degenerate_target",
})

_SELECTOR = None


def regression_target_fallback_enabled() -> bool:
    return os.environ.get(REGRESSION_TARGET_FALLBACK_ENV) == "1"


def classification_target_fallback_enabled() -> bool:
    return os.environ.get(CLASSIFICATION_TARGET_FALLBACK_ENV) == "1"


def _is_classification_target(series) -> int | None:
    """Class count of a column that passes the classification rules, else None."""

    counts = series.value_counts(dropna=True)
    n_classes = len(counts)
    if n_classes < 2 or n_classes > MAX_CLASSES:
        return None
    if counts.min() < MIN_CLASS_ROWS or counts.min() / counts.sum() < MIN_CLASS_PREVALENCE:
        return None
    return int(n_classes)


def _is_regression_target(series, rows: int):
    """Quantile edges of a numeric, varying, non-identifier target, else None."""

    import numpy as np
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce")
    if float(np.isfinite(numeric.to_numpy(dtype=float)).mean()) <= 0.95:
        return None
    n_classes = int(series.nunique(dropna=True))
    if n_classes <= MAX_CLASSES or n_classes / max(rows, 1) > 0.98:
        return None
    try:
        quantiles = numeric.quantile([i / BIN_COUNT for i in range(1, BIN_COUNT)]).tolist()
        edges = sorted({float(q) for q in quantiles})
    except Exception:
        edges = []
    return edges if len(edges) == BIN_COUNT - 1 else []


def _fallback_target(frame, primary: str, reason: str) -> dict | None:
    """The best-ranked column after the scorer's choice that is an eligible
    target of an enabled fallback kind."""

    import pandas as pd

    rows = len(frame)
    classification = classification_target_fallback_enabled()
    regression = regression_target_fallback_enabled()
    ranked = _selector().score_columns(frame)
    for rank, column in enumerate(ranked.index):
        if column == primary or not str(column).strip():
            continue
        series = frame[column]
        if isinstance(series, pd.DataFrame):
            continue
        provenance = {"target_rank": rank, "primary_target": str(primary), "primary_rejection": reason}
        if classification:
            n_classes = _is_classification_target(series)
            if n_classes is not None:
                return {"target": str(column), "task_type": "classification", "n_classes": n_classes,
                        "bin_edges": None, "task_origin": FALLBACK_CLASS_TARGET_ORIGIN, **provenance}
        if regression:
            edges = _is_regression_target(series, rows)
            if edges is not None:
                return {"target": str(column), "task_type": "regression", "n_classes": None,
                        "bin_edges": edges or None, "task_origin": FALLBACK_TARGET_ORIGIN, **provenance}
    return None


def _selector():
    global _SELECTOR
    if _SELECTOR is None:
        from tabgym.data.t4.target_selection import ModelBasedTargetSelector, TargetConfig

        _SELECTOR = ModelBasedTargetSelector(TargetConfig())
    return _SELECTOR


def reservoir_sample(root: Path, k: int, rng: random.Random) -> tuple[list[str], int]:
    """Uniformly sample k parquet paths in one streaming pass.

    Returns the sample and the number of files walked. The walked count is the
    sampling frame -- without it a manifest records how many paths were kept but
    not what they were drawn from, so the corpus cannot be reproduced or its
    coverage stated.

    T4 holds ~4M files. Materializing and sorting every path costs minutes and
    hundreds of megabytes before any work starts, so the walk is streamed and a
    reservoir keeps memory bounded by k regardless of corpus size.
    """

    reservoir: list[str] = []
    seen = 0
    for path in root.rglob("*.parquet"):
        seen += 1
        text = str(path)
        if len(reservoir) < k:
            reservoir.append(text)
        else:
            index = rng.randrange(seen)
            if index < k:
                reservoir[index] = text
        if seen % 500_000 == 0:
            print(f"  walked {seen:,} files ...", flush=True)
    print(f"  walked {seen:,} files total", flush=True)
    reservoir.sort()
    rng.shuffle(reservoir)
    return reservoir, seen


def fingerprint(columns, row_count: int) -> str:
    """Schema-and-shape identity, stable under column reordering."""

    from hashlib import sha256

    payload = json.dumps(
        {"columns": sorted(str(c).strip().lower() for c in columns), "rows": int(row_count)},
        sort_keys=True,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def inspect(path: str) -> dict:
    """Classify one T4 parquet: eligible with a target, or rejected with a reason."""

    import numpy as np
    import pandas as pd

    from tabgym.data.t4.target_selection import NoTargetCandidatesError

    try:
        frame = pd.read_parquet(path)
    except Exception as error:
        return {"path": path, "reason": f"read_error:{type(error).__name__}"}

    rows, cols = frame.shape
    if rows < MIN_ROWS:
        return {"path": path, "reason": "too_few_rows"}
    if rows > MAX_ROWS:
        return {"path": path, "reason": "too_many_rows"}
    if cols < 2:
        return {"path": path, "reason": "too_few_columns"}
    if cols - 1 > MAX_FEATURES:
        return {"path": path, "reason": "too_many_features"}

    try:
        column, _ = _selector()(frame)
    except NoTargetCandidatesError:
        return {"path": path, "reason": "no_target_candidates"}
    except Exception as error:
        return {"path": path, "reason": f"target_error:{type(error).__name__}"}

    series = frame[column]
    if isinstance(series, pd.DataFrame):
        return {"path": path, "reason": "duplicate_column_name"}
    # A target named only with whitespace renders as: predict " " for the query
    # row. It is also unloadable, because column cleaning strips the name to
    # empty and the lookup then fails -- three such tables killed a 32k
    # materialization after four hours of loading.
    if not str(column).strip():
        return {"path": path, "reason": "blank_target_name"}

    counts = series.value_counts(dropna=True)
    n_classes = len(counts)
    numeric = pd.to_numeric(series, errors="coerce")
    # Finiteness, not merely non-null: notna() counts +/-inf as usable, but a
    # regression target containing infinities cannot become a NormalizedTable.
    # Accepting one here produced a corpus whose split manifest named tables that
    # fail to load, which surfaces much later as a materialization error.
    numeric_frac = float(np.isfinite(numeric.to_numpy(dtype=float)).mean())

    edges, binnable = [], False
    if numeric_frac > 0.95 and n_classes > MAX_CLASSES:
        # A numeric target is only a regression target if it actually varies and
        # is not an identifier: near-unique numerics are almost always row ids.
        if n_classes / max(rows, 1) > 0.98:
            return _rejected_or_fallback(path, frame, column, "identifier_like_target")
        task = "regression"
        # Recorded so the collector can repurpose this table as classification if
        # the classification quota would otherwise go unmet.
        try:
            quantiles = numeric.quantile(
                [i / BIN_COUNT for i in range(1, BIN_COUNT)]
            ).tolist()
            edges = sorted({float(q) for q in quantiles})
            binnable = len(edges) == BIN_COUNT - 1
        except Exception:
            edges, binnable = [], False
    elif n_classes < 2:
        return _rejected_or_fallback(path, frame, column, "degenerate_target")
    elif n_classes > MAX_CLASSES:
        return _rejected_or_fallback(path, frame, column, "too_many_classes")
    elif counts.min() < MIN_CLASS_ROWS:
        return _rejected_or_fallback(path, frame, column, "too_few_class_rows")
    elif counts.min() / counts.sum() < MIN_CLASS_PREVALENCE:
        return _rejected_or_fallback(path, frame, column, "rare_class")
    else:
        task = "classification"

    return _describe(path, frame, {
        "target": str(column), "task_type": task,
        "n_classes": None if task == "regression" else int(n_classes),
        "bin_edges": edges if task == "regression" and binnable else None,
    })


def _rejected_or_fallback(path: str, frame, column, reason: str) -> dict:
    enabled = regression_target_fallback_enabled() or classification_target_fallback_enabled()
    if enabled and reason in _FALLBACK_REJECTIONS:
        fallback = _fallback_target(frame, column, reason)
        if fallback is not None:
            return _describe(path, frame, fallback)
    return {"path": path, "reason": reason}


def _describe(path: str, frame, target: dict) -> dict:
    """The accepted record: the target decision plus the table's identity."""

    rows, cols = frame.shape
    return {
        "path": path, "reason": None, **target,
        "row_count": int(rows), "feature_count": int(cols - 1),
        "fingerprint": fingerprint(frame.columns, rows),
        "schema": schema_signature(frame.columns),
        "column_signatures": column_signatures(frame),
        "column_sketches": [
            sketch for sketch in (
                column_sketch(frame[c].dropna().tolist()) for c in frame.columns
            ) if sketch
        ],
        "columns": [str(c) for c in frame.columns],
    }


class IsolatedWorker:
    """A long-lived interpreter that inspects one table per request.

    A whole-corpus scan meets a crashing parquet about once per 1,700 tables.
    When workers were a ProcessPoolExecutor, each crash broke the pool, which
    discarded the batch in flight, inspected 80 suspects in fresh interpreters
    and respawned every worker: tens of seconds per crash and most of the scan's
    wall time. Here a crash kills one interpreter, is charged to exactly the path
    it was reading, and costs one restart. Forking a warmed worker per table
    would be cheaper still, but pyarrow's thread pool deadlocks the child.
    """

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "tabgym.data.t4.select_corpus", "--worker-loop"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )

    def inspect(self, path: str) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        assert self.proc is not None and self.proc.stdin and self.proc.stdout
        try:
            self.proc.stdin.write(path + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except (BrokenPipeError, OSError):
            line = ""
        if not line:
            code = self.proc.wait()
            self.proc = None
            return {"path": path, "reason": f"worker_crash:{code}"}
        return json.loads(line)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


#: Fingerprint artifacts the workers check candidates against, so the sketch
#: match (about 30 ms per accepted table) runs in the workers rather than in the
#: collector, whose single thread would otherwise cap the scan near 100 tables/s.
EVAL_FINGERPRINTS_ENV = "T4_EVAL_FINGERPRINTS"
#: The row-level index of the full evaluation tables (tabgym/data/t4/row_overlap.py). The
#: sketch gate above misses copies that differ much in size from the evaluation table, and
#: copies of tables with few distinct values (audit of 2026-12-02). A table that passes the
#: sketch gate also goes through this index when it is set.
EVAL_ROW_INDEX_ENV = "T4_EVAL_ROW_INDEX"


def worker_loop() -> None:
    """Serve inspections over stdin/stdout, one path per line, for IsolatedWorker."""

    overlap = build_overlap_index(os.environ.get(EVAL_FINGERPRINTS_ENV, ""))
    rows = None
    if os.environ.get(EVAL_ROW_INDEX_ENV):
        from tabgym.data.t4.row_overlap import RowOverlapIndex

        rows = RowOverlapIndex.load(Path(os.environ[EVAL_ROW_INDEX_ENV]))
    for line in sys.stdin:
        path = line.rstrip("\n")
        if not path:
            continue
        record = inspect(path)
        if record.get("reason") is None and overlap.size:
            hit = overlap.blocking_table(record["schema"], record["column_sketches"])
            if hit is not None:
                blocker, why = hit
                record = {"path": path, "reason": "evaluation_overlap",
                          "blocked_by": blocker, "evidence": why}
        if record.get("reason") is None and rows is not None:
            import pandas as pd

            blocking = [f for f in rows.check(pd.read_parquet(path)) if f.blocks]
            if blocking:
                record = {"path": path, "reason": "evaluation_overlap",
                          "blocked_by": blocking[0].table_id, "evidence": blocking[0].reason}
        sys.stdout.write(json.dumps(record, default=str) + "\n")
        sys.stdout.flush()


def build_overlap_index(path: str) -> OverlapIndex:
    """Load evaluation-table sketches into a matcher, from several artifacts.

    Only entries marked `is_test_set` are loaded. The registry is not a paper
    corpus; non-evaluation registry entries therefore do not define exclusions.
    See docs/tabgym_main_thread.md.
    """

    index = OverlapIndex()
    if not path:
        return index
    for part in str(path).split(","):
        part = part.strip()
        if not part:
            continue
        payload = json.loads(Path(part).read_text())
        for entry in payload["tables"]:
            if not entry.get("is_test_set"):
                continue
            sketches = [
                signature["sketch"]
                for signature in entry.get("columns", ())
                if isinstance(signature, dict) and signature.get("sketch")
            ]
            index.add_table(entry["table_id"], entry.get("schema"), sketches)
    return index


def test_set_signatures(path: str) -> tuple[dict[str, str], dict[str, str]]:
    """Load schema and column signatures for TEST-SET tables only.

    Accepts several comma-separated artifacts, because the suites are
    fingerprinted by different passes: the registry tables and LLMTabBench come
    from one, BeyondArena's eligible datasets from another. Merging here means adding
    a suite does not require regenerating the artifact for the others, which
    costs a re-download of every registered evaluation table.

    Only evaluation suites are filtered out of T4. The registry is not a paper
    corpus; non-evaluation registry entries therefore do not define exclusions.
    See docs/tabgym_main_thread.md.
    """

    if not path:
        return {}, {}
    schema: dict[str, str] = {}
    columns: dict[str, str] = {}
    for part in str(path).split(","):
        part = part.strip()
        if not part:
            continue
        payload = json.loads(Path(part).read_text())
        for entry in payload["tables"]:
            if not entry.get("is_test_set"):
                continue
            schema[entry["schema"]] = entry["table_id"]
            for signature in entry.get("columns", ()):
                # Signatures gained a cardinality field; tolerate the older
                # bare-hash form so an existing fingerprint artifact still loads.
                key = signature["hash"] if isinstance(signature, dict) else signature
                columns[key] = entry["table_id"]
    return schema, columns


def generation_id(args, fingerprint_digests: dict[str, str]) -> tuple[str, dict]:
    """Content address for a T4 corpus: everything that determines its contents.

    "T4, 60k scan, seed 20260817" is not enough to rebuild a corpus. The
    eligibility boundary, the binning policy, the task quotas, the contamination
    artifacts and the code that applied them all change what survives selection,
    and none of them were recorded in a way that could be compared between two
    runs. Two corpora could differ in all of it and be described identically.

    Fingerprint artifacts enter by content digest rather than by path, because a
    path says nothing about which evaluation tables were actually excluded.
    """

    inputs = {
        "root": str(args.root),
        "scan": int(args.scan),
        "seed": int(args.seed),
        "max_classification": int(args.max_classification),
        "max_regression": int(args.max_regression),
        "eligibility": {
            "min_rows": MIN_ROWS, "max_rows": MAX_ROWS,
            "max_features": MAX_FEATURES, "max_classes": MAX_CLASSES,
            "min_class_rows": MIN_CLASS_ROWS,
            "min_class_prevalence": MIN_CLASS_PREVALENCE,
        },
        "binning": {"bin_count": BIN_COUNT},
        "regression_target_fallback": bool(args.regression_target_fallback),
        # Only present when on, so earlier scans keep their generation ids.
        **({"classification_target_fallback": True} if args.classification_target_fallback else {}),
        "contamination_artifacts": fingerprint_digests,
        # Only present when set, so earlier scans keep their generation ids.
        **({"row_overlap_index": _artifact_digests(args.eval_row_index)}
           if getattr(args, "eval_row_index", "") else {}),
        "overlap_policy": {
            "column_match_threshold": COLUMN_MATCH_THRESHOLD,
            "min_matching_columns": MIN_MATCHING_COLUMNS,
            "sketch_size": SKETCH_SIZE,
        },
        "code_commit": _code_commit(),
    }
    return stable_id("t4-corpus-generation", inputs), inputs


def _code_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def _artifact_digests(path: str) -> dict[str, str]:
    """Digest each contamination artifact, so the filter is identified by content."""

    digests: dict[str, str] = {}
    for part in str(path or "").split(","):
        part = part.strip()
        if not part:
            continue
        candidate = Path(part)
        if candidate.exists():
            digests[candidate.name] = sha256(candidate.read_bytes()).hexdigest()[:16]
        else:
            digests[candidate.name] = "MISSING"
    return digests


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--inspect-one":
        print(json.dumps(inspect(sys.argv[2]), default=str))
        return 0
    if sys.argv[1:] == ["--worker-loop"]:
        worker_loop()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="t4_data/parquet")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scan", type=int, default=60_000,
                        help="how many random T4 tables to inspect")
    parser.add_argument("--max-classification", type=int, default=5000)
    parser.add_argument("--max-regression", type=int, default=5000)
    parser.add_argument("--eval-fingerprints", default="",
                        help="comma-separated JSON artifacts of evaluation-table "
                             "fingerprints to exclude")
    parser.add_argument("--eval-row-index", default="",
                        help="row-level index of the full evaluation tables "
                             "(tools/row_overlap_scan.py index); a table that it blocks is left out")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--checkpoint-every", type=int, default=100_000,
                        help="inspected tables between manifest checkpoints (a multiple of 2000)")
    parser.add_argument("--batch-size", type=int, default=5000,
                        help="paths submitted to the worker threads per round")
    parser.add_argument("--regression-target-fallback", action="store_true",
                        help="retry a table whose scored target is ineligible on its next-ranked "
                             "numeric columns; accepted as task_origin=fallback_numeric_target")
    parser.add_argument("--classification-target-fallback", action="store_true",
                        help="retry a table whose scored target is ineligible on its next-ranked "
                             "columns for a class target; accepted as task_origin=fallback_class_target")
    args = parser.parse_args()
    if args.regression_target_fallback:
        os.environ[REGRESSION_TARGET_FALLBACK_ENV] = "1"
    if args.classification_target_fallback:
        os.environ[CLASSIFICATION_TARGET_FALLBACK_ENV] = "1"
    os.environ[EVAL_FINGERPRINTS_ENV] = args.eval_fingerprints
    if args.eval_row_index:
        os.environ[EVAL_ROW_INDEX_ENV] = args.eval_row_index

    root = Path(args.root)
    rng = random.Random(args.seed)
    # Reservoir-sample the walk so the corpus never holds 4M path strings and the
    # scan starts immediately instead of after a full enumeration.
    scan, walked = reservoir_sample(root, args.scan, rng)
    print(f"reservoir-sampled {len(scan):,} candidate tables", flush=True)

    digests = _artifact_digests(args.eval_fingerprints)
    corpus_generation_id, generation_inputs = generation_id(args, digests)
    print(f"corpus generation id: {corpus_generation_id}", flush=True)
    overlap = build_overlap_index(args.eval_fingerprints)
    print(f"test-set exclusion index: {overlap.size} column sketches "
          f"over {len(overlap._schemas)} schemas", flush=True)

    out = Path(args.output)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    reasons: Counter[str] = Counter()
    seen: set[str] = set()
    blocked: list[dict] = []
    accepted: list[dict] = []
    wanted = {"classification": args.max_classification, "regression": args.max_regression}
    taken = Counter()

    def write_manifest(complete: bool) -> None:
        """Persist progress. This host's OOM killer takes long jobs without
        warning, so results must survive a kill rather than living only in
        memory until the scan ends."""

        payload = {
            "format_version": "t4-corpus-v2", "complete": complete,
            # Everything that determines which tables survive selection, hashed
            # so two corpora can be compared rather than merely described.
            "generation_id": corpus_generation_id,
            "generation_inputs": generation_inputs,
            "root": str(root), "seed": args.seed,
            "sampled_paths": len(scan), "total_paths_walked": walked,
            "eligibility": {
                "min_rows": MIN_ROWS, "max_rows": MAX_ROWS,
                "max_features": MAX_FEATURES, "max_classes": MAX_CLASSES,
                "min_class_rows": MIN_CLASS_ROWS,
                "min_class_prevalence": MIN_CLASS_PREVALENCE,
            },
            "evaluation_fingerprint_source": args.eval_fingerprints,
            "accepted_count": len(accepted), "task_mix": dict(taken),
            "bin_count": BIN_COUNT,
            "binned_regression_count": sum(
                1 for t in accepted if t.get("task_origin") == "binned_regression"
            ),
            "blocked_by_test_set": blocked,
            "rejection_reasons": dict(reasons), "tables": accepted,
        }
        tmp = out / "manifest.json.tmp"
        # Compact: a whole-corpus scan accepts hundreds of thousands of tables at
        # about 30 KB each, so the manifest reaches several GB and is rewritten
        # at every checkpoint.
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        tmp.replace(out / "manifest.json")

    done = 0

    def consume(record: dict) -> bool:
        """Fold one inspection result in; True once every quota is met."""

        nonlocal done
        done += 1
        if done % 2000 == 0:
            # Rewriting the manifest is O(accepted); on a whole-corpus scan a
            # 2,000-table checkpoint would spend more time writing than scanning.
            saved = done % args.checkpoint_every == 0
            if saved:
                write_manifest(complete=False)
            print(f"  inspected {done}/{len(scan)}  accepted={len(accepted)} "
                  f"({dict(taken)})" + ("  [saved]" if saved else ""), flush=True)
        reason = record.get("reason")
        if reason == "evaluation_overlap":
            blocked.append({"path": record["path"], "blocked_by": record["blocked_by"],
                            "evidence": record["evidence"]})
        if reason:
            reasons[reason] += 1
            return False
        task = record["task_type"]
        # Balance the task mix. T4 yields roughly twice as much regression as
        # classification, so once the regression quota is met, surplus
        # regression tables with usable quantile edges are repurposed as
        # binned classification rather than discarded. They are marked
        # task_origin="binned_regression" so they can be excluded from any
        # analysis that should not rest on derived tasks.
        if (
            task == "regression"
            and taken["regression"] >= wanted["regression"]
            and taken["classification"] < wanted["classification"]
            and record.get("bin_edges")
        ):
            record["task_type"] = "classification"
            record["task_origin"] = "binned_regression"
            record["n_classes"] = BIN_COUNT
            task = "classification"
        else:
            record.setdefault("task_origin", "native")
        if taken[task] >= wanted[task]:
            reasons[f"quota_full:{task}"] += 1
            return False
        fp = record["fingerprint"]
        if fp in seen:
            reasons["duplicate_table"] += 1
            return False
        seen.add(fp)
        taken[task] += 1
        accepted.append(record)
        if all(taken[t] >= wanted[t] for t in wanted):
            print("  quotas satisfied, stopping early", flush=True)
            return True
        return False


    import threading

    local = threading.local()
    workers: list[IsolatedWorker] = []
    workers_lock = threading.Lock()

    def inspect_in_thread_worker(path: str) -> dict:
        worker = getattr(local, "worker", None)
        if worker is None:
            worker = local.worker = IsolatedWorker()
            with workers_lock:
                workers.append(worker)
        return worker.inspect(path)

    remaining = list(scan)
    finished = False
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while remaining and not finished:
                # Bounded batches keep the pending-future set small; each thread
                # drives one long-lived interpreter (IsolatedWorker).
                batch, remaining = remaining[:args.batch_size], remaining[args.batch_size:]
                futures = {pool.submit(inspect_in_thread_worker, p): p for p in batch}
                for future in as_completed(futures):
                    futures.pop(future)
                    if consume(future.result()):
                        finished = True
                        for pending in futures:
                            pending.cancel()
                        break
    finally:
        for worker in workers:
            worker.close()

    write_manifest(complete=True)

    print(f"\naccepted {len(accepted)} tables: {dict(taken)}")
    print("rejections:")
    for reason, count in reasons.most_common(12):
        print(f"  {reason:32s} {count}")
    print(f"wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
