"""Audit the targets that the T4 scorer selects.

The TabuLa scorer reads the summary statistics of one column. It never reads
the column name or the other columns, so it cannot know if the rest of the
table predicts the column or if the column means anything. This module
measures both on the tables of the 1k rung.

`learnability` fits a small GBDT to every eligible classification column of
each table and records its cross-validated ROC AUC, so the selected target
can be compared with the best alternative column. `judge` asks Gemini, from
the schema and a few rows, if the selected column is a sensible prediction
target and which column it would choose. `summary` reduces both files to the
numbers the paper reports.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tabgym.data.t4.select_corpus import MAX_FEATURES, _is_classification_target
from tabgym.data.t4.tables import _clean_columns
from tabgym.core.paths import resolve_artifact_path as expand_path

AUDIT_SEED = 20261014
#: Rows sampled from a table before the cross-validated fits.
FIT_ROWS = 4000
FOLDS = 5
#: A column whose cross-validated AUC is at or above this is treated as leaked:
#: another column determines it.
LEAK_AUC = 0.995
JUDGE_MODEL = "gemini-3.8-flash"
JUDGE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
JUDGE_ROWS = 3
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "sensible": {"type": "boolean"},
        "best_target": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["sensible", "best_target", "reason"],
}


def load_frame(entry: dict) -> pd.DataFrame:
    """The table of a manifest entry with the cleaned column names."""

    frame = pd.read_parquet(entry["path"])
    _clean_columns(frame)
    return frame


def eligible_columns(frame: pd.DataFrame) -> dict[str, int]:
    """The classification-eligible columns and their class counts."""

    found = {}
    for column in frame.columns:
        series = frame[column]
        try:
            n_classes = _is_classification_target(series)
        except TypeError:
            continue
        if n_classes is not None:
            found[str(column)] = n_classes
    return found


def _encode_features(frame: pd.DataFrame) -> np.ndarray:
    """Ordinal codes for every column; numbers stay numbers."""

    columns = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
        else:
            # to_numeric on an object column of mixed values can crash the
            # interpreter; strings never do.
            numeric = pd.to_numeric(series.astype(str).where(series.notna(), None), errors="coerce")
        if numeric.notna().mean() >= 0.9:
            columns.append(numeric.to_numpy(dtype=float))
        else:
            codes = pd.Series(series.astype(str).where(series.notna(), None)).astype("category").cat.codes
            columns.append(codes.to_numpy(dtype=float).copy())
            columns[-1][codes.to_numpy() < 0] = np.nan
    return np.column_stack(columns) if columns else np.zeros((len(frame), 0))


def column_auc(frame: pd.DataFrame, target: str, seed: int = AUDIT_SEED) -> float | None:
    """Cross-validated macro OVR ROC AUC of a GBDT that predicts `target` from the rest."""

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    rows = frame[frame[target].notna()]
    if len(rows) > FIT_ROWS:
        rows = rows.sample(FIT_ROWS, random_state=seed)
    labels = pd.Series(rows[target].astype(str)).astype("category").cat.codes.to_numpy()
    n_classes = int(labels.max()) + 1
    if n_classes < 2 or np.bincount(labels).min() < FOLDS:
        return None
    features = _encode_features(rows.drop(columns=[target]))
    if features.shape[1] == 0:
        return None
    scores = np.zeros((len(rows), n_classes))
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in splitter.split(features, labels):
        model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=4,
                              verbosity=0, random_state=seed)
        model.fit(features[train], labels[train])
        probabilities = model.predict_proba(features[test])
        present = model.classes_
        scores[np.ix_(test, present)] = probabilities
    if n_classes == 2:
        return float(roc_auc_score(labels, scores[:, 1]))
    return float(roc_auc_score(labels, scores, multi_class="ovr", average="macro"))


def audit_table(entry: dict, scorer, max_columns: int = MAX_FEATURES) -> dict[str, Any]:
    """Learnability of the selected target and of every eligible alternative."""

    frame = load_frame(entry)
    selected = str(entry["target"]).strip()
    if selected not in frame.columns:
        selected = str(frame.columns[0])
    edges = entry.get("bin_edges")
    if edges:
        # A binned numeric target is audited as the classes the corpus trained
        # on: the quantile edges frozen at selection, as tabgym/data/t4/tables.py cuts them.
        numeric = pd.to_numeric(frame[selected], errors="coerce")
        frame[selected] = pd.cut(numeric, bins=[float("-inf"), *edges, float("inf")],
                                 labels=[f"q{i + 1}" for i in range(len(edges) + 1)]).astype(object)
    scores = scorer.score_columns(frame)
    eligible = eligible_columns(frame)
    eligible.setdefault(selected, int(frame[selected].nunique(dropna=True)))
    ranked = [c for c in scores.index.astype(str) if c in eligible]
    ranked += [c for c in eligible if c not in ranked]
    columns = []
    for column in ranked[:max_columns]:
        auc = column_auc(frame, column)
        columns.append({
            "column": column, "scorer": float(scores.get(column, float("nan"))),
            "n_classes": eligible[column], "auc": auc,
            "majority": float(frame[column].value_counts(normalize=True, dropna=True).iloc[0]),
        })
    aucs = {c["column"]: c["auc"] for c in columns if c["auc"] is not None}
    selected_auc = aucs.get(selected)
    alternatives = {c: a for c, a in aucs.items() if c != selected}
    best_alternative = max(alternatives, key=alternatives.get) if alternatives else None
    return {
        "table_id": entry["table_id"], "path": entry["path"], "binned": bool(edges), "rows": int(len(frame)),
        "n_columns": int(frame.shape[1]), "n_eligible": len(eligible),
        "selected": selected, "selected_auc": selected_auc,
        "selected_auc_rank": (sorted(aucs.values(), reverse=True).index(selected_auc) + 1
                              if selected_auc is not None else None),
        "best_alternative": best_alternative,
        "best_alternative_auc": alternatives.get(best_alternative),
        "columns": columns,
    }


_SCORER = None


def _audit_in_child(entry: dict) -> dict:
    """Audit one table in this (forked) process; the scorer loads once per process."""

    global _SCORER
    if _SCORER is None:
        from tabgym.data.t4.target_selection import ModelBasedTargetSelector, TargetConfig

        _SCORER = ModelBasedTargetSelector(TargetConfig())
    started = time.perf_counter()
    try:
        record = audit_table(entry, _SCORER)
    except Exception as exc:  # one bad table must not stop the audit
        record = {"table_id": entry["table_id"], "path": entry["path"], "error": repr(exc)}
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


def run_learnability(manifest: Path, output: Path, limit: int | None = None,
                     workers: int = 8, shard: int = 0, shards: int = 1) -> None:
    """Audit every table of the manifest; resume from the rows already written.

    With ``shards`` > 1, this process audits only the tables whose position in
    the manifest is ``shard`` modulo ``shards``, so several hosts can split one
    manifest and write one output file each.

    Each table runs in a worker process. A worker that the interpreter kills
    (a segfault in a C extension on an odd column) is recorded as an error for
    its table and replaced, so the audit finishes.
    """

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    tables = json.loads(manifest.read_text())["tables"]
    if limit:
        tables = tables[:limit]
    tables = tables[shard::shards]
    done = set()
    if output.exists():
        done = {json.loads(line)["table_id"] for line in output.read_text().splitlines() if line}
    pending = [e for e in tables if e["table_id"] not in done]
    total = len(tables)
    finished = len(done)
    with output.open("a") as handle:
        while pending:
            batch, pending = pending[:workers * 4], pending[workers * 4:]
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
                futures = {pool.submit(_audit_in_child, e): e for e in batch}
                written = set()
                for future, entry in futures.items():
                    try:
                        record = future.result()
                    except BrokenProcessPool:
                        record = {"table_id": entry["table_id"], "path": entry["path"],
                                  "error": "worker crashed", "seconds": None}
                        # The pool is dead. Every table of the batch that has no
                        # row yet runs again, the finished ones included: their
                        # results died with the pool.
                        written.add(future)
                        pending = [e for f, e in futures.items() if f not in written] + pending
                        handle.write(json.dumps(record) + "\n")
                        handle.flush()
                        finished += 1
                        break
                    written.add(future)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    finished += 1
                    print(f"[{finished}/{total}] {entry['table_id']} {record.get('selected')} "
                          f"auc={record.get('selected_auc')} best={record.get('best_alternative_auc')} "
                          f"{record['seconds']}s", flush=True)


def judge_prompt(frame: pd.DataFrame, selected: str, rows: int = JUDGE_ROWS,
                 choices: list[str] | None = None) -> str:
    """The question for the judge: schema, a few rows, the selected target.

    With `choices`, the judge picks the best target among those columns only,
    which are the columns that pass the classification rules; that pick
    defines the judge-chosen arm of the target study.
    """

    sample = frame.head(rows).copy()
    for column in sample.columns:
        sample[column] = sample[column].astype(str).str.slice(0, 60)
    lines = ["A web table has these columns:", *(f"- {column}" for column in frame.columns)]
    lines.append("")
    lines.append(f"The first {len(sample)} rows:")
    lines.append(sample.to_csv(index=False).strip())
    lines.append("")
    if choices is not None:
        lines.append(
            "Only these columns can be the target of a classification task (2 to 10 classes, "
            "each with enough rows): " + ", ".join(f'"{c}"' for c in choices) + ". "
            f'An automatic procedure chose "{selected}". Answer as JSON. '
            '"best_target": the column among these that a data scientist would most want to '
            "predict from the other columns (a meaningful outcome; not an identifier, not a "
            "value that another column states directly, not an experimental condition). "
            '"sensible": true if the chosen column is such a target. "reason": one sentence.'
        )
        return "\n".join(lines)
    lines.append(
        f'An automatic procedure chose the column "{selected}" as the prediction target '
        "of a classification task built from this table. Answer as JSON. "
        '"sensible": true if a data scientist would accept this column as a reasonable '
        "thing to predict from the other columns (a meaningful outcome, not an identifier, "
        "not a value that another column states directly, not a free-form note). "
        '"best_target": the column you would choose as the target, which may be the same '
        'column. "reason": one sentence.'
    )
    return "\n".join(lines)


def ask_judge(prompt: str, *, api_key: str, model: str = JUDGE_MODEL,
              base_url: str = JUDGE_BASE_URL, timeout: float = 120.0,
              max_attempts: int = 6, choices: list[str] | None = None) -> dict[str, Any]:
    """One structured judgement, with retries on transient failures."""

    from tabgym.benchmark.episode_api import _response_text, _session

    schema = json.loads(json.dumps(JUDGE_SCHEMA))
    if choices is not None:
        schema["properties"]["best_target"]["enum"] = list(choices)
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
            "thinkingConfig": {"thinkingLevel": "low"},
        },
    }
    endpoint = f"{base_url.rstrip('/')}/models/{model}:generateContent"
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            response = _session().post(endpoint, headers={"x-goog-api-key": api_key,
                                                          "Content-Type": "application/json"},
                                       json=body, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("retry-after")
                time.sleep((float(retry_after) if retry_after else min(60.0, 2.0 ** attempt))
                           + random.random())
                last_error = RuntimeError(f"transient {response.status_code}: {response.text[:300]}")
                continue
            response.raise_for_status()
            payload = response.json()
            verdict = json.loads(_response_text(payload))
            usage = payload.get("usageMetadata") or {}
            verdict["usage"] = {key: usage.get(key) for key in
                                ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")}
            return verdict
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            time.sleep(1.0 + random.random())
    raise RuntimeError(f"judge failed after {max_attempts} attempts: {last_error}")


def _judge_one(entry: dict, api_key: str, model: str, constrained: bool) -> dict:
    """Load one table, ask the judge, and return its record."""

    frame = load_frame(entry)
    selected = str(entry["target"]).strip()
    choices = None
    if constrained:
        choices = sorted(eligible_columns(frame))
        if selected not in choices:
            choices.append(selected)
    prompt = judge_prompt(frame, selected, choices=choices)
    try:
        verdict = ask_judge(prompt, api_key=api_key, model=model, choices=choices)
    except Exception as exc:
        verdict = {"error": repr(exc)}
    record = {"table_id": entry["table_id"], "selected": selected, "model": model,
              "columns": [str(c) for c in frame.columns], "choices": choices, **verdict}
    record["best_target_known"] = record.get("best_target") in record["columns"]
    record["agrees"] = record.get("best_target") == selected
    return record


def run_judge(manifest: Path, output: Path, sample: int, api_key: str, model: str,
              constrained: bool = False, concurrency: int = 1, limit: int | None = None) -> None:
    """Judge a seeded sample of tables; resume from the rows already written.

    ``concurrency`` requests run at once. ``limit`` stops after that many new
    tables, for a probe of the rate and the cost before a full run.
    """

    from concurrent.futures import ThreadPoolExecutor, as_completed

    tables = json.loads(manifest.read_text())["tables"]
    rng = random.Random(AUDIT_SEED)
    chosen = tables if sample >= len(tables) else rng.sample(tables, sample)
    done = set()
    if output.exists():
        done = {json.loads(line)["table_id"] for line in output.read_text().splitlines() if line}
    pending = [e for e in chosen if e["table_id"] not in done]
    if limit is not None:
        pending = pending[:limit]
    finished = len(done)
    with output.open("a") as handle, ThreadPoolExecutor(concurrency) as pool:
        futures = {pool.submit(_judge_one, e, api_key, model, constrained): e for e in pending}
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as exc:  # a table that fails to load is recorded, not retried
                record = {"table_id": futures[future]["table_id"], "selected": None, "error": repr(exc)}
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            finished += 1
            print(f"[{finished}/{len(chosen)}] {record['table_id']} {record['selected']!r} "
                  f"sensible={record.get('sensible')} best={record.get('best_target')!r}", flush=True)


ARMS = ("scorer", "random", "judge", "most-learnable", "least-learnable")


def arm_targets(record: dict, judge: dict | None, rng: random.Random) -> dict[str, str]:
    """The target of every arm for one audited table.

    `scorer` is the selected column. `random` is a seeded draw among the
    eligible columns. `judge` is the constrained judge's pick, or the selected
    column when the judge gave none. `most-learnable` and `least-learnable`
    take the highest and the lowest cross-validated AUC among the audited
    eligible columns. A table whose audit failed keeps the selected column in
    every arm, so every arm trains on the same tables.
    """

    selected = record["selected"]
    if "error" in record:
        return dict.fromkeys(ARMS, selected)
    columns = [c for c in record["columns"] if c["auc"] is not None]
    names = [c["column"] for c in columns] or [selected]
    by_auc = sorted(columns, key=lambda c: c["auc"])
    judged = (judge or {}).get("best_target")
    return {
        "scorer": selected,
        "random": rng.choice(names),
        "judge": judged if judged in names or judged == selected else selected,
        "most-learnable": by_auc[-1]["column"] if by_auc else selected,
        "least-learnable": by_auc[0]["column"] if by_auc else selected,
    }


def _loader_classes(frame: pd.DataFrame, target: str, edges: list | None) -> int:
    """Classes of `target` as `tabgym/data/t4/tables.py` loads them: a binned
    target cut at its edges, rows with a missing or blank label left out."""

    series = frame[target]
    if edges:
        series = pd.cut(pd.to_numeric(series, errors="coerce"), bins=[float("-inf"), *edges, float("inf")],
                        labels=[f"q{i + 1}" for i in range(len(edges) + 1)]).astype(str)
    kept = series[series.notna() & series.astype(str).str.strip().ne("")]
    return int(kept.nunique())


def _arm_entries(entry: dict, record: dict, judge: dict | None, seed: int) -> tuple[dict, dict] | None:
    """The manifest entry of one table under every arm, and which arms changed its target.

    An entry holds only what the split and the materializer read. A binned
    target keeps its frozen edges in every arm that keeps it as the target.
    Returns None when any arm's target has fewer than two classes once the
    loader drops blank labels: the materializer would skip that table, and
    every arm keeps the same tables.
    """

    targets = arm_targets(record, judge, random.Random(f"{seed}-{entry['table_id']}"))
    frame = load_frame(entry)
    rows, columns = frame.shape
    edges = entry.get("bin_edges")
    entries, changed = {}, {}
    for arm, target in targets.items():
        if target not in frame.columns:
            target = record["selected"]
        keeps = target == record["selected"]
        arm_edges = edges if keeps and edges else None
        n_classes = _loader_classes(frame, target, arm_edges)
        if n_classes < 2:
            return None
        entries[arm] = {
            "path": entry["path"], "original_path": entry.get("original_path"), "target": target,
            "task_type": "classification", "n_classes": n_classes, "bin_edges": arm_edges,
            "task_origin": "binned_regression" if arm_edges else "native",
            "row_count": int(rows), "feature_count": int(columns - 1),
            "columns": [str(c) for c in frame.columns],
            "table_id": entry["table_id"], "source": f"t4-target-{arm}",
        }
        changed[arm] = not keeps
    return entries, changed


def _arm_entries_star(job: tuple) -> tuple[dict, dict] | None:
    try:
        result = _arm_entries(*job)
    except Exception as exc:  # a table that no longer loads is left out of every arm
        print(f"arms: {job[0]['table_id']} left out: {exc!r}", flush=True)
        return None
    if result is None:
        print(f"arms: {job[0]['table_id']} left out: an arm's target has fewer than two classes", flush=True)
    return result


def write_arms(manifest: Path, learnability: list[Path] | Path, judge: Path, output: Path,
               workers: int = 1) -> dict[str, Any]:
    """One `t4-corpus-v2` manifest per arm, over the same tables with the arm's target.

    ``learnability`` is one file or the files of a sharded audit. The random
    arm draws each table's column from a generator seeded by the table id, so
    the arms do not depend on the order or the number of workers.
    """

    from concurrent.futures import ProcessPoolExecutor

    tables = json.loads(manifest.read_text())["tables"]
    paths = [learnability] if isinstance(learnability, Path) else list(learnability)
    records = {r["table_id"]: r for path in paths for r in _records(path)}
    judged = {r["table_id"]: r for r in _records(judge)} if judge.exists() else {}
    jobs = []
    for entry in tables:
        record = dict(records.get(entry["table_id"]) or {"error": "not audited"})
        record.setdefault("selected", str(entry["target"]).strip())
        jobs.append((entry, record, judged.get(entry["table_id"]), AUDIT_SEED))
    entries: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    changed = dict.fromkeys(ARMS, 0)
    left_out = 0
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(_arm_entries_star, jobs, chunksize=64):
            if result is None:
                left_out += 1
                continue
            for arm in ARMS:
                entries[arm].append(result[0][arm])
                changed[arm] += result[1][arm]
    summary = {"tables": len(tables), "left_out": left_out, "changed_from_scorer": changed}
    for arm in ARMS:
        directory = output / arm
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text(json.dumps({
            "format_version": "t4-corpus-v2", "source": f"t4-target-{arm}",
            "rank_source": str(manifest), "packaged_count": len(entries[arm]),
            "tables": entries[arm], "task_mix": {"classification": len(entries[arm]), "regression": 0},
        }))
    (output / "arms.json").write_text(json.dumps(summary, indent=2))
    return summary


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _learnability_summary(records: list[dict]) -> dict[str, Any]:
    rows = [r for r in records if "error" not in r]
    with_auc = [r for r in rows if r["selected_auc"] is not None]
    with_alt = [r for r in with_auc if r["best_alternative_auc"] is not None]
    selected = np.array([r["selected_auc"] for r in with_auc])
    if not len(selected):
        return {"tables": len(rows), "with_auc": 0, "errors": len(records) - len(rows)}
    chance = 0.55
    best = np.array([max(r["selected_auc"], r["best_alternative_auc"] or 0.0) for r in with_auc])
    return {
        "tables": len(rows), "with_auc": len(with_auc), "with_alternative": len(with_alt),
        "selected_auc_mean": float(selected.mean()),
        "selected_auc_median": float(np.median(selected)),
        "selected_at_chance": float((selected < chance).mean()),
        "selected_leaked": float((selected >= LEAK_AUC).mean()),
        "most_predictable_auc_mean": float(best.mean()),
        "most_predictable_leaked": float((best >= LEAK_AUC).mean()),
        "selected_is_best": float(np.mean([r["selected_auc_rank"] == 1 for r in with_alt])) if with_alt else None,
        "best_alternative_minus_selected_mean": float(np.mean(
            [r["best_alternative_auc"] - r["selected_auc"] for r in with_alt])) if with_alt else None,
        "alternative_better_by_0.05": float(np.mean(
            [r["best_alternative_auc"] - r["selected_auc"] > 0.05 for r in with_alt])) if with_alt else None,
        "eligible_columns_mean": float(np.mean([r["n_eligible"] for r in rows])),
        "errors": len(records) - len(rows),
    }


def summarize(learnability: list[Path] | Path | None, judge: Path | None) -> dict[str, Any]:
    """The audit numbers: learnability of the selected target and judge agreement.

    ``learnability`` is one file or the files of a sharded audit. The numbers
    are given for all tables and, when the corpus has binned numeric targets,
    for the native and the binned tables apart.
    """

    summary: dict[str, Any] = {}
    paths = [learnability] if isinstance(learnability, Path) else list(learnability or [])
    records = [r for path in paths if path.exists() for r in _records(path)]
    if records:
        summary["learnability"] = _learnability_summary(records)
        if any(r.get("binned") for r in records):
            summary["learnability_native"] = _learnability_summary([r for r in records if not r.get("binned")])
            summary["learnability_binned"] = _learnability_summary([r for r in records if r.get("binned")])
    if judge and judge.exists():
        rows = [r for r in _records(judge) if "error" not in r]
        summary["judge"] = {
            "tables": len(rows),
            "sensible": float(np.mean([bool(r["sensible"]) for r in rows])),
            "agrees": float(np.mean([r["agrees"] for r in rows])),
            "best_target_known": float(np.mean([r["best_target_known"] for r in rows])),
            "sensible_and_agrees": float(np.mean([bool(r["sensible"]) and r["agrees"] for r in rows])),
            "errors": len(_records(judge)) - len(rows),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    learn = sub.add_parser("learnability", help="cross-validated AUC of every eligible column")
    learn.add_argument("--manifest", required=True)
    learn.add_argument("--output", required=True)
    learn.add_argument("--limit", type=int)
    learn.add_argument("--workers", type=int, default=8, help="worker processes, 4 XGBoost threads each")
    learn.add_argument("--shard", type=int, default=0)
    learn.add_argument("--shards", type=int, default=1)
    judge = sub.add_parser("judge", help="ask Gemini if the selected target is sensible")
    judge.add_argument("--manifest", required=True)
    judge.add_argument("--output", required=True)
    judge.add_argument("--sample", type=int, default=1000)
    judge.add_argument("--model", default=JUDGE_MODEL)
    judge.add_argument("--api-key-env", default="GEMINI_API_KEY")
    judge.add_argument("--concurrency", type=int, default=1, help="requests in flight at once")
    judge.add_argument("--limit", type=int, help="stop after this many new tables (a probe)")
    judge.add_argument("--constrained", action="store_true",
                       help="the judge picks among the classification-eligible columns only")
    arms = sub.add_parser("arms", help="write one corpus manifest per target arm")
    arms.add_argument("--manifest", required=True)
    arms.add_argument("--learnability", required=True, nargs="+", help="one file, or the files of a sharded audit")
    arms.add_argument("--workers", type=int, default=1)
    arms.add_argument("--judge", required=True, help="the constrained judge file")
    arms.add_argument("--output", required=True)
    summary = sub.add_parser("summary", help="reduce the audit files to the reported numbers")
    summary.add_argument("--learnability", nargs="+", help="one file, or the files of a sharded audit")
    summary.add_argument("--judge")
    args = parser.parse_args(argv)
    if args.command == "learnability":
        run_learnability(Path(expand_path(args.manifest)), Path(expand_path(args.output)), args.limit,
                         workers=args.workers, shard=args.shard, shards=args.shards)
    elif args.command == "judge":
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            parser.error(f"{args.api_key_env} is not set")
        run_judge(Path(expand_path(args.manifest)), Path(expand_path(args.output)),
                  args.sample, api_key, args.model, constrained=args.constrained,
                  concurrency=args.concurrency, limit=args.limit)
    elif args.command == "arms":
        print(json.dumps(write_arms(Path(expand_path(args.manifest)),
                                    [Path(expand_path(p)) for p in args.learnability],
                                    Path(expand_path(args.judge)), Path(expand_path(args.output)),
                                    workers=args.workers), indent=2))
    else:
        result = summarize([Path(expand_path(p)) for p in args.learnability] if args.learnability else None,
                           Path(expand_path(args.judge)) if args.judge else None)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
