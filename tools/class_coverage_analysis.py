#!/usr/bin/env python
"""Compare matched multiclass problems by coverage of their labeled classes.

Reuse the complete prediction cells of the class-frequency analysis:
  .venv/bin/python tools/class_coverage_analysis.py \
    --spec results/class-frequency-robustness/spec.json \
    --output results/class-coverage

Problems match on table, query row and ordered labeled-row ids, rather than on
their corpus-dependent episode ids. Different realized labeled sets never enter
the same comparison. The analysis also reports accuracy on queries whose own
class has no labeled row, and sensitivity to a probability floor applied to all
models. The ``*_unseen_uniform`` columns give each model that puts no mass on the
classes with no labeled row the uniform share on each of them. ``class-auc.csv`` holds the one-vs-rest ROC AUC of each class of a table,
separately for the problems where the class has a labeled row and for the
problems where it has none. No prediction is regenerated. Floor variants are diagnostics, not tuned
or newly fitted baselines.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.paths import artifact_root, resolve_artifact_path
from tools.class_frequency_robustness import read_predictions

GROUPS = ("all", "all_classes_represented", "some_class_absent", "query_class_absent",
          "query_class_represented_other_absent")
FLOORS = (1e-6, 1e-3)


def local_artifact(path):
    path = Path(resolve_artifact_path(str(path)))
    marker = "tabgym-artifacts/"
    if path.exists():
        return path
    if marker in str(path):
        candidate = artifact_root() / str(path).split(marker, 1)[1]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(path)


@lru_cache(maxsize=3)
def source_metadata(directory, recorded_split):
    from dataclasses import replace
    from tabgym.data.materialize import iter_source_episodes

    result = {}
    for episode in iter_source_episodes(directory):
        if episode.task_type.value != "classification" or len(episode.class_choices) <= 2:
            continue
        # k=128 has a later split manifest excluding infeasible tasks. The
        # retained problems are unchanged, but the split id enters their hash.
        # Reconstruct the OLD episode id from all frozen fields; a prediction
        # only matches if that entire content-derived hash matches its saved id.
        recorded = replace(episode, split_manifest_id=recorded_split)
        result[recorded.episode_id] = {
            "table_id": episode.table_id, "query_row_id": episode.query_row_id,
            "support_row_ids": list(episode.support_row_ids), "class_choices": list(episode.class_choices),
        }
    return result


def represented_classes(row):
    """Read observed labels, independently of which output classes have mass."""
    if row.get("support_class_counts") is not None:
        return {str(label) for label, count in row["support_class_counts"].items() if count > 0}
    if row.get("support_classes") is not None:
        labels = row["support_classes"]
        if isinstance(labels, str):
            import ast

            labels = ast.literal_eval(labels)
        return {str(label) for label in labels}
    raise ValueError("prediction has no support-class metadata")


def problem_key(row):
    return str(row["table_id"]), str(row["query_row_id"]), tuple(map(str, row["support_row_ids"]))


def row_scores(row):
    labels = sorted(map(str, row["class_choices"]))
    if len(labels) < 3:
        raise ValueError("coverage analysis is multiclass only")
    gold = str(row["gold_label"])
    if gold not in labels:
        raise ValueError("query class is outside the declared class vocabulary")
    represented = represented_classes(row)
    if not represented or not represented <= set(labels):
        raise ValueError("invalid support-class metadata")
    values = row["probabilities_by_label"]
    if not set(map(str, values)) <= set(labels):
        raise ValueError("predicted class is outside the declared class vocabulary")
    probabilities = np.array([float(values.get(label, 0)) for label in labels])
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("invalid probability vector")
    mass = probabilities.sum()
    probabilities = probabilities / mass if mass > 0 else np.full(len(labels), 1 / len(labels))
    pos = labels.index(gold)
    missing = set(labels) - represented
    result = {
        "all_classes_represented": not missing, "query_class_absent": gold not in represented,
        "classes": len(labels), "represented": len(represented),
        "accuracy": float(labels[int(probabilities.argmax())] == gold),
        "log_loss": -float(np.log(np.clip(probabilities[pos], np.finfo(float).eps, 1))),
        "zero_gold_probability": float(probabilities[pos] == 0),
    }
    # The uniform floor: a model that gives no mass to the classes with no
    # labeled row gets the uniform share 1/C on each of them, and its other
    # probabilities shrink by the same total.
    unseen = np.array([label in missing for label in labels])
    filled = probabilities
    if missing and probabilities[unseen].sum() == 0:
        filled = np.where(unseen, 1 / len(labels), probabilities * len(represented) / len(labels))
    result["accuracy_unseen_uniform"] = float(labels[int(filled.argmax())] == gold)
    result["log_loss_unseen_uniform"] = -float(np.log(np.clip(filled[pos], np.finfo(float).eps, 1)))
    for floor in FLOORS:
        smoothed = np.maximum(probabilities, floor)
        smoothed /= smoothed.sum()
        result[f"log_loss_floor_{floor:g}"] = -float(np.log(smoothed[pos]))
    return result


def class_probabilities(row):
    """The normalized probability of each class of a validated row, in sorted class order."""
    labels = sorted(map(str, row["class_choices"]))
    values = row["probabilities_by_label"]
    probabilities = np.array([float(values.get(label, 0)) for label in labels])
    mass = probabilities.sum()
    return labels, probabilities / mass if mass > 0 else np.full(len(labels), 1 / len(labels))


def class_auc_rows(rows):
    """One-vs-rest ROC AUC of each class over the problems of one table and model.

    The problems where every class has a labeled row form the group
    ``all_classes_represented``. Each class splits the other problems into
    ``class_represented_other_absent`` and ``class_absent``. A subset with no
    positive or no negative query gives no row.
    """
    from sklearn.metrics import roc_auc_score

    labels = sorted(map(str, rows[0]["class_choices"]))
    probabilities = np.array([class_probabilities(row)[1] for row in rows])
    gold = np.array([str(row["gold_label"]) for row in rows])
    represented = np.array([[label in represented_classes(row) for label in labels] for row in rows])
    complete = represented.all(axis=1)
    result = []
    for index, label in enumerate(labels):
        subsets = {"all_classes_represented": complete,
                   "class_represented_other_absent": ~complete & represented[:, index],
                   "class_absent": ~complete & ~represented[:, index]}
        for group, mask in subsets.items():
            positive = gold[mask] == label
            if not positive.any() or positive.all():
                continue
            result.append({"class": label, "group": group, "positives": int(positive.sum()),
                           "negatives": int((~positive).sum()),
                           "roc_auc": float(roc_auc_score(positive, probabilities[mask, index]))})
    return result


def memberships(scores):
    if scores["all_classes_represented"]:
        return ("all", "all_classes_represented")
    return ("all", "some_class_absent", "query_class_absent" if scores["query_class_absent"]
            else "query_class_represented_other_absent")


def load_cell(cell, native_reference=None):
    by_key, inputs = {}, []
    for raw_path in cell["paths"]:
        path = local_artifact(raw_path)
        native = path.name.endswith((".jsonl", ".jsonl.zst"))
        sources, provenance = None, {}
        recovered = unmatched = 0
        if not native:
            payload = json.loads(path.read_text())
            source_dir = local_artifact(payload["episode_dir"])
            source_manifest_path = source_dir / "manifest.json"
            manifest = json.loads(source_manifest_path.read_text())
            sources = source_metadata(source_dir, payload["split_manifest_id"])
            multiclass_tables = {row["table_id"] for row in sources.values()}
            provenance = {"source_manifest": str(source_manifest_path),
                          "source_manifest_id": manifest["manifest_id"],
                          "recorded_split_manifest_id": payload["split_manifest_id"],
                          "source_split_manifest_id": manifest["split_manifest_id"],
                          "source_manifest_sha256": sha256(source_manifest_path.read_bytes()).hexdigest()}
        for row in read_predictions(path):
            if sources is not None:
                metadata = sources.get(row["episode_id"])
                if metadata is None:
                    if row["table_id"] in multiclass_tables or len(row["probabilities_by_label"]) > 2:
                        # Older source trees have been regenerated. A complete
                        # saved native prediction with the SAME episode hash
                        # retains its original query/labeled-row identities.
                        # It is usable only if no labeled row was removed.
                        frozen = (native_reference or {}).get(row["episode_id"])
                        if frozen is not None and len(frozen["support_row_ids"]) == row["support_size"]:
                            metadata = {key: frozen[key] for key in
                                        ("table_id", "query_row_id", "support_row_ids", "class_choices")}
                            recovered += 1
                        elif native_reference is not None:
                            unmatched += 1
                            continue
                        else:
                            raise ValueError(f"no source episode matches saved prediction identity: {path}, {row['episode_id']}")
                    else:
                        continue
                row = {**metadata, **row}
            if len(row.get("class_choices") or ()) <= 2:
                continue
            key = problem_key(row)
            if key in by_key:
                raise ValueError(f"duplicate matched problem in {cell['model']}: {key}")
            by_key[key] = row
        inputs.append({"path": str(path), "size": path.stat().st_size,
                       "sha256": sha256(path.read_bytes()).hexdigest(),
                       "metadata_recovered_from_same_native_episode": recovered,
                       "multiclass_rows_without_verifiable_metadata": unmatched, **provenance})
    return by_key, inputs


def summarize_tasks(frame):
    """A split has equal weight within its source dataset, then copies share one."""
    metrics = ["accuracy", "log_loss", *[f"log_loss_floor_{floor:g}" for floor in FLOORS],
               "zero_gold_probability", "accuracy_unseen_uniform", "log_loss_unseen_uniform"]
    tables = frame.groupby(["suite", "k", "model", "dataset", "table", "group"], sort=True)
    means = tables[metrics].mean()
    counts = tables.size().rename("problems")
    return means.join(counts).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from tools.export_model_explorer import dataset_key, memorized_datasets
    from tabgym.leaderboard.explorer_data import dataset_group_for
    from tabgym.data.cross_suite_duplicates import same_task_key

    known = {key for keys in memorized_datasets().values() for key in keys}
    spec = json.loads(args.spec.read_text())
    cells = defaultdict(list)
    for cell in spec["cells"]:
        cells[cell["suite"], cell["k"]].append(cell)
    records, audit, class_records = [], [], []
    for (suite, k), block in sorted(cells.items()):
        predictions, inputs = {}, []
        block = sorted(block, key=lambda cell: cell["model"] != "TG-Qwen-27B")
        native_reference = None
        for cell in block:
            model = cell["model"]
            if model in predictions:
                raise ValueError(f"duplicate model in source specification: {suite} {k} {model}")
            predictions[model], paths = load_cell(cell, native_reference)
            if not predictions[model]:
                raise ValueError(f"no verifiable multiclass problems: {suite} k={k} {model}")
            if model == "TG-Qwen-27B":
                native_reference = {row["episode_id"]: row for row in predictions[model].values()}
            inputs += [{"model": model, **path} for path in paths]
        common = set.intersection(*(set(rows) for rows in predictions.values()))
        excluded = mismatched = retained = 0
        by_table = defaultdict(lambda: defaultdict(list))
        for key in sorted(common):
            table, query, support = key
            dataset = str(dataset_group_for(table) or table)
            if dataset_key(dataset) in known:
                excluded += 1
                continue
            original = [rows[key] for rows in predictions.values()]
            if len({str(row["gold_label"]) for row in original}) != 1:
                raise ValueError(f"gold-label mismatch on a matched problem: {key}")
            if len({tuple(sorted(map(str, row["class_choices"]))) for row in original}) != 1:
                raise ValueError(f"class-vocabulary mismatch on a matched problem: {key}")
            if len({tuple(sorted(represented_classes(row))) for row in original}) != 1:
                mismatched += 1
                continue
            canonical = same_task_key(suite, dataset) or f"{suite}/{dataset}"
            for model, rows in predictions.items():
                scored = row_scores(rows[key])
                by_table[canonical, table][model].append(rows[key])
                for group in memberships(scored):
                    records.append({"suite": suite, "k": k, "model": model, "dataset": canonical,
                                    "table": table, "query": query, "group": group, **scored})
            retained += 1
        for (canonical, table), per_model in sorted(by_table.items()):
            for model, rows in per_model.items():
                class_records += [{"suite": suite, "k": k, "model": model, "dataset": canonical,
                                   "table": table, **row} for row in class_auc_rows(rows)]
        audit.append({"suite": suite, "k": k, "inputs": inputs,
                      "available": {model: len(rows) for model, rows in predictions.items()},
                      "common": len(common), "excluded_memorization": excluded,
                      "support_label_mismatches": mismatched, "retained": retained})
        print(f"{suite} k={k}: {retained} common problems; {excluded} memorization exclusions; "
              f"{mismatched} support-label mismatches", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    summarize_tasks(frame).to_csv(args.output / "task-scores.csv", index=False)
    pd.DataFrame(class_records).to_csv(args.output / "class-auc.csv", index=False)
    # A compact per-problem audit is sufficient to reproduce group membership
    # without copying prediction vectors into a second result artifact.
    frame[frame.model.eq("TG-Qwen-27B")].drop(columns="model").to_csv(
        args.output / "problem-groups.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
    )
    write_json_atomic(args.output / "inputs.json", {"format_version": "class-coverage-v1", "spec": spec, "cells": audit})
    print("Wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
