"""TabuLa-8B per-table rows: its own prediction where the episode fit its 8k
context, the support-class-prior (majority baseline) prediction elsewhere."""
import json
from pathlib import Path
import pandas as pd
from tabgym.benchmark.predictions import load_prediction_manifest, iter_prediction_rows
from tabgym.leaderboard.explorer_data import _baseline_rows_for_path

ROOT = Path.home() / "tabgym-artifacts/sft-evidence-v1/baselines/tabula"
KEEP = ("episode_id", "table_id", "task_type", "gold", "prediction", "probabilities", "support_size")
#: The caption sentence of every figure that reads TabuLa from the real-target cells.
REAL_TARGET_CAPTION = ("TabuLa-8B reads the real-target 64k render, whose task line names the upstream target "
                       "column; the other LLMs read the plain render, which says \"target\". Both renders show "
                       "the same demonstrations. ")
#: The largest k of the real-target TabuLa cells.
REAL_TARGET_MAX_SHOT = 32


def real_target_cell(suite, k):
    """The TabuLa cell on the real-target 64k render of ``suite`` at ``k``."""

    return ROOT / f"{suite}-real-target-budget64k/k{k}"


def _content_key(row):
    return row["table_id"], row["query_row_id"], tuple(sorted(row["support_row_ids"]))


def rekey_to(tabula_rows, reference_rows):
    """TabuLa's rows under the episode ids of ``reference_rows``.

    A real-target cell keeps the episode ids of the plain render, except for the
    product-sentiment episodes, which the corrected render renamed and gave
    another support order. A row pairs on its table, query row and set of
    support rows. A TabuLa row with no partner raises an error.
    """

    ids = {_content_key(row): episode for episode, row in reference_rows.items()}
    out = {}
    for row in tabula_rows.values():
        episode = ids.get(_content_key(row))
        if episode is None:
            raise ValueError(f"no reference episode for TabuLa row {row['episode_id']}")
        out[episode] = {**row, "episode_id": episode}
    return out

def tabula_frame(scratch, shots=(4, 8, 16, 32, 64), real_target=False):
    """``real_target`` reads the cells on the real-target 64k renders and files them under
    ``<suite>-real-target-budget64k``."""
    root = ROOT.with_name("tabula-real-target") if real_target else ROOT
    rows, report = [], []
    for suite in ("beyondarena", "strable", "multabench"):
        for k in shots:
            pdir = root / f"{suite}/k{k}/predictions"
            if not (pdir / "manifest.json").exists():
                continue
            tab = {r["episode_id"]: r for r in iter_prediction_rows(pdir, load_prediction_manifest(pdir))
                   if r["task_type"] == "classification"}
            maj = json.loads(Path(f"results/episode-baselines/{suite}-k{k}-majority.json").read_text())
            preds, used, mism = [], 0, 0
            for rec in maj["predictions"]:
                t = tab.get(rec["episode_id"])
                if t is not None and rec.get("task_type") == "classification":
                    if str(t["gold"]) != str(rec["gold"]):
                        mism += 1
                    else:
                        new = {k2: t[k2] for k2 in KEEP if k2 in t}
                        new.update(model="majority", correct=str(t["prediction"]) == str(t["gold"]),
                                   support_classes=rec.get("support_classes"),
                                   class_choices=t.get("class_choices"),
                                   preprocessing_version=rec.get("preprocessing_version"))
                        preds.append(new); used += 1; continue
                preds.append(rec)
            ncls = sum(r.get("task_type") == "classification" for r in maj["predictions"])
            report.append((suite, k, used, ncls, mism))
            path = Path(scratch) / f"{suite}-k{k}-majority.json"
            path.write_text(json.dumps({**maj, "predictions": preds}))
            for r in _baseline_rows_for_path(path):
                row = {**r, "model": "tabula"}
                if real_target:
                    row["benchmark"] = f"{suite}-real-target-budget64k"
                rows.append(row)
    return pd.DataFrame(rows), report
