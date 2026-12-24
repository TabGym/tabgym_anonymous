"""One target scale per regression task, for the normalized RMSE of the reports.

The normalized RMSE divides each table's RMSE by a scale so that tables in
dollars and tables in millimetres go into one mean. The divisor is part of the
grader, not of the predictor: the model and the baselines never see it, so it
can come from the task's train rows. Each task gets one scale, the IQR of the
targets of its train rows in the corpus (the rows the support is drawn from),
or their standard deviation when the IQR is zero. One divisor per table keeps
the order of the models on that table the same as under raw RMSE, which is the
upstream protocol.

The per-row form (each error over its own episode's support scale) gives a
scale of 1e-8 when the k support targets are equal, which zero-inflated and
capped targets do at small k. One such row then sets the RMSE of its table to
about 1e10 for every model. ``load_results`` replaces the stored per-row value
with ``rmse / table_scale``, so no cell needs a new score.

    python -m tabgym.benchmark.table_scales build
"""

from __future__ import annotations

import argparse
from functools import cache
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCALES_PATH = REPO / "tabgym/data/reference/regression_table_scales.json"
CORPORA = ("beyondarena-core", "strable-core", "multabench-core")
#: The metrics that load_results recomputes from the table RMSE.
NORMALIZED_RMSE_METRICS = ("normalized_rmse", "protocol_root_mean_squared_error")


def target_scale(values) -> tuple[float, str] | None:
    """The IQR of the targets, or their standard deviation when the IQR is zero."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return None
    q25, q75 = np.percentile(array, [25, 75])
    if q75 - q25 > 0:
        return float(q75 - q25), "iqr"
    std = float(np.std(array))
    if std > 0:
        return std, "std"
    return None


def build(corpora_root: Path) -> dict[str, Any]:
    import pandas as pd

    scales: dict[str, dict[str, Any]] = {}
    for corpus in CORPORA:
        manifest = json.loads((corpora_root / corpus / "manifest.json").read_text())
        for table in manifest["tables"]:
            if table["task_type"] != "regression":
                continue
            frame = pd.read_parquet(corpora_root / corpus / table["path"],
                                    columns=[table["target"], "__role__"])
            train = frame.loc[frame["__role__"] == "train", table["target"]]
            scale = target_scale(train)
            if scale is None:
                raise ValueError(f"{table['table_id']}: constant train targets have no scale")
            scales[table["table_id"]] = {"scale": scale[0], "kind": scale[1],
                                         "train_rows": int(train.size), "corpus": corpus}
    return {"description": "IQR (std when the IQR is zero) of each regression task's "
                           "train-row targets; the divisor of the reported normalized RMSE.",
            "corpora": list(CORPORA), "scales": dict(sorted(scales.items()))}


@cache
def table_scales() -> dict[str, float]:
    payload = json.loads(SCALES_PATH.read_text())
    return {table: float(entry["scale"]) for table, entry in payload["scales"].items()}


def rescale_normalized_rmse(frame):
    """Put ``rmse / table_scale`` in place of the per-row normalized RMSE.

    ``frame`` is the tidy frame of ``load_results``. A row is replaced when its
    table has a scale and the same cell has an ``rmse`` row; other rows are
    unchanged. A regression row of a suite table with a scale but no ``rmse``
    is dropped, because its per-row value can be off by orders of magnitude.
    """


    if frame.empty:
        return frame
    scales = table_scales()
    keys = [c for c in frame.columns if c not in ("metric", "value")]
    target = frame["metric"].isin(NORMALIZED_RMSE_METRICS) & frame["dataset"].isin(scales)
    if not target.any():
        return frame
    rmse = frame.loc[frame["metric"].eq("rmse") & frame["dataset"].isin(scales), keys + ["value"]]
    rmse = rmse.rename(columns={"value": "_rmse"})
    rmse = rmse.drop_duplicates(subset=keys, keep="first")
    hits = frame.loc[target].reset_index().merge(rmse, on=keys, how="left").set_index("index")
    new = hits["_rmse"] / hits["dataset"].map(scales)
    # A copy of the value column only: a copy of the whole frame (21 million rows) takes seconds.
    value = frame["value"].copy()
    value.loc[new.index] = new
    frame = frame.copy(deep=False)
    frame["value"] = value
    missing = new.index[new.isna()]
    return frame.drop(index=missing) if len(missing) else frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build", help="write the scale of every regression task")
    make.add_argument("--corpora", type=Path, default=REPO / "results/corpora")
    make.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)
    payload = build(args.corpora)
    args.output.write_text(json.dumps(payload, indent=1) + "\n")
    kinds = [entry["kind"] for entry in payload["scales"].values()]
    print(f"{len(kinds)} tasks, {kinds.count('std')} with std (IQR zero) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
