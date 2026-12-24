"""Transform proxy for STRABLE regression: put a raw-scale answer on the target's scale.

Upstream STRABLE stores 61 of its 76 regression targets after a transform
(``log``, ``log1p``, ``cbrt``, ``asinh`` or a signed log;
``tabgym/data/reference/STRABLE_target_transforms.json``). The prompts do not
say so. A model that reads raw dollar features can answer in dollars where the
target is ``asinh(dollars)``, and one such answer sets the RMSE of its table.

The proxy is a grader rule. It replaces a prediction ``p`` of a transformed
table with ``f(p)``, where ``f`` is the table's forward transform, only when
``p`` is outside the range of the task's train-row targets widened by three
table scales, and ``f(p)`` is inside that range. The rule reads the train rows
only, like the table scale, so it leaks nothing about the query. It applies to
every player in the same way. ``load_results(..., transform_proxy=True)``
reports the proxy RMSE in place of the RMSE of each STRABLE table; the default
reports the RMSE as scored.

An episode file holds its predictions, so the loader applies the rule there. A
finetuned cell keeps only table metrics in ``aggregation.json``, so ``cells``
writes ``aggregation-transform-proxy.json`` next to it from the cell's
predictions. Run it on each machine that holds predictions, then sync.

    python -m tabgym.benchmark.transform_proxy ranges
    python -m tabgym.benchmark.transform_proxy cells [--root ARTIFACT_ROOT]
"""

from __future__ import annotations

import argparse
from functools import cache
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable

REPO = Path(__file__).resolve().parents[2]
TRANSFORMS_PATH = REPO / "tabgym/data/reference/STRABLE_target_transforms.json"
RANGES_PATH = REPO / "tabgym/data/reference/strable_target_ranges.json"
SIDECAR_NAME = "aggregation-transform-proxy.json"
PROXY_METRIC = "rmse_transform_proxy"
RULE_VERSION = "transform-proxy-v1"
#: The range is the train-row targets widened by this many table scales.
MARGIN_SCALES = 3.0


def _log(x: float) -> float | None:
    return math.log(x) if x > 0 else None


def _log1p(x: float) -> float | None:
    return math.log1p(x) if x > -1 else None


def _signed_log(x: float) -> float | None:
    return math.copysign(math.log(abs(x)), x) if x != 0 else None


FORWARD: dict[str, Callable[[float], float | None]] = {
    "log": _log,
    "log1p": _log1p,
    "signed_log1p": lambda x: math.copysign(math.log1p(abs(x)), x),
    "signed_log": _signed_log,
    "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "asinh": math.asinh,
}


def family_of(table_id: str) -> str:
    return re.sub(r"-f\d+$", "", table_id)


@cache
def transforms() -> dict[str, str]:
    """``{source_family_id: transform}`` of the transformed STRABLE targets."""

    payload = json.loads(TRANSFORMS_PATH.read_text(encoding="utf-8"))
    return {f"st-{table}": kind for table, kind in payload["transforms"].items()}


@cache
def ranges() -> dict[str, tuple[float, float]]:
    """``{table_id: (low, high)}``: train-row target range widened by three table scales."""

    payload = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    return {table: (entry["low"], entry["high"]) for table, entry in payload["ranges"].items()}


def proxy_prediction(table_id: str, prediction: float) -> tuple[float, bool]:
    """(prediction under the rule, True if the rule changed it)."""

    kind = transforms().get(family_of(table_id))
    bounds = ranges().get(table_id)
    if kind is None or bounds is None or not math.isfinite(prediction):
        return prediction, False
    low, high = bounds
    if low <= prediction <= high:
        return prediction, False
    moved = FORWARD[kind](prediction)
    if moved is not None and low <= moved <= high:
        return moved, True
    return prediction, False


def table_proxy(records: Iterable[dict]) -> dict[str, dict[str, Any]]:
    """``{table_id: {"rmse", "corrected", "rows"}}`` over the regression records of STRABLE tables."""

    errors: dict[str, list[float]] = {}
    corrected: dict[str, int] = {}
    for record in records:
        table = record.get("table_id")
        if record.get("task_type") != "regression" or not str(table).startswith("st-"):
            continue
        try:
            prediction, gold = float(record["prediction"]), float(record["gold"])
        except (KeyError, TypeError, ValueError):
            continue
        value, changed = proxy_prediction(table, prediction)
        errors.setdefault(table, []).append((value - gold) ** 2)
        corrected[table] = corrected.get(table, 0) + int(changed)
    return {table: {"rmse": math.sqrt(sum(squares) / len(squares)), "corrected": corrected[table],
                    "rows": len(squares)} for table, squares in sorted(errors.items())}


def apply_proxy(frame):
    """Put the proxy RMSE of each STRABLE table in place of its RMSE.

    ``frame`` is the tidy frame of ``load_results`` before the table-scale
    rescale. A regression ``rmse`` row takes the value of its
    ``rmse_transform_proxy`` row. A transformed table with no proxy row keeps
    its RMSE as scored; the function prints how many such rows there are.
    """

    import sys

    if frame.empty:
        return frame
    keys = [c for c in frame.columns if c not in ("metric", "value")]
    proxy = frame.loc[frame["metric"].eq(PROXY_METRIC), keys + ["value"]]
    proxy = proxy.drop_duplicates(subset=keys, keep="first").rename(columns={"value": "_proxy"})
    target = frame["metric"].eq("rmse") & frame["dataset"].astype(str).str.startswith("st-")
    if not target.any():
        return frame
    hits = frame.loc[target].reset_index().merge(proxy, on=keys, how="left").set_index("index")
    frame = frame.copy()
    found = hits["_proxy"].notna()
    frame.loc[hits.index[found], "value"] = hits.loc[found, "_proxy"]
    transformed = hits["dataset"].astype(str).map(lambda t: family_of(t) in transforms())
    missing = int((transformed & ~found).sum())
    if missing:
        print(f"transform proxy: {missing} STRABLE rmse rows of transformed tables have no proxy "
              f"(no predictions or sidecar); they keep the RMSE as scored", file=sys.stderr)
    return frame


def build_ranges(corpus: Path) -> dict[str, Any]:
    import pandas as pd

    from tabgym.benchmark.table_scales import table_scales

    scales = table_scales()
    out = {}
    for path in sorted((corpus / "tasks").glob("st-*-f[0-9].parquet")):
        table = path.name.removesuffix(".parquet")
        if family_of(table) not in transforms():
            continue
        frame = pd.read_parquet(path, columns=["target", "__role__"])
        values = pd.to_numeric(frame.loc[frame["__role__"] == "train", "target"], errors="coerce").dropna()
        margin = MARGIN_SCALES * scales[table]
        out[table] = {"low": float(values.min()) - margin, "high": float(values.max()) + margin,
                      "train_rows": int(len(values))}
    missing = {f for f in transforms()} - {family_of(t) for t in out}
    if missing:
        raise ValueError(f"{corpus}: no train rows for {sorted(missing)}")
    return {"margin_scales": MARGIN_SCALES, "corpus": corpus.name, "ranges": out}


def write_cell_sidecars(root: Path, out_root: Path | None = None, force: bool = False) -> int:
    """Write ``aggregation-transform-proxy.json`` for each finished STRABLE regression cell under ``root``.

    The sidecar goes to ``<cell>/aggregation/`` under ``out_root`` (default
    ``root``), at the cell's path relative to ``root``. A sidecar newer than
    the cell's predictions stays unless ``force`` is set.
    """

    out_root = out_root or root
    written = 0
    # Fixed-depth patterns, not "**": on Cluster the run directories are symlinks
    # into /rg, and a recursive glob does not follow them.
    found = {path.parent.parent: path for depth in range(1, 5)
             for path in root.glob("/".join(["*"] * depth) + "/evaluations/strable*/*/predictions/predictions.jsonl")}
    # An episode_llm cell: episode-llm/<name>.json holds the predictions and
    # episode-llm/<name>.aggregation/ the aggregation that the loader reads.
    found |= {cell: cell.with_suffix(".json")
              for cell in root.glob("episode-llm/strable*-regression.aggregation")
              if cell.with_suffix(".json").exists()}
    for cell, predictions in sorted(found.items()):
        if not (cell / "aggregation" / "aggregation.json").exists():
            continue
        sidecar = out_root / cell.relative_to(root) / "aggregation" / SIDECAR_NAME
        if not force and sidecar.exists() and sidecar.stat().st_mtime >= predictions.stat().st_mtime:
            continue
        if predictions.suffix == ".json":
            payload = json.loads(predictions.read_text(encoding="utf-8"))
            tables = table_proxy(payload.get("records") or payload.get("predictions") or ())
        else:
            with open(predictions, encoding="utf-8") as handle:
                tables = table_proxy(json.loads(line) for line in handle if '"regression"' in line)
        if not tables:
            continue
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        tmp = sidecar.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rule": RULE_VERSION, "proxy_tables": tables}, indent=1, sort_keys=True))
        tmp.replace(sidecar)
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rng = sub.add_parser("ranges", help="write the vendored train-row ranges from the STRABLE corpus")
    rng.add_argument("--corpus", type=Path, default=REPO / "results/corpora/strable-core")
    cells = sub.add_parser("cells", help="write the proxy sidecar of each finetuned STRABLE cell")
    cells.add_argument("--root", type=Path, default=None, help="artifact root (default $TABGYM_ARTIFACT_ROOT)")
    cells.add_argument("--out-root", type=Path, default=None)
    cells.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "ranges":
        payload = build_ranges(args.corpus)
        RANGES_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(f"{RANGES_PATH}: {len(payload['ranges'])} tables")
        return 0
    from tabgym.core.paths import artifact_root

    root = args.root or artifact_root()
    print(f"{write_cell_sidecars(root, args.out_root, args.force)} sidecars written under {args.out_root or root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
