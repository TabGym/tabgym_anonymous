"""Keep the uncorrected mt-product-sentiment class names out of every score.

The renders in `UNCORRECTED_RENDER_MANIFEST_IDS` came from the MulTaBench task
files before `tabgym.data.label_corrections` fixed them. Their product-sentiment
prompts name two classes in the wrong positions. Every host now holds the
corrected render at the same path, so no scorer reads those renders. The list
stays for two checks:

- `load_rendered_manifest` refuses a render with one of these ids
  (`refuse_uncorrected_render`), so a stray old copy cannot be scored.
- The result loaders drop each product-sentiment table that a cell or an
  episode file scored on an uncorrected render without a label correction
  (`uncorrected_tables`).

Set `TABGYM_ALLOW_UNCORRECTED_LABELS=1` to read the old names anyway.

Usage:
    python -m tabgym.data.label_guard audit [ROOT ...]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
from typing import Any
from collections.abc import Iterable

from tabgym.data.label_corrections import is_corrected_family

ALLOW_ENV = "TABGYM_ALLOW_UNCORRECTED_LABELS"

#: Every render that has a `-ps-names-v1` corrected sibling on Cluster, box-b
#: or box-a, by the `input_manifest_id` of its label-correction.json. One
#: directory can have two ids, because each machine rendered its own copy.
UNCORRECTED_RENDER_MANIFEST_IDS = frozenset({
    "rendered-corpus-07524f7ec15c0f9b8eee",  # multabench-core-no-numbers/k4
    "rendered-corpus-1294719766ee523754e7",  # multabench-core-budget64k/k16
    "rendered-corpus-17724bb4d5c008f51ebf",  # multabench-core/k4-5digit-qwen35
    "rendered-corpus-28a174a6160302c5f1ad",  # multabench-core/k8-5digit-qwen35
    "rendered-corpus-355ac5d5182561bd2620",  # multabench-core-no-text/k128
    "rendered-corpus-41f4ca578f15fc61ce8d",  # multabench-core-schema-card/k16
    "rendered-corpus-438087f86f32ed7eae73",  # multabench-core/k64-5digit-qwen35
    "rendered-corpus-48774461812abeb670f8",  # multabench-core/k32-5digit-qwen35
    "rendered-corpus-4b47cb1eff1d70ba3ae1",  # multabench-core-no-numbers/k64
    "rendered-corpus-4cf01085bd94685d1761",  # multabench-core-schema-card-shuffled/k32
    "rendered-corpus-4ef861536f069d4891eb",  # multabench-core/k0
    "rendered-corpus-558fdbf8c5dc0e1f0cbe",  # multabench-core-budget64k/k4
    "rendered-corpus-585e14e2c81b16434c4a",  # multabench-core-schema-card/k16
    "rendered-corpus-5b80f211c432ae7f3881",  # multabench-core-schema-card/k32
    "rendered-corpus-6119942b3bc760ba2485",  # multabench-core-no-numbers/k128
    "rendered-corpus-62c6805fb3109f4dd509",  # multabench-core-no-text/k16
    "rendered-corpus-70a559e89845fc2021e9",  # multabench-core/k4
    "rendered-corpus-71b4cffa9dbb21c1527e",  # multabench-core/k64
    "rendered-corpus-7a03f2e2038356d1ae8b",  # multabench-core-schema-card/k4
    "rendered-corpus-7ba5a60f09c0db1e0826",  # multabench-core-no-numbers/k8
    "rendered-corpus-831317b2057f6658d3aa",  # multabench-core-budget64k/k32
    "rendered-corpus-86bf454e345144d6e619",  # multabench-core-schema-card/k8
    "rendered-corpus-8863ead2e871d3462e92",  # multabench-core/k32
    "rendered-corpus-89446279e4e56a0b1487",  # multabench-core/k128-5digit-qwen35
    "rendered-corpus-89c264cbecc0be74feb6",  # multabench-core/k8
    "rendered-corpus-97e6766583086168ff7f",  # multabench-core-no-text/k32
    "rendered-corpus-9fe2b68379d94f3b1193",  # multabench-core/k32
    "rendered-corpus-a3014af466aa691cb336",  # multabench-core-no-text/k4
    "rendered-corpus-a7dde204b57912ba1a87",  # multabench-core-no-numbers/k32
    "rendered-corpus-af1dc75057d112340bec",  # multabench-core-budget64k/k128
    "rendered-corpus-b0f535e2a9b694bd3d16",  # multabench-core-budget64k/k64
    "rendered-corpus-b700b62b174f83bcc15e",  # multabench-core-schema-card/k32
    "rendered-corpus-b81b0380c57d125163b9",  # multabench-core-no-text/k8
    "rendered-corpus-b85171348d54cceb6736",  # multabench-core-schema-card/k8
    "rendered-corpus-cb69f1b833e1af626ffe",  # multabench-core/k16
    "rendered-corpus-d259a78a1982a9207449",  # multabench-core-schema-card-shuffled/k32
    "rendered-corpus-d4f28705bfa1a7c3b032",  # multabench-core/k16-5digit-qwen35
    "rendered-corpus-d5cac34fd9ccc8ed4c6d",  # multabench-core/k128
    "rendered-corpus-d77277b0ae97401100e0",  # multabench-core-budget64k/k8
    "rendered-corpus-d77d2240f05f08ae3342",  # multabench-core-schema-card/k4
    "rendered-corpus-f5a8fdf369ec19df4a51",  # multabench-core-no-text/k64
    "rendered-corpus-fffe5cf8c24e2a34bc26",  # multabench-core-no-numbers/k16
})


def allow_uncorrected() -> bool:
    return os.environ.get(ALLOW_ENV) == "1"


def _family(row: dict[str, Any]) -> str:
    return str(row.get("source_family_id") or str(row.get("table_id", "")).rsplit("-f", 1)[0])


# --------------------------------------------------------------------------- renders


def refuse_uncorrected_render(manifest_id: str, path: str | Path) -> None:
    """Stop any reader of a render that has the swapped product-sentiment names."""

    if manifest_id in UNCORRECTED_RENDER_MANIFEST_IDS and not allow_uncorrected():
        raise ValueError(
            f"{path} is the render {manifest_id}, which has the swapped mt-product-sentiment "
            "class names. Replace it with its corrected render "
            f"(tools/replace_uncorrected_renders.py), or set {ALLOW_ENV}=1."
        )


# --------------------------------------------------------------------------- readers


def corrected_prediction_rows(cell: str | Path, rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """A cell's prediction rows, keyed by episode id, with the corrected tables' rows.

    A script that reads prediction rows, not the aggregation, uses this. The
    rows of a product-sentiment episode come from the cell's correction under
    the correction root: a `predictions` artifact, or a `predictions.jsonl`
    file. A cell without a correction keeps its rows if its prediction
    manifest names a render that is not on the uncorrected list, as in
    `uncorrected_tables`. Any other cell without a correction raises an error.
    """

    if allow_uncorrected() or not any(is_corrected_family(_family(row)) for row in rows.values()):
        return rows
    from tabgym.data.label_corrections import DIRECTORY_SUFFIX, correction_root
    from tabgym.core.paths import artifact_root

    cell = Path(cell)
    if cell.name == "predictions":
        cell = cell.parent
    out = correction_root() / DIRECTORY_SUFFIX / cell.relative_to(artifact_root())
    if (out / "predictions" / "manifest.json").exists():
        from tabgym.benchmark.predictions import iter_prediction_rows, load_prediction_manifest

        fixed = list(iter_prediction_rows(out / "predictions", load_prediction_manifest(out / "predictions")))
    elif (out / "predictions.jsonl").exists():
        fixed = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines() if line.strip()]
    elif (manifest := _prediction_eval_manifest(cell / "aggregation" / "aggregation.json")) is not None \
            and manifest not in UNCORRECTED_RENDER_MANIFEST_IDS:
        return rows
    else:
        raise ValueError(f"{cell} has uncorrected product-sentiment rows and {out} has no correction; "
                         f"score the correction, or set {ALLOW_ENV}=1")
    kept = {episode: row for episode, row in rows.items() if not is_corrected_family(_family(row))}
    kept.update({row["episode_id"]: row for row in fixed if is_corrected_family(_family(row))})
    return kept




@functools.lru_cache(maxsize=None)
def _parsed_json(path: str, mtime_ns: int, size: int) -> Any:
    return json.loads(Path(path).read_text())


def read_json_cached(path: Path) -> Any:
    """The parsed JSON file at ``path``. One load of the results asks for the same
    evaluation.json and training config many times; a changed file is read again.
    The callers must not change the object."""

    stat = path.stat()
    return _parsed_json(str(path), stat.st_mtime_ns, stat.st_size)


def _evaluation_record(aggregation_path: Path) -> dict[str, Any]:
    """The evaluation.json of a cell, read from the aggregation's cell directory."""

    path = aggregation_path.parent.parent / "evaluation.json"
    try:
        return read_json_cached(path)
    except (OSError, ValueError):
        return {}


def _prediction_eval_manifest(aggregation_path: Path) -> str | None:
    """The render of a cell, from its predictions or from its bag summary.

    The results mirror keeps a bag's summary but not its predictions.
    """

    cell = aggregation_path.parent.parent
    for path in (cell / "predictions" / "manifest.json", cell / "bag-summary.json"):
        try:
            manifest = json.loads(path.read_text()).get("eval_manifest_id")
        except (OSError, ValueError):
            continue
        if manifest:
            return manifest
    return None


def uncorrected_tables(payload: dict[str, Any], path: str | Path) -> set[str]:
    """The product-sentiment table ids of a result file that carry the old names.

    `payload` is an aggregation.json or an episode file of a prompt-based
    model. A file with a `label_correction` record is correct. Otherwise the
    file is correct only if its render is known and is not on the uncorrected
    list. Fitted baselines see class codes, not names, and have no
    `rendered_manifest_id`, so an episode file without one is correct.
    """

    if allow_uncorrected() or payload.get("label_correction"):
        return set()
    path = Path(path)
    rows = payload.get("table_metrics")
    if isinstance(rows, list):
        tables = {str(row["table_id"]) for row in rows if is_corrected_family(_family(row))}
        if not tables:
            return set()
        evaluation = _evaluation_record(path)
        if evaluation.get("label_correction"):
            return set()
        # A cell without an evaluation record (a support bag) names its render
        # in the manifest of its predictions.
        manifest = evaluation.get("eval_manifest_id") or _prediction_eval_manifest(path)
        return tables if manifest is None or manifest in UNCORRECTED_RENDER_MANIFEST_IDS else set()
    manifest = payload.get("rendered_manifest_id")
    if manifest is None or manifest not in UNCORRECTED_RENDER_MANIFEST_IDS:
        return set()
    key = "predictions" if isinstance(payload.get("predictions"), list) else "episodes"
    return {str(row.get("table_id")) for row in payload.get(key) or () if is_corrected_family(_family(row))}


def audit(roots: Iterable[str | Path]) -> list[tuple[Path, set[str]]]:
    """Every result file under the roots that holds uncorrected tables."""

    found: list[tuple[Path, set[str]]] = []
    for root in roots:
        root = Path(root)
        paths = [*root.rglob("aggregation/aggregation.json"), *root.rglob("episode-llm/*.json")]
        for path in sorted(paths):
            try:
                payload = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            tables = uncorrected_tables(payload, path)
            if tables:
                found.append((path, tables))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("roots", nargs="*")
    args = parser.parse_args(argv)
    from tabgym.core.paths import artifact_root, repo_root

    roots = args.roots or [Path(repo_root()) / "results", Path(artifact_root())]
    found = audit(roots)
    for path, tables in found:
        print(f"{path}: {len(tables)} uncorrected tables")
    print(f"{len(found)} files with uncorrected product-sentiment names")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
