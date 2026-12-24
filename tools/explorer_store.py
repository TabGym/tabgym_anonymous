"""The model explorer export on disk: one file per model.

``tools/export_model_explorer.py`` makes one dictionary with all the data of
the explorer page. As one JSON file it is more than 50 MB, which is more than
GitHub recommends. This module writes it as a directory:

- ``index.json`` holds every key that is not a list of model rows (the model
  list, the benchmarks, the arms, the compute rows and the other metadata),
  and the names of the per-model files.
- ``models/<id>.json`` holds, for one model id, its rows of every row list
  (``elo``, ``auc``, ``effects`` and the others in ``ROW_KEYS``), one row on
  each line.

``load`` puts the dictionary together again. Inside one model and one key the
rows keep their order; the rows of different models follow the order of the
index. ``load`` also reads an export that is one JSON file.

Usage: python -m tools.explorer_store split OLD.json DIR
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: The row lists of the export, and the column of each row that holds the model id.
ROW_KEYS = {
    "elo": 2, "eloAbs": 2, "eloClean": 2, "eloAbsClean": 2, "eloUnknown": 2, "eloAbsUnknown": 2,
    "eloUntrunc": 2, "eloAbsUntrunc": 2,
    "eloSubset": 3, "eloAbsSubset": 3, "auc": 1, "effects": 3, "realTarget": 2,
    "blendElo": 2, "blendAbs": 2, "bagAbs": 1, "bagPairs": 1,
}
INDEX = "index.json"
MODELS = "models"


def file_name(model: str, taken: set[str]) -> str:
    """A file name for ``model`` that no other model in ``taken`` has."""

    base = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    name, n = f"{base}.json", 1
    while name in taken:
        n += 1
        name = f"{base}-{n}.json"
    return name


def write(data: dict, directory: Path) -> None:
    """Write the export ``data`` to ``directory`` and remove the model files that it does not name."""

    rows: dict[str, dict[str, list]] = {}
    for key, column in ROW_KEYS.items():
        for row in data.get(key, []):
            rows.setdefault(str(row[column]), {}).setdefault(key, []).append(row)
    taken: set[str] = set()
    files = {}
    for model in rows:
        files[model] = file_name(model, taken)
        taken.add(files[model])
    models_dir = directory / MODELS
    models_dir.mkdir(parents=True, exist_ok=True)
    for model, by_key in rows.items():
        text = "{\n" + ",\n".join(
            json.dumps(key) + ": [\n" + ",\n".join(json.dumps(row, separators=(",", ":")) for row in key_rows) + "\n]"
            for key, key_rows in by_key.items()) + "\n}\n"
        path = models_dir / files[model]
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    for path in models_dir.glob("*.json"):
        if path.name not in taken:
            path.unlink()
    index = {key: value for key, value in data.items() if key not in ROW_KEYS}
    index["rowKeys"] = [key for key in ROW_KEYS if key in data]
    index["modelFiles"] = files
    (directory / INDEX).write_text(json.dumps(index, indent=1) + "\n")


def load(path: Path) -> dict:
    """The export at ``path``: a directory that ``write`` made, or one JSON file."""

    if path.is_file():
        return json.loads(path.read_text())
    index = json.loads((path / INDEX).read_text())
    files = index.pop("modelFiles")
    data = {key: [] for key in index.pop("rowKeys")}
    for name in files.values():
        for key, key_rows in json.loads((path / MODELS / name).read_text()).items():
            data[key].extend(key_rows)
    data.update(index)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split", help="write a one-file export as a directory")
    split.add_argument("source", type=Path)
    split.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = load(args.source)
    write(data, args.directory)
    print(f"{len(json.loads((args.directory / INDEX).read_text())['modelFiles'])} model files -> {args.directory}")


if __name__ == "__main__":
    main()
