"""Classification tasks that have more classes than a prompt has labeled rows.

The support draw takes one row of each class in turn, in the sorted order of the
class labels (``tabgym.data.sampling._classification_support``). With k rows and
more than k classes, the support shows k classes, and they are the same k
classes in every draw. The queries come from every class. A fitted baseline
gives probability 0 to a class that it did not see, and the log loss of its
table is then the clip value of the grader. The LLM reads the full class list in
the prompt. Such a game compares what each player knows about the label set, and
does not compare two few-shot learners.

``drop_fewer_shots_than_classes`` removes the classification rows of a task at
each k below its number of classes. Zero-shot rows (k = 0) stay: no player
there has a support. ``load_results`` applies it unless ``shots_cover_classes`` is off.

The class counts are vendored at ``tabgym/data/reference/class_counts.json``, so
they resolve on a box without the corpora. The file holds only the tasks with
more than ``MIN_SHOT`` classes. Rebuild it after a corpus changes:

    python -m tabgym.leaderboard.class_count_rule
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

#: The smallest k of the reported shots. A task with at most this number of
#: classes passes the rule at every k.
MIN_SHOT = 4
CORPORA = ("beyondarena-core", "strable-core", "multabench-core", "multabench-full",
           "multabench-binned", "multabench-image-full")
REFERENCE_PATH = Path(__file__).resolve().parents[1] / "data" / "reference" / "class_counts.json"


def build_class_counts(corpora_root: Path, corpora=CORPORA) -> dict[str, int]:
    """The number of classes of each task that has more than ``MIN_SHOT`` classes."""

    counts: dict[str, int] = {}
    for corpus in corpora:
        manifest = json.loads((corpora_root / corpus / "manifest.json").read_text())
        for table in manifest["tables"]:
            if table["task_type"] != "classification" or int(table["n_classes"]) <= MIN_SHOT:
                continue
            known = counts.setdefault(table["table_id"], int(table["n_classes"]))
            if known != int(table["n_classes"]):
                raise ValueError(f"{table['table_id']} has {known} and {table['n_classes']} classes")
    return dict(sorted(counts.items()))


@lru_cache(maxsize=1)
def class_counts() -> dict[str, int]:
    """Task id to class count, for the tasks with more than ``MIN_SHOT`` classes."""

    return {task: int(count) for task, count in json.loads(REFERENCE_PATH.read_text())["tasks"].items()}


def drop_fewer_shots_than_classes(frame, counts: dict[str, int] | None = None):
    """Remove each classification row whose k is below the class count of its task.

    Returns the frame and the number of rows dropped.
    """

    if frame is None or frame.empty:
        return frame, 0
    counts = class_counts() if counts is None else counts
    # The frame has millions of rows and a few thousand task ids, so the class
    # count is found one time for each id.
    codes, tasks = pd.factorize(frame["dataset"])
    per_task = np.fromiter((counts.get(str(task), 0) for task in tasks), dtype=float, count=len(tasks))
    classes = np.where(codes >= 0, per_task[codes], 0.0)
    shot = frame["shot"].to_numpy(dtype=float)
    drop = (frame["task_type"].to_numpy() == "classification") & (shot > 0) & (shot < classes)
    return frame[~drop], int(drop.sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", type=Path, default=Path("results/corpora"))
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    tasks = build_class_counts(args.corpora)
    payload = {
        "rule": f"classification tasks with more than {MIN_SHOT} classes; a task enters a fit at k >= its class count",
        "corpora": list(CORPORA),
        "tasks": tasks,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(tasks)} tasks with more than {MIN_SHOT} classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
