"""Tables a masked arm leaves with no features at all.

A masked arm hides one channel of feature cells. On a table whose features are
all of that channel the frame handed to a tabular baseline is entirely missing,
which most of them refuse: TabPFN raises `All features are ...`, CatBoost and
TabFM raise on the encoded matrix, and only LightGBM predicts. The language
model still plays there, because the prompt keeps the column names, the class
list and the label distribution of the support rows.

Such a table would therefore contribute games between the LLM and whichever
baseline happened to tolerate an empty frame, which is not the comparison the
arm is for. The arm's fit drops it, so every player is rated on the tables they
could all see.

The set is read from the arm's own rendered prompts, so it describes what the
models were actually shown, and cached next to the corpus.
"""

from __future__ import annotations

from tabgym.core.artifacts import list_shards, open_shard_text

import json
import re
from pathlib import Path

#: The mask token each arm's renderer prints, by the arm's benchmark suffix.
ARM_MASK_TOKENS = {"no-numbers": "<NUMBER>", "no-text": "<TEXT>"}

_CELL = re.compile(r'^- ("(?:[^"\\]|\\.)*"): (.*)$', re.M)
_FOLD = re.compile(r"-f\d+$")


def masked_column_share(rendered: Path, token: str) -> dict[str, float]:
    """Fraction of each dataset's feature columns that print as `token`."""

    masked: dict[str, set] = {}
    columns: dict[str, set] = {}
    for shard in list_shards(rendered):
        with open_shard_text(shard) as handle:
            for line in handle:
                record = json.loads(line)
                dataset = _FOLD.sub("", record["source_episode"]["table_id"])
                for name, value in _CELL.findall(record["prompt"]):
                    columns.setdefault(dataset, set()).add(name)
                    if value == token:
                        masked.setdefault(dataset, set()).add(name)
    return {d: len(masked.get(d, ())) / len(cols) for d, cols in columns.items()}


def fully_masked_datasets(corpus_root: Path, arm: str, shots=(32, 16, 8, 4)) -> set[str]:
    """Datasets of `corpus_root` whose every feature column is masked.

    Cached in the corpus root, since it is a property of the render.
    """

    corpus_root = Path(corpus_root)
    cache = corpus_root / "fully-masked-datasets.json"
    if cache.exists():
        return set(json.loads(cache.read_text())["datasets"])
    token = ARM_MASK_TOKENS[arm]
    for k in shots:
        rendered = corpus_root / f"k{k}" / "rendered"
        if not rendered.exists():
            continue
        share = masked_column_share(rendered, token)
        datasets = sorted(d for d, value in share.items() if value >= 1.0)
        cache.write_text(json.dumps({"arm": arm, "shot": k, "datasets": datasets}, indent=2))
        return set(datasets)
    return set()


def arm_corpus_root(benchmark: str, artifact_root: Path | None = None) -> tuple[str, Path] | None:
    """The arm name and rendered-corpus root behind an arm benchmark label."""

    from tabgym.benchmark.protocols import is_aggregate, protocol_family

    if is_aggregate(benchmark):
        return None
    family = protocol_family(benchmark)
    if benchmark == family:
        return None
    arm = benchmark[len(family) + 1:]
    if arm not in ARM_MASK_TOKENS:
        return None
    root = Path(artifact_root or Path.home() / "tabgym-artifacts")
    return arm, root / f"{family}-core-{arm}"


def drop_fully_masked(frame, benchmark: str, artifact_root: Path | None = None):
    """Remove an arm benchmark's rows on the tables the arm leaves featureless.

    A no-op for a plain suite, and for an arm whose corpus is not on this box.
    Returns the frame and the datasets dropped.
    """

    resolved = arm_corpus_root(benchmark, artifact_root)
    if resolved is None:
        return frame, ()
    arm, corpus_root = resolved
    if not corpus_root.exists():
        return frame, ()
    datasets = fully_masked_datasets(corpus_root, arm)
    if not datasets:
        return frame, ()
    drop = frame["benchmark"].eq(benchmark) & frame["dataset_group"].isin(datasets)
    return frame[~drop], tuple(sorted(datasets))
