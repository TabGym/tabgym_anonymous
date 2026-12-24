"""Inference-time anonymization of the semantic text a tabular model sees.

Used to measure how much a model relies on meaningful column names and,
optionally, the target name and categorical/class values. The `(x, y)` frame is
rewritten before the train/test split in `evaluate_on_dataset`, so every
baseline gets the same frame. Only models that consume column-name or value
text are affected (the LLM baselines and ConTextTab). Trees ignore names and
category relabeling is a bijection; TabPFN keys off the numeric matrix.

Four independently selectable axes (`AnonymizeSpec`):
  - `names`: feature column names become positional letters `a, b, c, ...`,
    then `aa, ab, ...` past 52 (see `column_names`). A bare ASCII letter is one
    token in Llama-3's byte-level BPE; the two-letter names are not, which only
    matters for prompt budgeting.
  - `target`: the target variable name becomes `"Y"`.
  - `values`: object/categorical feature values become `v0, v1, ...` per
    column. Numerics are left intact.
  - `classes`: class label values become `k0, k1, ...`. A bijection, so
    AUC/accuracy is unchanged.

`anonymize_xy` rewrites a frame for the tabular baselines. The tabgym renderer
does not rewrite anything: it looks values up by their originals and prints the
replacement, through `feature_name_map`, `column_value_map` and
`class_value_map`, so an anonymized corpus renders the same cells of the same
rows in the same order as its semantic twin and the two arms stay paired.
"""
from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Tuple

from pandas import DataFrame, Series
from pandas.api.types import is_numeric_dtype

# Single-token positional column names: a..z then A..Z (52 names).
COLUMN_ALPHABET = list(string.ascii_lowercase) + list(string.ascii_uppercase)

# AnonymizeSpec field names; the order is the canonical `tag()` order.
_AXES = ("names", "target", "values", "classes")


def column_names(n: int) -> list[str]:
    """``n`` positional column names, stable and unique for any width.

    The first 52 are exactly ``COLUMN_ALPHABET``, so anonymized runs on narrow
    datasets keep the names they had. Beyond that it continues as a base-52
    odometer (`aa`, `ab`, ...), which is no longer single-token; the alternative
    is refusing the 28% of BeyondArena tasks with more than 52 features (the
    widest has 22,215).
    """
    if n < 0:
        raise ValueError(f"column count cannot be negative: {n}")
    base = len(COLUMN_ALPHABET)
    names = []
    for i in range(n):
        index, letters = i, ""
        while True:
            letters = COLUMN_ALPHABET[index % base] + letters
            index = index // base - 1
            if index < 0:
                break
        names.append(letters)
    return names


def feature_name_map(columns, spec: AnonymizeSpec) -> dict:
    """``{original: rendered}`` for ``columns``, or ``{}`` when names stay.

    Callers must pass a table's canonical column order. Keying on a per-episode
    permutation would give the same column a different letter in every episode.
    """
    columns = list(columns)
    if not spec.names:
        return {}
    return dict(zip(columns, column_names(len(columns))))


def column_value_map(column: Series, spec: AnonymizeSpec) -> dict:
    """``{original: rendered}`` for one feature column, or ``{}`` when values stay.

    Numeric columns are left intact, as in `anonymize_xy`: a number carries no
    semantics to strip, and relabeling it would destroy the ordering a model
    legitimately reads. Callers must pass the table's full column so every
    episode renders one value the same way.
    """
    if not spec.values or is_numeric_dtype(column.dtype):
        return {}
    uniques = sorted(column.dropna().unique(), key=lambda value: str(value))
    return {value: f"v{index}" for index, value in enumerate(uniques)}


def class_value_map(target: Series, spec: AnonymizeSpec) -> dict:
    """``{original: rendered}`` for class labels, or ``{}`` when classes stay.

    A bijection, so every metric is unchanged; it removes only the meaning of
    the label text. Callers must pass the table's full target column, not one
    episode's classes, so a label keeps one token across episodes.
    """
    if not spec.classes:
        return {}
    uniques = sorted(target.dropna().unique(), key=lambda value: str(value))
    return {str(value): f"k{index}" for index, value in enumerate(uniques)}


@dataclass(frozen=True)
class AnonymizeSpec:
    names: bool = False
    target: bool = False
    values: bool = False
    classes: bool = False

    @classmethod
    def from_str(cls, s: str | None) -> "AnonymizeSpec":
        """Parse a comma-separated axis list, e.g. ``"names,target"``.

        ``None`` or ``""`` means all off. Unknown tokens raise, so a typo'd axis
        cannot silently no-op a long sweep."""
        if not s:
            return cls()
        tokens = [t.strip() for t in s.split(",") if t.strip()]
        unknown = [t for t in tokens if t not in _AXES]
        if unknown:
            raise ValueError(
                f"Unknown anonymize axis/axes {unknown}; valid: {list(_AXES)}."
            )
        return cls(**{axis: (axis in tokens) for axis in _AXES})

    def any(self) -> bool:
        return any(getattr(self, axis) for axis in _AXES)

    def tag(self) -> str:
        """Compact, stable suffix from enabled axes (first letter each): `n`, `nt`,
        `ntvc`. Empty string when nothing is enabled."""
        return "".join(axis[0] for axis in _AXES if getattr(self, axis))


def anonymize_xy(x: DataFrame, y: Series, spec: AnonymizeSpec) -> Tuple[DataFrame, Series]:
    """Return anonymized copies of ``(x, y)`` per ``spec``.

    Operates on the full pre-split frame so per-column value maps and the column
    renaming are automatically consistent across the eventual train/test split.
    """
    x = x.copy()
    y = y.copy()

    if spec.values:
        # Remap object/categorical feature values to opaque per-column tokens.
        for col in x.columns:
            if is_numeric_dtype(x[col].dtype):
                continue
            uniques = sorted(x[col].dropna().unique(), key=lambda v: str(v))
            value_map = {v: f"v{j}" for j, v in enumerate(uniques)}
            x[col] = x[col].map(lambda v: value_map.get(v, v))

    if spec.names:
        x = x.rename(columns=feature_name_map(x.columns, spec))

    if spec.classes:
        uniques = sorted(y.dropna().unique(), key=lambda v: str(v))
        class_map = {v: f"k{j}" for j, v in enumerate(uniques)}
        y = y.map(lambda v: class_map.get(v, v))

    if spec.target:
        y = y.rename("Y")

    return x, y
