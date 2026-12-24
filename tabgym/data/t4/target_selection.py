"""Target-column selectors for T4 parquet tables.

Vendored from `rtfm/rtfm/datasets/target_selection.py` (+ helpers from
`rtfm/rtfm/datasets/data_utils.py`). T4 tables don't carry a marked label
column, so we have to pick one per table. Two implementations:

- `T4TargetSelector` — rule-based heuristic (no extra deps), stochastic.
- `ModelBasedTargetSelector` — xgboost classifier scoring each column's
  "target-ness" (deterministic with `selection_method="max"`, matches the
  production path used to train TabuLa-8B).

The xgboost classifier is `xgb_target_quality_scorer.json` next to this module
(a copy of `rtfm/rtfm/models/xgb_target_quality_scorer_f57215a6-…json`).
"""
from __future__ import annotations

import datetime
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from collections.abc import Sequence

import numpy as np
import pandas as pd
from nltk import word_tokenize
from scipy.stats import entropy
from xgboost import XGBClassifier


_XGB_MODEL_PATH = str(Path(__file__).parent / "xgb_target_quality_scorer.json")


_GENERIC_METRICS = (
    "missing", "missing_frac", "most_frequent_count", "most_frequent_frac",
    "least_frequent_count", "least_frequent_frac", "entropy",
)
_TYPE_METRICS = {
    "num": ("kurtosis", "skewness", "mad", "std", *_GENERIC_METRICS),
    "bool": ("bool_mean", *_GENERIC_METRICS),
    "obj": (
        "n_unique", "min_length", "max_length", "mean_length",
        "median_length", *_GENERIC_METRICS,
    ),
    "dt": (
        "time_span_secs", "time_span_days", "time_span_years",
        "timedelta_mean", "is_monotonic", *_GENERIC_METRICS,
    ),
}


def _generic_column_metrics(ser: pd.Series) -> dict[str, float]:
    """Reproduce the feature contract used to train the bundled scorer.

    The original scorer depended on ``tabliblib.SingleColumnSummarizer``.  Its
    pinned release cannot import on Python 3.11 because ``TableSummarizer`` has
    mutable dataclass defaults.  Keeping this small, explicit implementation
    beside the frozen model makes the model/features pair executable and
    auditable without changing target-selection semantics.
    """

    missing = int(ser.isnull().sum())
    observed = len(ser) - missing
    counts = ser.value_counts()
    most = counts.iloc[0] if not counts.empty else 0
    least = counts.iloc[-1] if not counts.empty else 0
    probabilities = counts / observed if observed else counts
    return {
        "missing": missing,
        "missing_frac": missing / len(ser) if len(ser) else np.nan,
        "most_frequent_count": most,
        "most_frequent_frac": most / observed if observed else 0,
        "least_frequent_count": least,
        "least_frequent_frac": least / observed if observed else 0,
        "entropy": entropy(probabilities) if observed else 0,
    }


def _summarize_column(ser: pd.Series) -> pd.Series:
    """Return the exact feature namespace expected by the frozen XGBoost model."""

    values = {f"{prefix}_{metric}": np.nan
              for prefix, metrics in _TYPE_METRICS.items() for metric in metrics}
    generic = _generic_column_metrics(ser)

    # Preserve the scorer-training implementation's dispatch order exactly.
    # pandas treats bool as numeric, so boolean columns intentionally enter the
    # numeric branch; reordering these checks would change target scores.
    if pd.api.types.is_numeric_dtype(ser):
        prefix = "num"
        clean = ser.dropna()
        mean = np.mean(clean)
        specific = {
            "kurtosis": pd.Series.kurtosis(clean),
            "skewness": pd.Series.skew(clean),
            "mad": np.mean(np.abs(clean - mean)),
            "std": np.std(clean, ddof=1),
        }
    elif pd.api.types.is_bool_dtype(ser):
        prefix = "bool"
        specific = {"bool_mean": ser.mean()}
    elif pd.api.types.is_datetime64_any_dtype(ser):
        prefix = "dt"
        clean = ser.sort_values().dropna()
        if len(clean) > 1:
            span = clean.max() - clean.min()
            span_secs = span.total_seconds()
            delta_mean = clean.diff().iloc[1:].mean().total_seconds()
        else:
            span_secs = delta_mean = 0
        specific = {
            "time_span_secs": span_secs,
            "time_span_days": span_secs / (24 * 3600),
            "time_span_years": span_secs / (24 * 3600 * 365.25),
            "timedelta_mean": delta_mean,
            "is_monotonic": float(ser.is_monotonic_increasing or ser.is_monotonic_decreasing),
        }
    else:
        prefix = "obj"
        lengths = ser.astype(str).str.len()
        specific = {
            "n_unique": ser.nunique(),
            "min_length": lengths.min(),
            "max_length": lengths.max(),
            "mean_length": lengths.mean(),
            "median_length": lengths.median(),
        }

    values.update({f"{prefix}_{key}": value for key, value in {**specific, **generic}.items()})
    name = str(ser.name)
    values.update({
        "header_num_chars": len(name),
        "header_num_underscore": len(re.findall("_", name)),
        # A column header is already a single line. ``preserve_line=True`` keeps
        # NLTK's Treebank word tokenization while avoiding ``sent_tokenize``,
        # which otherwise requires an externally downloaded punkt resource. A
        # fresh CI/Cluster environment must be able to score targets from the
        # locked Python environment alone.
        "header_num_words": len(word_tokenize(name, preserve_line=True)),
    })
    return pd.Series(values)


@dataclass
class TargetConfig:
    target_selector_cls: Literal["T4TargetSelector", "ModelBasedTargetSelector"] = "ModelBasedTargetSelector"
    model_path: str = _XGB_MODEL_PATH
    selection_method: Literal["max", "topk", "temperature"] = "max"
    k: int = 3
    temperature: float = 1.0

    labels_require_nonunique: bool = True
    labels_min_unique_values: int = 2
    labels_drop_numeric: bool = False
    labels_p_numeric: float = 0.1
    labels_drop_dates: bool = True
    max_target_choices: int = 8
    max_target_len_chars: int = 256


class NoTargetCandidatesError(ValueError):
    """Raised when there are no valid targets in a dataframe."""


def _is_array_type(x) -> bool:
    return isinstance(x, (np.ndarray, pd.Series, list, tuple))


def _bytes_to_str(byte_data: bytes) -> str:
    for encoding in ("utf-8", "ascii", "iso-8859-1"):
        try:
            return byte_data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Failed to decode bytes using common encodings.")


def _make_object_json_serializable(x) -> str | list[str]:
    if _is_array_type(x):
        return [_make_object_json_serializable(e) for e in x]
    if pd.isnull(x):
        return str(x)
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):
        return _bytes_to_str(x)
    if isinstance(x, (datetime.time, pd.Timestamp, pd.Timedelta, pd.Period, np.datetime64)):
        return x.isoformat() if hasattr(x, "isoformat") else str(x)
    return str(x)


def _is_date_column(ser: pd.Series) -> bool:
    return (
        pd.core.dtypes.common.is_datetime_or_timedelta_dtype(ser)
        or pd.core.dtypes.common.is_datetime64_dtype(ser)
        or pd.core.dtypes.common.is_datetime64tz_dtype(ser)
    )


def _is_numeric(s) -> bool:
    return bool(re.match(r"^-?\d+(\.+\d+)?$", str(s)))


def _is_numeric_series(vals: pd.Series | Sequence[str]) -> bool:
    return all(_is_numeric(x) for x in vals)


def _is_valid_target_column(
    cfg: TargetConfig,
    ser: pd.Series,
    unique_values_serializable: Sequence[str],
) -> bool:
    name = str(ser.name)
    if "Unnamed:" in name:
        return False
    if cfg.labels_drop_dates and _is_date_column(ser):
        return False
    if ser.nunique() < cfg.labels_min_unique_values:
        return False

    all_numeric = _is_numeric_series(unique_values_serializable)
    if (
        cfg.labels_require_nonunique
        and ser.nunique() == len(ser)
        and (not cfg.labels_drop_numeric and all_numeric)
    ):
        return False
    if (
        cfg.labels_drop_numeric
        and all_numeric
        and set(unique_values_serializable) != {"0", "1"}
    ):
        return False
    return not any(len(str(x)) > cfg.max_target_len_chars for x in unique_values_serializable)


@dataclass
class _SelectorBase:
    config: TargetConfig


@dataclass
class T4TargetSelector(_SelectorBase):
    """Random selection from columns passing heuristic filters."""

    def __call__(self, df: pd.DataFrame) -> tuple[str, Sequence[str]]:
        candidates: dict = {}
        for c in df.columns:
            try:
                unique_vals = df[c].apply(_make_object_json_serializable).unique()
                if _is_valid_target_column(self.config, df[c], unique_vals):
                    candidates[c] = unique_vals
            except TypeError as te:
                if "unhashable type" in str(te):
                    continue
                raise

        if not candidates:
            raise NoTargetCandidatesError

        cand_names = list(candidates.keys())
        numeric_count = sum(_is_numeric_series(v) for v in candidates.values())
        nonnumeric_count = len(cand_names) - numeric_count
        p = self.config.labels_p_numeric

        if numeric_count and nonnumeric_count:
            probs = np.array([
                p / numeric_count if _is_numeric_series(v) else (1 - p) / nonnumeric_count
                for v in candidates.values()
            ])
            probs = probs / probs.sum()
        else:
            probs = None

        chosen = np.random.choice(cand_names, p=probs)
        return chosen, list(candidates[chosen])


@dataclass
class ModelBasedTargetSelector(_SelectorBase):
    """Score columns with a bundled XGBoost classifier; pick max (or sample)."""

    def __post_init__(self):
        self._clf = XGBClassifier()
        self._clf.load_model(self.config.model_path)

    def _score_column(self, ser: pd.Series) -> float:
        feats = _summarize_column(ser)
        feats = feats[self._clf.get_booster().feature_names]
        proba = self._clf.predict_proba([feats]).flatten()
        return float(proba[-1]) if len(proba) > 1 else float(proba[0])

    def score_columns(self, df: pd.DataFrame) -> pd.Series:
        """Target-ness score of every scorable column, highest first."""

        scores = defaultdict(float)
        for c in df.columns:
            try:
                scores[c] = self._score_column(df[c])
            except Exception as exc:
                logging.warning("ModelBasedTargetSelector skipping %s: %s", c, exc)

        if not scores:
            raise NoTargetCandidatesError
        return pd.Series(scores).sort_values(ascending=False, kind="stable")

    def __call__(self, df: pd.DataFrame) -> tuple[str, Sequence[str]]:
        scores_ser = self.score_columns(df)
        method = self.config.selection_method
        if method == "max":
            chosen = scores_ser.idxmax()
        elif method == "topk":
            top = scores_ser.nlargest(self.config.k)
            top_norm = top.values.astype(np.float64)
            top_norm = top_norm / top_norm.sum()
            chosen = np.random.choice(top.index, p=top_norm)
        elif method == "temperature":
            s = scores_ser.values.astype(np.float64)
            s = s ** (1.0 / self.config.temperature)
            s = s / s.sum()
            chosen = np.random.choice(scores_ser.index, p=s)
        else:
            raise NotImplementedError(method)

        classes = df[chosen].apply(_make_object_json_serializable).unique().tolist()
        return chosen, classes
