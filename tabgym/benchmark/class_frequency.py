"""Reweight saved classification losses to a task's original test frequencies.

This changes the evaluation measure, not the model probabilities or the draw of
labeled rows. Counts must describe the original test split, before pool/query
subsampling. In particular, the packaged query pool is not a substitute for it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math

import numpy as np
from sklearn.metrics import log_loss


def frequency_log_loss(
    rows: Sequence[dict], test_class_counts: Mapping[str, int],
) -> dict:
    """Unweighted and original-frequency log loss of the same predictions.

    Each class's mean loss is weighted by its original test frequency. Repeated
    support draws stay individual predictions, not a probability ensemble.
    Every positive-frequency test class must have scored queries: silently
    renormalizing the observed classes would change the target distribution.
    The input rows use the label-based fields of the native task scorer.
    """

    if not rows:
        raise ValueError("no predictions")
    if any(not math.isfinite(float(count)) or count < 0 or int(count) != count
           for count in test_class_counts.values()):
        raise ValueError("test class counts must be nonnegative integers")
    counts = {str(label): int(count) for label, count in test_class_counts.items()}
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("original test split is empty")
    gold = [str(row["gold_label"]) for row in rows]
    observed = Counter(gold)
    missing = {label for label, count in counts.items() if count > 0} - observed.keys()
    if missing:
        raise ValueError(f"test classes without predictions: {sorted(missing)}")
    unexpected = observed.keys() - {label for label, count in counts.items() if count > 0}
    if unexpected:
        raise ValueError(f"predicted queries absent from original test split: {sorted(unexpected)}")
    labels = sorted(set(counts) | {str(label) for row in rows for label in row["probabilities_by_label"]})
    if len(labels) < 2:
        raise ValueError("log loss requires at least two classes")
    matrix = []
    for row in rows:
        probabilities = row["probabilities_by_label"]
        values = np.array([float(probabilities.get(label, 0.0)) for label in labels])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("probabilities must be finite and nonnegative")
        mass = float(values.sum())
        matrix.append(values / mass if mass > 0 else np.full(len(labels), 1 / len(labels)))
    matrix = np.array(matrix)
    # Sum of weights is one. This also handles unequal numbers of queries or
    # predictions per class; the frequency of the sampled queries is irrelevant.
    weights = np.array([counts[label] / total / observed[label] for label in gold])
    sampled = float(log_loss(gold, matrix, labels=labels))
    weighted = float(log_loss(gold, matrix, labels=labels, sample_weight=weights))
    if not math.isfinite(sampled + weighted):
        raise ValueError("nonfinite log loss")
    return {
        "sampled_log_loss": sampled,
        "original_frequency_log_loss": weighted,
        "prediction_class_counts": dict(sorted(observed.items())),
        "test_class_counts": dict(sorted(counts.items())),
    }
