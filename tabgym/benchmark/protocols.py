"""Which metric each benchmark assigns to each problem kind.

All three suites use the BeyondArena protocol: ROC AUC for binary tables, log
loss for multiclass tables and normalized RMSE for regression tables. STRABLE
and MulTaBench upstream use macro one-vs-rest ROC AUC and R², and their corpus
manifests keep that upstream `eval_metric`; the scorers read this table. The
Elo fit, the aggregation stage and the explorer all decide "which metric is
this table's game played on" and they must agree, so the answer lives here once.
"""

from __future__ import annotations

CLASS_KINDS = ("binary", "multiclass", "regression")
#: Label prefix of the validation corpora.
VALIDATION = "validation"

BENCHMARK_PROTOCOLS: dict[str, dict[str, str]] = {
    "beyondarena": {"binary": "roc_auc", "multiclass": "log_loss", "regression": "normalized_rmse"},
    "strable": {"binary": "roc_auc", "multiclass": "log_loss", "regression": "normalized_rmse"},
    "multabench": {"binary": "roc_auc", "multiclass": "log_loss", "regression": "normalized_rmse"},
    # The control corpus of the memorization audit (tools/make_memorization_control_corpus.py).
    # It is not a reported suite and it is not in AGGREGATE_SUITES.
    "memctl": {"binary": "roc_auc", "multiclass": "log_loss", "regression": "normalized_rmse"},
}


def protocol_family(benchmark: str) -> str:
    """The protocol row a benchmark label reads.

    BeyondArena's evaluation arms (`beyondarena-structural`, `-anonymized`,
    `-class-names`, ...) re-render the same tasks and are scored on the same
    protocol, so any label in that family resolves to the BeyondArena row.
    """

    label = str(benchmark)
    if label in BENCHMARK_PROTOCOLS:
        return label
    # Validation corpora (`validation`, `validation-<pool>`) are scored on the
    # BeyondArena row, as the reference pools that select checkpoints on them.
    if label == VALIDATION or label.startswith(f"{VALIDATION}-"):
        return "beyondarena"
    for family in BENCHMARK_PROTOCOLS:
        if label.startswith(f"{family}-"):
            return family
    raise ValueError(f"{benchmark!r} has no declared protocol; add it to BENCHMARK_PROTOCOLS")


def protocol_metric(benchmark: str, class_kind: str) -> str:
    """The metric a table of `class_kind` is scored on under `benchmark`."""

    table = BENCHMARK_PROTOCOLS[protocol_family(benchmark)]
    try:
        return table[class_kind]
    except KeyError:
        raise ValueError(f"{class_kind!r} is not a problem kind; expected one of {CLASS_KINDS}") from None


#: The pooled label. Its rows are the tables of the three suites in one fit,
#: and each table keeps the protocol metric of its own suite, so a game on a
#: BeyondArena multiclass table is still played on log loss. An evaluation arm
#: that all three suites have pools as ``aggregate-<arm>``.
AGGREGATE = "aggregate"
AGGREGATE_SUITES = ("beyondarena", "strable", "multabench")


def is_aggregate(benchmark: str) -> bool:
    """True for the pooled label and for its arms."""

    label = str(benchmark)
    return label == AGGREGATE or label.startswith(f"{AGGREGATE}-")


def protocol_description(benchmark: str) -> dict[str, str]:
    """The metric of each problem kind as caption text.

    For a suite this is its protocol row. For the pooled label, a kind whose
    metric differs between the suites names the metric of each suite.
    """

    if not is_aggregate(benchmark):
        return dict(BENCHMARK_PROTOCOLS[protocol_family(benchmark)])
    names = {"beyondarena": "BeyondArena", "strable": "STRABLE", "multabench": "MulTaBench"}
    description = {}
    for kind in CLASS_KINDS:
        by_metric: dict[str, list[str]] = {}
        for suite in AGGREGATE_SUITES:
            by_metric.setdefault(BENCHMARK_PROTOCOLS[suite][kind], []).append(names[suite])
        description[kind] = (next(iter(by_metric)) if len(by_metric) == 1 else " or ".join(
            f"{metric} on {' and '.join(suites)}" for metric, suites in by_metric.items()))
    return description
