"""One table names each benchmark's metric per problem kind.

All three suites score binary tables by ROC AUC, multiclass by log loss and
regression by normalized RMSE, the BeyondArena protocol. Reading the wrong row
reports a different benchmark under the right name.
"""

import pytest

from tabgym.benchmark.protocols import BENCHMARK_PROTOCOLS, protocol_family, protocol_metric


def test_each_suite_has_all_three_kinds():
    for benchmark, table in BENCHMARK_PROTOCOLS.items():
        assert set(table) == {"binary", "multiclass", "regression"}, benchmark


@pytest.mark.parametrize("benchmark,kind,metric", [
    ("beyondarena", "multiclass", "log_loss"),
    ("beyondarena", "regression", "normalized_rmse"),
    ("strable", "multiclass", "log_loss"),
    ("strable", "regression", "normalized_rmse"),
    ("multabench", "binary", "roc_auc"),
    ("multabench", "multiclass", "log_loss"),
    ("multabench", "regression", "normalized_rmse"),
])
def test_metric_per_kind(benchmark, kind, metric):
    assert protocol_metric(benchmark, kind) == metric


@pytest.mark.parametrize("label", [
    "beyondarena-structural", "beyondarena-anonymized", "beyondarena-names-target",
    "beyondarena-values-classes", "beyondarena-class-names", "beyondarena-iid",
])
def test_beyondarena_arms_resolve_to_its_row(label):
    assert protocol_family(label) == "beyondarena"
    assert protocol_metric(label, "multiclass") == "log_loss"


@pytest.mark.parametrize("label", [
    "validation", "validation-kmix-4-32-median", "validation-reg-tail100-median",
])
def test_validation_labels_resolve_to_the_beyondarena_row(label):
    assert protocol_family(label) == "beyondarena"
    assert protocol_metric(label, "regression") == "normalized_rmse"


def test_every_suite_uses_the_beyondarena_protocol():
    for benchmark, table in BENCHMARK_PROTOCOLS.items():
        assert table == BENCHMARK_PROTOCOLS["beyondarena"], benchmark


def test_unknown_benchmark_is_refused():
    with pytest.raises(ValueError):
        protocol_metric("tabarena", "binary")
    with pytest.raises(ValueError):
        protocol_metric("strable", "ordinal")


def test_every_protocol_metric_is_a_registered_table_metric():
    """Every protocol name resolves to a scorer, aside from one documented alias.

    ``normalized_rmse`` is what this tidy/explorer/rating namespace calls
    BeyondArena's regression metric; ``TABLE_METRICS`` and the aggregation
    store the same quantity under ``root_mean_squared_error``
    (``tabgym.benchmark.aggregate._protocol_metric`` maps one to the other).
    """

    from tabgym.benchmark.task_metrics import TABLE_METRICS

    for table in BENCHMARK_PROTOCOLS.values():
        for metric in table.values():
            if metric == "normalized_rmse":
                continue
            assert metric in TABLE_METRICS, metric
