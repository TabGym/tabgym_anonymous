"""Frozen task-level evaluation for trained tabular policies."""

import importlib

#: The public names and the submodule that defines each one. A name loads its
#: submodule at first use, so a figure script that needs only
#: `tabgym.benchmark.protocols` does not import torch and scikit-learn.
_EXPORTS = {
    "AggregationJobConfig": "aggregate",
    "CheckpointComparisonJobConfig": "aggregate",
    "compare_prediction_artifacts": "aggregate",
    "run_aggregation_job": "aggregate",
    "evaluate_rendered_examples": "task_metrics",
    "EvaluationJobConfig": "job",
    "run_evaluation_job": "job",
}

__all__ = [
    "AggregationJobConfig", "CheckpointComparisonJobConfig", "EvaluationJobConfig",
    "compare_prediction_artifacts", "evaluate_rendered_examples", "run_aggregation_job",
    "run_evaluation_job",
]


def __getattr__(name: str):
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    # `tabgym.benchmark.<submodule>` after a plain `import tabgym.benchmark`.
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
