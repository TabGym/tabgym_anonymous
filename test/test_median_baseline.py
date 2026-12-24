import pandas as pd

from tabgym.benchmark.episode_baselines import (
    MEAN_CLASSIFICATION_NA_MESSAGE,
    MEDIAN_CLASSIFICATION_NA_MESSAGE,
    ensure_model_supports_task,
    required_packages,
    support_mean,
    support_median,
)


def test_support_median_is_the_median_of_the_support_targets():
    assert support_median(pd.Series([3.0, 1.0, 10.0])) == 3.0
    assert support_median(pd.Series([1.0, 2.0, 3.0, 4.0])) == 2.5


def test_support_median_accepts_regression_only():
    ensure_model_supports_task("median", "regression")
    try:
        ensure_model_supports_task("median", "classification")
    except ValueError as error:
        assert str(error) == MEDIAN_CLASSIFICATION_NA_MESSAGE
    else:
        raise AssertionError("median classification must be rejected")


def test_support_mean_is_the_mean_of_the_support_targets():
    assert support_mean(pd.Series([3.0, 1.0, 11.0])) == 5.0


def test_support_mean_accepts_regression_only():
    ensure_model_supports_task("mean", "regression")
    try:
        ensure_model_supports_task("mean", "classification")
    except ValueError as error:
        assert str(error) == MEAN_CLASSIFICATION_NA_MESSAGE
    else:
        raise AssertionError("mean classification must be rejected")


def test_constant_regression_baselines_import_no_package():
    assert required_packages("mean") == ()
    assert required_packages("median") == ()
