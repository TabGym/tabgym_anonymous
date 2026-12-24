import numpy as np
import pandas as pd

from tabgym.benchmark.episode_baselines import (
    EXECUTION_CONTRACTS,
    LOGREG_REGRESSION_NA_MESSAGE,
    build_model,
    categoricalize,
    ensure_model_supports_task,
    linear_frame,
    required_packages,
)


def test_logreg_accepts_classification_only():
    ensure_model_supports_task("logreg", "classification")
    try:
        ensure_model_supports_task("logreg", "regression")
    except ValueError as error:
        assert str(error) == LOGREG_REGRESSION_NA_MESSAGE
    else:
        raise AssertionError("logreg regression must be rejected")
    assert required_packages("logreg")[0] == "sklearn"
    assert EXECUTION_CONTRACTS["logreg"][0] == "logreg_execution_version"


def test_linear_frame_fits_every_statistic_on_the_support():
    support = pd.DataFrame({
        "f0": [1.0, 3.0, np.nan, 5.0],
        "f1": ["a", "b", "a", None],
        "f2": [np.nan] * 4,
        "f3": [2.0] * 4,
    })
    query = pd.DataFrame({"f0": [np.nan], "f1": ["zzz"], "f2": [1.0], "f3": [7.0]})
    fit, apply = linear_frame(*categoricalize(support.copy(), query.copy()))
    assert list(fit.columns) == ["f0_na", "f0", "f1_c0", "f1_c1", "f3"]
    assert list(apply.columns) == list(fit.columns)
    # Support mean 3, so the missing query cell sits at the center.
    assert apply.loc[0, "f0"] == 0.0 and apply.loc[0, "f0_na"] == 1.0
    assert abs(fit["f0"].mean()) < 1e-12
    # A level the support did not show is all zeros.
    assert apply.loc[0, ["f1_c0", "f1_c1"]].tolist() == [0.0, 0.0]
    # A constant column keeps scale 1.
    assert apply.loc[0, "f3"] == 5.0


def test_linear_frame_without_features_fits_the_prior():
    support = pd.DataFrame({"f0": [np.nan, np.nan, np.nan]})
    query = pd.DataFrame({"f0": [1.0]})
    fit, apply = linear_frame(*categoricalize(support.copy(), query.copy()))
    model = build_model("logreg", 0, "classification")
    model.fit(fit, [0, 0, 1])
    probabilities = model.predict_proba(apply)[0]
    assert probabilities[0] > probabilities[1]
