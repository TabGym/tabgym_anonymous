import numpy as np
import pandas as pd
import pytest

from tabgym.benchmark.episode_baselines import (
    EXECUTION_CONTRACTS,
    TEXT_EMBEDDED_MODELS,
    build_model,
    categoricalize,
    median_filled_frame,
    required_packages,
)


def test_realmlp_contract_and_packages():
    assert EXECUTION_CONTRACTS["realmlp"][0] == "realmlp_execution_version"
    assert "realmlp" in TEXT_EMBEDDED_MODELS
    assert required_packages("realmlp")[:2] == ("pytabkit", "torch")


def test_median_filled_frame_fits_the_fill_on_the_support():
    support = pd.DataFrame({"f0": [1.0, 3.0, np.nan, 5.0], "f1": ["a", "b", "a", None],
                            "f2": [np.nan] * 4})
    query = pd.DataFrame({"f0": [np.nan], "f1": ["zzz"], "f2": [1.0]})
    fit, apply = median_filled_frame(*categoricalize(support.copy(), query.copy()))
    assert list(fit.columns) == ["f0", "f1"] and list(apply.columns) == ["f0", "f1"]
    assert fit["f0"].tolist() == [1.0, 3.0, 3.0, 5.0]
    assert apply.loc[0, "f0"] == 3.0
    assert pd.isna(apply.loc[0, "f1"])


def test_median_filled_frame_without_features_keeps_one_column():
    fit, apply = median_filled_frame(pd.DataFrame({"f0": [np.nan] * 3}), pd.DataFrame({"f0": [1.0]}))
    assert list(fit.columns) == ["bias"] and apply["bias"].tolist() == [0.0]


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_realmlp_fits_a_four_row_support(task_type):
    pytest.importorskip("pytabkit")
    support = pd.DataFrame({"f0": [0.0, 1.0, 2.0, 3.0], "f1": ["a", "b", "a", "b"]})
    query = pd.DataFrame({"f0": [1.5], "f1": ["a"]})
    x_support, x_query = median_filled_frame(*categoricalize(support, query))
    model = build_model("realmlp", 0, task_type)
    if task_type == "regression":
        model.fit(x_support, [0.0, 1.0, 2.0, 3.0])
        assert np.isfinite(model.predict(x_query)[0])
    else:
        model.fit(x_support, [0, 1, 0, 1])
        probabilities = model.predict_proba(x_query)[0]
        assert model.classes_ == [0, 1] and abs(sum(probabilities) - 1) < 1e-5
