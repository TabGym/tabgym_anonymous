import json

import numpy as np
import pandas as pd
import pytest

from tabgym.benchmark import episode_baselines as eb
from tabgym.benchmark.gbdt_portfolio_cv import PortfolioCVGBDT, inner_folds

SHALLOW = {"n_estimators": 10, "max_depth": 1, "learning_rate": 0.3, "min_child_weight": 0}
DEEP = {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.3, "min_child_weight": 0}


@pytest.fixture
def params_file(tmp_path, monkeypatch):
    table = {
        "classification": {"xgb": {"4": SHALLOW, "8": SHALLOW}},
        "regression": {"xgb": {"4": SHALLOW, "8": SHALLOW}},
        "portfolio": {"classification": {"xgb": {"8": [SHALLOW, DEEP]}},
                      "regression": {"xgb": {"8": [SHALLOW, DEEP]}}},
        "cv_from_k": 8,
    }
    path = tmp_path / "params.json"
    path.write_text(json.dumps(table))
    monkeypatch.setattr(eb, "GBDT_TUNED_PARAMS_FILE", path)
    eb._tuned_params_table.cache_clear()
    yield path
    eb._tuned_params_table.cache_clear()


def test_portfolio_only_from_cv_from_k(params_file):
    assert eb.tuned_portfolio("xgb-tuned", 4, "classification") == []
    assert eb.tuned_portfolio("xgb-tuned", 8, "classification") == [SHALLOW, DEEP]
    assert eb.tuned_portfolio("xgb-tuned", 256, "regression") == [SHALLOW, DEEP]


def test_inner_folds_need_two_rows_per_class():
    assert inner_folds([0, 0, 1], regression=False) == []
    assert len(inner_folds([0, 0, 1, 1, 1, 0], regression=False)) == 3
    assert len(inner_folds([0.1, 0.2, 0.3], regression=True)) == 3


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_portfolio_cv_fits_and_predicts(params_file, task):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    if task == "classification":
        y = pd.Series((x["a"] > 0).astype(int) + (x["b"] > 1).astype(int))
    else:
        y = pd.Series(x["a"] * 3 + rng.normal(scale=0.1, size=40))
    model = PortfolioCVGBDT("xgb", 1, task, [SHALLOW, DEEP])
    model.fit(x, y)
    assert model.chosen["index"] in (0, 1) and model.chosen["folds"] > 0
    if task == "classification":
        probabilities = model.predict_proba(x.iloc[:5])
        assert probabilities.shape == (5, 3)
        assert np.allclose(probabilities.sum(axis=1), 1)
    else:
        assert model.predict(x.iloc[:5]).shape == (5,)


def test_contract_hash_covers_the_portfolio(params_file):
    with_portfolio = eb.tuned_execution_version("xgb-tuned")
    table = json.loads(params_file.read_text())
    table["cv_from_k"] = 16
    params_file.write_text(json.dumps(table))
    eb._tuned_params_table.cache_clear()
    assert eb.tuned_execution_version("xgb-tuned") != with_portfolio


def test_no_finite_score_is_recorded_as_none(params_file, monkeypatch):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(20, 2)), columns=["a", "b"])
    y = pd.Series(x["a"] * 2.0)

    def fails(*args, **kwargs):  # every setting fails on the folds, as CatBoost does on equal fold targets
        raise ValueError("All train targets are equal")

    model = PortfolioCVGBDT("xgb", 1, "regression", [SHALLOW, DEEP])
    monkeypatch.setattr(model, "_oof_score", fails)
    model.fit(x, y)
    assert model.chosen["index"] == 0 and model.chosen["cv_score"] is None
    assert model.predict(x.iloc[:3]).shape == (3,)


SMALL_MLP = {"n_epochs": 8, "hidden_sizes": [16]}
WIDE_MLP = {"n_epochs": 8, "hidden_sizes": [32, 32], "p_drop": 0.0}


def test_realmlp_reads_its_own_settings_file(params_file, tmp_path, monkeypatch):
    gbdt_version = eb.tuned_execution_version("xgb-tuned")
    path = tmp_path / "realmlp.json"
    path.write_text(json.dumps({"classification": {"realmlp": {"4": SMALL_MLP}},
                                "portfolio": {"classification": {"realmlp": {"8": [SMALL_MLP, WIDE_MLP]}}},
                                "cv_from_k": 8}))
    monkeypatch.setattr(eb, "REALMLP_TUNED_PARAMS_FILE", path)
    eb._tuned_params_table.cache_clear()
    assert eb.tuned_params("realmlp-tuned", 4, "classification") == SMALL_MLP
    assert eb.tuned_portfolio("realmlp-tuned-tile", 16, "classification") == [SMALL_MLP, WIDE_MLP]
    assert eb.tuned_portfolio("xgb-tuned", 8, "classification") == [SHALLOW, DEEP]
    assert eb.tuned_execution_version("xgb-tuned") == gbdt_version
    with pytest.raises(ValueError):
        eb.ensure_model_supports_task("realmlp-tuned-case", "regression")


def test_realmlp_portfolio_cv_fits_and_predicts():
    pytest.importorskip("pytabkit")
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(24, 3)), columns=["a", "b", "c"])
    y = pd.Series((x["a"] > 0).astype(int))
    model = PortfolioCVGBDT("realmlp", 1, "classification", [SMALL_MLP, WIDE_MLP])
    model.fit(x, y)
    assert model.chosen["folds"] > 0
    assert model.predict_proba(x.iloc[:3]).shape == (3, 2)
