"""GBDTs tuned on each support set by inner cross-validation, as TabSTAR tunes them.

TabSTAR (github.com/alanarazi7/TabSTAR, `tabstar_paper/baselines/`, classes
`XGBoostOpt`, `LightGBMOpt` and `CatBoostOpt`) tunes each GBDT on the training
rows of a dataset:

- random search (Optuna `RandomSampler(seed=42)`) over the search spaces of
  `suggest_config`;
- 5-fold inner cross-validation, `StratifiedKFold` for classification and
  `KFold` for regression, both `shuffle=True, random_state=42`;
- the mean fold score: ROC AUC (binary), macro one-vs-rest ROC AUC
  (multiclass) or R^2 (regression);
- a refit of the best setting on all training rows.

`InnerCVTunedGBDT` does the same on the support rows of one episode. The
episode baselines fit one model per support set, so the search runs one time
for each (task, support draw) and the refit predicts every query of that draw.

Differences from TabSTAR, all for the few-shot setting:

- A fixed number of trials (`TRIALS`) replaces the 4-hour time budget per
  dataset, so a cell has a known cost and every support set gets the same search.
- The support frame is encoded one time before the search (the e5 text
  features and the category codes of the GBDT frame). These encoders read no
  label, so the folds do not see a target of another fold.
- One process runs the trials (`n_jobs=1`), so the candidates of a support set
  do not depend on thread timing. The cells run as many processes.
- A fold whose training rows lack a class is left out of the trial's mean.
  If no fold of a trial gives a score, the trial does not count. If no trial
  counts, the model fits the first candidate.
"""

from __future__ import annotations

import math
import os

import numpy as np

#: Candidates per support set. TabSTAR runs until its time budget ends.
TRIALS = int(os.environ.get("TABGYM_GBDT_CV_TRIALS", "100"))
FOLDS = 5
SEED = 42
#: Threads per fit. The cells run as many processes, so one thread each.
THREADS = int(os.environ.get("TABGYM_GBDT_CV_THREADS", "1"))
CONTRACT_VERSION = "tabstar-optuna-random-5fold-cv-v1"


def suggest_config(model: str, trial) -> dict:
    """TabSTAR's `get_trial_config` of `model`: the same names, ranges and scales."""

    if model == "xgb":  # tabstar_paper/baselines/xgboost.py, after the TabPFN-v2 paper
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 4000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-7, 1.0, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.2, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.2, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", math.exp(-16), math.exp(5), log=True),
            "alpha": trial.suggest_float("alpha", math.exp(-16), math.exp(2), log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", math.exp(-16), math.exp(2), log=True),
            "gamma": trial.suggest_float("gamma", math.exp(-16), math.exp(2), log=True),
        }
    if model == "light":  # tabstar_paper/baselines/lgbm.py (no subsample_freq, as there)
        return {
            "num_leaves": trial.suggest_int("num_leaves", 5, 50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1.0, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 2000),
            "min_child_weight": trial.suggest_categorical(
                "min_child_weight", [1e-5, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000]),
            "subsample": trial.suggest_float("subsample", 0.2, 0.8),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
            "reg_alpha": trial.suggest_categorical("reg_alpha", [0, 0.1, 1, 2, 5, 7, 10, 50, 100]),
            "reg_lambda": trial.suggest_categorical("reg_lambda", [0, 0.1, 1, 5, 10, 20, 50, 100]),
        }
    if model == "cat":  # tabstar_paper/baselines/catboost.py
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1.0, log=True),
            "random_strength": trial.suggest_int("random_strength", 1, 20),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 20),
            "iterations": trial.suggest_int("iterations", 100, 4000),
        }
    raise ValueError(f"no search space for {model}")


def build(model: str, regression: bool, seed: int, params: dict, threads: int = THREADS):
    """A library model with TabSTAR's fixed settings and the candidate `params`."""

    if model == "xgb":
        from xgboost import XGBClassifier, XGBRegressor

        cls = XGBRegressor if regression else XGBClassifier
        return cls(random_state=seed, n_jobs=threads, verbosity=0, enable_categorical=True, **params)
    if model == "light":
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMRegressor if regression else LGBMClassifier
        return cls(random_state=seed, n_jobs=threads, verbose=-1, **params)
    if model == "cat":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cls = CatBoostRegressor if regression else CatBoostClassifier
        return cls(random_seed=seed, thread_count=threads, verbose=0, allow_writing_files=False, **params)
    raise ValueError(model)


def _fold_score(model: str, regression: bool, seed: int, params: dict, x, y, train, valid,
                cat_features) -> float | None:
    """The validation score of one candidate on one fold, or None."""

    from sklearn.metrics import r2_score, roc_auc_score

    x_train, x_valid = x.iloc[train], x.iloc[valid]
    y_train, y_valid = y[train], y[valid]
    fit_kwargs = {}
    if model == "cat":
        fit_kwargs["cat_features"] = cat_features
    if regression:
        if np.unique(y_train).size < 2:
            return None
        estimator = build(model, True, seed, params)
        if model == "cat":
            # TabSTAR scores a CatBoost fold at its best iteration on the fold.
            fit_kwargs.update(eval_set=(x_valid, y_valid), use_best_model=True)
        estimator.fit(x_train, y_train, **fit_kwargs)
        return float(r2_score(y_valid, estimator.predict(x_valid)))
    present = np.unique(y_train)
    if present.size < 2 or np.unique(y_valid).size < 2:
        return None
    # Codes 0..m-1 for the classes of this fold's training rows (XGBoost needs them).
    code_of = {label: code for code, label in enumerate(present)}
    estimator = build(model, False, seed, params)
    if model == "cat":
        known = np.isin(y_valid, present)
        if known.any():
            fit_kwargs.update(eval_set=(x_valid[known], np.array([code_of[v] for v in y_valid[known]])),
                              use_best_model=True)
    estimator.fit(x_train, np.array([code_of[v] for v in y_train]), **fit_kwargs)
    raw = np.asarray(estimator.predict_proba(x_valid))
    classes = np.unique(y)
    probabilities = np.zeros((len(valid), classes.size))
    for column, label in enumerate(present):
        probabilities[:, int(np.searchsorted(classes, label))] = raw[:, column]
    if classes.size == 2:
        return float(roc_auc_score(y_valid == classes[1], probabilities[:, 1]))
    seen = np.unique(y_valid)
    columns = [int(np.searchsorted(classes, label)) for label in seen]
    scores = probabilities[:, columns]
    scores = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-12, None)
    if seen.size == 2:
        return float(roc_auc_score(y_valid == seen[1], scores[:, 1]))
    return float(roc_auc_score(y_valid, scores, multi_class="ovr", average="macro", labels=seen))


def folds(y, regression: bool):
    """TabSTAR's inner folds of the support rows."""

    import warnings

    from sklearn.model_selection import KFold, StratifiedKFold

    if regression:
        return list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y))))
    counts = np.unique(y, return_counts=True)[1]
    if counts.max() < FOLDS:
        return list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y))))
    with warnings.catch_warnings():
        # A class with fewer than 5 rows is spread over fewer folds.
        warnings.simplefilter("ignore", UserWarning)
        return list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


class InnerCVTunedGBDT:
    """One GBDT tuned on its support rows by TabSTAR's random search and 5-fold CV.

    `fit` searches, then refits the best candidate on all rows. `predict`,
    `predict_proba` and `classes_` come from the refit model. `chosen` holds
    the index of the best candidate, its settings and its mean fold score.
    """

    def __init__(self, model: str, seed: int, task_type: str, trials: int = TRIALS):
        self.model = model
        self.random_state = seed
        self.regression = task_type == "regression"
        self.trials = trials
        self.estimator = None
        self.chosen: dict | None = None

    def fit(self, x, y, cat_features=None):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        y = np.asarray(y)
        splits = folds(y, self.regression)

        def objective(trial):
            params = suggest_config(self.model, trial)
            scores = []
            for train, valid in splits:
                try:
                    score = _fold_score(self.model, self.regression, SEED, params, x, y, train, valid,
                                        cat_features)
                except Exception:  # a candidate that cannot fit one fold
                    score = None
                if score is not None and math.isfinite(score):
                    scores.append(score)
            trial.set_user_attr("folds", len(scores))
            if not scores:
                raise optuna.TrialPruned()  # no fold gave a score: the trial does not count
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=SEED))
        study.optimize(objective, n_trials=self.trials, n_jobs=1)
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if done:
            best = study.best_trial
            params = suggest_config(self.model, optuna.trial.FixedTrial(best.params))
            self.chosen = {"trial": best.number, "params": params, "cv_score": float(best.value),
                           "folds": best.user_attrs.get("folds")}
        else:
            params = suggest_config(self.model, optuna.trial.FixedTrial(study.trials[0].params))
            self.chosen = {"trial": 0, "params": params, "cv_score": None, "folds": 0}
        self.estimator = build(self.model, self.regression, self.random_state, params)
        kwargs = {"cat_features": cat_features} if self.model == "cat" else {}
        self.estimator.fit(x, y, **kwargs)
        return self

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict(self, x):
        return self.estimator.predict(x)

    def predict_proba(self, x):
        return self.estimator.predict_proba(x)
