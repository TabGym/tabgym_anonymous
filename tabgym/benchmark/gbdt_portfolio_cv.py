"""A tuned GBDT that chooses among a few fixed settings by cross-validation on its support rows.

`tools/tune_gbdt_fewshot.py select` ranks the candidate settings of each GBDT,
task type and support size on the validation tables and keeps the best few as a
portfolio. From `cv_from_k` labeled rows on, `PortfolioCVGBDT` fits each
setting of the portfolio on inner folds of the support rows, scores the pooled
out-of-fold predictions with the protocol metric (ROC AUC on a binary task,
log loss on a multiclass task, RMSE on a regression task), and refits the best
setting on all support rows. Ties go to the setting ranked higher on the
validation tables. When the support rows cannot be split (a class with fewer
than two rows), it fits the first setting of the portfolio, which is the fixed
setting of that support size.

The folds and the score are those of the `portfolio-cv` arm of
`tools/tune_gbdt_fewshot.py compare`, which measured this choice against the
fixed setting on held-out validation tables.
"""

from __future__ import annotations

import math

import numpy as np

FOLDS = 5
SEED = 42


def inner_folds(y, regression: bool) -> list:
    """The inner folds of the support rows, or [] when they cannot be split."""

    from sklearn.model_selection import KFold, StratifiedKFold

    y = np.asarray(y)
    if regression:
        return list(KFold(n_splits=min(FOLDS, len(y)), shuffle=True, random_state=SEED).split(y, y))
    smallest = int(np.bincount(y.astype(int)).min())
    if smallest < 2:
        return []
    return list(StratifiedKFold(n_splits=min(FOLDS, smallest), shuffle=True, random_state=SEED).split(y, y))


class PortfolioCVGBDT:
    """Fit-time choice among `portfolio` (settings, best first) by inner CV.

    `chosen` holds the index of the chosen setting and its out-of-fold score.
    `predict`, `predict_proba` and `classes_` come from the refit model.
    """

    def __init__(self, model: str, seed: int, task_type: str, portfolio: list[dict]):
        if not portfolio:
            raise ValueError("an empty portfolio")
        self.model = model
        self.seed = seed
        self.task_type = task_type
        self.portfolio = portfolio
        self.estimator = None
        self.chosen: dict | None = None

    def _build(self, settings: dict):
        from tabgym.benchmark.episode_baselines import build_model

        return build_model(self.model, self.seed, self.task_type, overrides=dict(settings))

    def _fit_one(self, settings: dict, x, y):
        from tabgym.benchmark.episode_baselines import fit_and_pin_weights

        estimator = self._build(settings)
        fit_and_pin_weights(self.model, estimator, x, y, self.task_type)
        return estimator

    def _oof_score(self, settings: dict, x, y, folds, classes: int) -> float:
        from sklearn.metrics import log_loss, roc_auc_score

        regression = self.task_type == "regression"
        oof = np.zeros(len(y)) if regression else np.zeros((len(y), classes))
        for train, valid in folds:
            estimator = self._fit_one(settings, x.iloc[train], y.iloc[train])
            if regression:
                oof[valid] = np.asarray(estimator.predict(x.iloc[valid]), dtype=float)
                continue
            raw = np.asarray(estimator.predict_proba(x.iloc[valid]))
            order = [int(c) for c in getattr(estimator, "classes_", range(raw.shape[1]))]
            oof[np.ix_(valid, order)] = raw
        target = np.asarray(y)
        if regression:
            return -float(np.sqrt(np.mean((oof - target.astype(float)) ** 2)))
        if classes == 2:
            return float(roc_auc_score(target, oof[:, 1]))
        clipped = np.clip(oof, 1e-12, 1.0)
        return -float(log_loss(target, clipped / clipped.sum(1, keepdims=True), labels=list(range(classes))))

    def fit(self, x, y, cat_features=None):
        import pandas as pd

        y = pd.Series(np.asarray(y), index=x.index)
        regression = self.task_type == "regression"
        folds = inner_folds(y, regression)
        best, best_score = 0, None
        if folds and len(self.portfolio) > 1:
            classes = 0 if regression else int(np.asarray(y).astype(int).max()) + 1
            scores = []
            for settings in self.portfolio:
                try:
                    score = self._oof_score(settings, x, y, folds, classes)
                except Exception:  # a setting that cannot fit a fold is not chosen
                    score = -math.inf
                scores.append(score if math.isfinite(score) else -math.inf)
            best = int(np.argmax(scores))  # ties go to the better validation rank
            # No setting could fit the folds: the first (fixed) setting, and no score to record.
            best_score = scores[best] if math.isfinite(scores[best]) else None
        self.chosen = {"index": best, "settings": self.portfolio[best], "cv_score": best_score,
                       "folds": len(folds)}
        self.estimator = self._fit_one(self.portfolio[best], x, y)
        return self

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict(self, x):
        return self.estimator.predict(x)

    def predict_proba(self, x):
        return self.estimator.predict_proba(x)
