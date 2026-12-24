"""MulTaBench's own Causilo 1.5 (commit 404f996) behind fit, predict and predict_proba.

`causilo-case` must match the leaderboard entry `Causilo 1.5 (CASE)`, so it
runs upstream's `Causilo15` with its whole preprocessing (feature types, date
parts, category dtypes, e5-small text with PCA 30, label encoding, seed 42)
on the raw columns plus the CASE columns, as upstream's `CaseInterface` gives
them. It needs the venv of `ops/requirements/causilo15-upstream-py311.txt`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MULTABENCH_COMMIT = "404f996bc16de82891ef3d0bd90a352656a7f3ae"


def cap_column_pca() -> None:
    """Fit upstream's column PCA (e5 text, 30 components) with at most as many components as rows.

    Upstream always fits on 10,000 rows. A support set of k < 30 rows would
    make `PCA(n_components=30)` raise, so this one change caps the count at
    `min(30, rows, width)`, the rule of CASE's own `CaseTransformer` and of
    our e5 features. Everything else stays upstream's.
    """

    from multabench.encoders import column_encoders as ce
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if getattr(ce.ColumnEncoder, "_pca_capped", False):
        return

    def fit(self, embeddings):
        width = min(ce.PCA_COMPONENTS, *np.asarray(embeddings).shape)
        self.reduction = make_pipeline(StandardScaler(), PCA(n_components=width, random_state=ce.SEED)).fit(embeddings)
        return self

    def features(self):
        width = self.reduction[-1].n_components_
        return [f"{self.col}_{self.SUFFIX}_pca_{i}" for i in range(width)]

    ce.ColumnEncoder.fit = fit
    ce.ColumnEncoder.features = property(features)
    ce.ColumnEncoder._pca_capped = True


class UpstreamCausilo15:
    """One upstream `Causilo15` per problem type, kept between fits so that its weights stay loaded."""

    def __init__(self, task_type: str):
        self.task_type = task_type
        self._models: dict[str, object] = {}
        self.model = None

    def _problem(self, y) -> str:
        if self.task_type == "regression":
            return "REGRESSION"
        return "BINARY" if pd.Series(y).nunique() == 2 else "MULTICLASS"

    def _model(self, problem: str):
        if problem not in self._models:
            import torch
            from multabench.baselines.causilo15 import Causilo15
            from multabench.datasets.objects import SupervisedTask

            cap_column_pca()
            device = torch.device("cuda" if torch.cuda.device_count() > 0 else "cpu")
            self._models[problem] = Causilo15(problem_type=SupervisedTask[problem], device=device)
        return self._models[problem]

    def fit(self, x: pd.DataFrame, y) -> "UpstreamCausilo15":
        self.model = self._model(self._problem(y))
        self.model.fit(x.copy(), pd.Series(np.asarray(y), index=x.index, name="target"))
        if self.task_type != "regression":
            self.classes_ = np.asarray(self.model.target_transformer.classes_)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        processed, _ = self.model.transform_preprocessor(x=x.copy(), y=None)
        return np.asarray(self.model.model_.predict_proba(processed))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.task_type == "regression":
            return np.asarray(self.model.predict(x.copy()), dtype=float)
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
