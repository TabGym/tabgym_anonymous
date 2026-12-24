"""RoFE text features of the `tabpfnv3p5-rofe` episode baseline."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from tabgym.benchmark import episode_baselines as eb


def test_rofe_scores_width_and_geometry():
    rng = np.random.default_rng(0)
    support, query = rng.normal(size=(8, 384)), rng.normal(size=(3, 384))
    a_fit, a_query = eb.rofe_scores(support, query, (5, 0, 1))
    b_fit, _ = eb.rofe_scores(support, query, (5, 1, 1))
    assert a_fit.shape == (8, 7) and a_query.shape == (3, 7)  # width n - 1
    # A rotation keeps the distances of the unrotated PCA scores.
    distances = lambda z: np.linalg.norm(z[:, None] - z[None], axis=-1)
    np.testing.assert_allclose(distances(a_fit), distances(b_fit), atol=1e-4)
    assert not np.allclose(a_fit, b_fit)
    again, _ = eb.rofe_scores(support, query, (5, 0, 1))
    np.testing.assert_array_equal(a_fit, again)


def test_rofe_width_cap_and_single_row():
    rng = np.random.default_rng(1)
    fit, _ = eb.rofe_scores(rng.normal(size=(300, 384)), rng.normal(size=(1, 384)), (1, 0, 0))
    assert fit.shape[1] == eb.ROFE_MAX_WIDTH
    fit, query = eb.rofe_scores(rng.normal(size=(1, 384)), rng.normal(size=(1, 384)), (1, 0, 0))
    assert fit.shape == (1, 0) and query.shape == (1, 0)


def test_rofe_model_maps_to_base_contracts():
    assert eb.base_model_name("tabpfnv3p5-rofe") == "tabpfnv3p5"
    field, version = eb.EXECUTION_CONTRACTS["tabpfnv3p5-rofe"]
    assert field == "tabpfnv35_rofe_execution_version"
    assert version != eb.EXECUTION_CONTRACTS["tabpfnv3p5"][1]
    assert "tabpfn" in eb.required_packages("tabpfnv3p5-rofe")


def test_feature_passes(monkeypatch):
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x y", "z w", "q r"]})
    episode = SimpleNamespace(feature_ids=("a", "b"), query_row_id=2, episode_seed=11)
    calls = []

    def fake_features_for(model, frame, ids, support, query, image_root=None, rofe=None):
        calls.append(rofe)
        return "support", "query"

    monkeypatch.setattr(eb, "features_for", fake_features_for)
    monkeypatch.setattr(eb, "image_positions_of", lambda frame, ids: [])
    monkeypatch.setattr(eb, "text_columns_of", lambda frame, ids, skip=(): [1])
    assert len(eb.feature_passes("tabpfnv3p5-rofe", frame, episode, [0, 1])) == eb.ROFE_ROTATIONS
    assert calls == [(11, k) for k in range(eb.ROFE_ROTATIONS)]
    calls.clear()
    assert len(eb.feature_passes("tabpfnv3p5", frame, episode, [0, 1])) == 1
    monkeypatch.setattr(eb, "text_columns_of", lambda frame, ids, skip=(): [])
    assert len(eb.feature_passes("tabpfnv3p5-rofe", frame, episode, [0, 1])) == 1
    assert calls == [None, None]


def test_mean_pass_probabilities(monkeypatch):
    monkeypatch.setattr(eb, "fit_and_pin_weights", lambda *args: None)
    outputs = iter([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
    model = SimpleNamespace(classes_=[0, 1], predict_proba=lambda x: [next(outputs)])
    labels = pd.Series(["no", "yes"])
    predicted, probabilities = eb.mean_pass_probabilities(
        "tabpfnv3p5-rofe", model, [(None, None)] * 3, labels, ["no", "yes"], "classification")
    assert predicted == "yes"
    np.testing.assert_allclose([probabilities["no"], probabilities["yes"]], [1.4 / 3, 1.6 / 3])


def test_causilo_rofe_is_a_rofe_model_of_causilo():
    assert eb.ROFE_MODELS["causilo-rofe"] == "causilo" and eb.base_model_name("causilo-rofe") == "causilo"
    field, version = eb.EXECUTION_CONTRACTS["causilo-rofe"]
    assert field == "causilo_rofe_execution_version" and "rofe-pca256-haar4" in version
    assert version != eb.EXECUTION_CONTRACTS["causilo"][1] and "e5-small-v2-pca30" not in version
