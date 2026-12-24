"""`causilo-tile` and `causilo-case` in tabgym/benchmark/episode_baselines.py, with stub caches."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tile")

from tabgym.benchmark import episode_baselines as eb  # noqa: E402
from tabgym.benchmark import tile_features as tf  # noqa: E402
from tabgym.benchmark.case_features import CaseCache  # noqa: E402


def table(text=True):
    n = 12
    data = {"price": np.arange(n, dtype=float), "colour": [["red", "blue"][i % 2] for i in range(n)]}
    if text:
        data["review"] = [f"a long review with words {i}" for i in range(n)]
    features = pd.DataFrame(data, index=[f"r{i}" for i in range(n)])
    target = pd.Series([["yes", "no"][i % 3 == 0] for i in range(n)], index=features.index)
    return SimpleNamespace(table_id="st-demo-f0", features=features, target=target)


def episode(t, support, query):
    return SimpleNamespace(table_id=t.table_id, support_row_ids=tuple(support), query_row_id=query,
                           feature_ids=tuple(reversed(list(t.features.columns))), episode_seed=7,
                           task_type=SimpleNamespace(value="classification"), class_choices=("no", "yes"),
                           regression_scale=None)


@pytest.fixture
def caches(tmp_path, monkeypatch):
    monkeypatch.setenv("TABGYM_TILE_CACHE", str(tmp_path / "tile"))
    monkeypatch.setenv("TABGYM_CASE_CACHE", str(tmp_path / "case"))
    return tmp_path


def fill_tile(t, directory):
    frame = t.features
    texts, _ = tf.serialize_rows(frame)
    columns = tf.object_columns(frame)
    rng = np.random.default_rng(0)
    tf.TileCache(directory / "tile", t.table_id).write(
        texts, columns, rng.standard_normal((len(texts), len(columns), 8)).astype(np.float16))


def test_contract_strings():
    base = eb.CAUSILO_EXECUTION_VERSION
    assert base.endswith(eb.TEXT_EMBEDDING_SUFFIX)
    assert eb.CAUSILO_TILE_EXECUTION_VERSION == (
        base.removesuffix(eb.TEXT_EMBEDDING_SUFFIX) + "-tile-85f3c6b-llama3.1-8b-d04e592b-l14-te-drop-v1")
    assert eb.CAUSILO_CASE_EXECUTION_VERSION == (
        "causilo-1.5.1-multabench-404f996-upstream-preprocessing-textpca-cap-case-f0bbd5a-bf2775b4-crossfit-pca32-v4")
    assert eb.EXECUTION_CONTRACTS["causilo-tile"] == ("causilo_tile_execution_version",
                                                      eb.CAUSILO_TILE_EXECUTION_VERSION)
    assert eb.EXECUTION_CONTRACTS["causilo-case"] == ("causilo_case_execution_version",
                                                      eb.CAUSILO_CASE_EXECUTION_VERSION)
    assert eb.base_model_name("causilo-tile") == eb.base_model_name("causilo-case") == "causilo"


def test_tile_frame_replaces_e5(caches):
    t = table()
    fill_tile(t, caches)
    s, q = eb.features_for("causilo-tile", t.features, episode(t, [], "r0").feature_ids,
                           [f"r{i}" for i in range(8)], ["r9", "r10"],
                           support_target=t.target.loc[[f"r{i}" for i in range(8)]],
                           table_id=t.table_id, task_type="classification")
    assert any(c.startswith("review_txt_pca_") for c in s.columns)
    assert not any(c.startswith("f") and "_e5_" in c for c in s.columns)
    assert list(q.index) == ["r9", "r10"] and s.attrs["tile_target_encoding"] in ("default", "dropped")


def test_case_frame_appends(caches):
    t = table(text=False)
    support, queries = [f"r{i}" for i in range(6)], ["r8"]
    rows = support + queries
    CaseCache(caches / "case").write(t.table_id, support, rows, np.random.default_rng(1).standard_normal((7, 20)))
    ids = episode(t, support, "r8").feature_ids
    s, q = eb.features_for("causilo-case", t.features, ids, support, queries,
                           support_target=t.target.loc[support], table_id=t.table_id,
                           task_type="classification")
    # The raw columns in table order, as upstream's CaseInterface gives them, then CASE's.
    assert list(s.columns) == list(t.features.columns) + [f"lm_pca_{i}" for i in range(6)]
    pd.testing.assert_frame_equal(q[list(t.features.columns)], t.features.loc[queries])


def test_cache_miss_is_error_and_loads_no_llm(caches):
    t = table(text=False)
    with pytest.raises(KeyError, match="st-demo-f0"):
        eb.predict_queries("causilo-case", t, episode(t, ["r0", "r1", "r2", "r3"], "r5"),
                           ["r0", "r1", "r2", "r3"], ["r5"], {})
    # `import tile` loads only its table of LLM names; no LLM code and no CASE package.
    assert "case" not in sys.modules
    assert not any(name.startswith(("transformers.models.llama", "transformers.models.gemma"))
                   for name in sys.modules)


def test_tile_mark_in_prediction(caches, monkeypatch):
    t = table()
    fill_tile(t, caches)

    class Stub:
        random_state = 0

        def fit(self, x, y):
            self.classes_ = np.array(sorted(set(y)))

        def predict(self, x):
            return np.zeros(len(x), int)

        def predict_proba(self, x):
            return np.tile([0.5, 0.5], (len(x), 1))

    monkeypatch.setattr(eb, "acquire_model", lambda name, episode, cache: Stub())
    support = [f"r{i}" for i in range(8)]
    rows = eb.predict_queries("causilo-tile", t, episode(t, support, "r9"), support, ["r9"], {})
    assert rows[0]["tile_target_encoding"] in ("default", "dropped")


@pytest.mark.parametrize("gbdt", ["xgb", "light", "cat"])
def test_tuned_gbdt_text_interface_names(gbdt):
    for kind in ("tile", "case"):
        name = f"{gbdt}-tuned-{kind}"
        assert eb.base_model_name(name) == gbdt and eb.text_interface_kind(name) == kind
        field, version = eb.EXECUTION_CONTRACTS[name]
        assert field.endswith(f"_tuned_{kind}_execution_version")
        assert version.startswith(eb.EXECUTION_CONTRACTS[f"{gbdt}-tuned"][1])
    assert "tile" in eb.required_packages(f"{gbdt}-tuned-tile")
    assert "sentence_transformers" in eb.required_packages(f"{gbdt}-tuned-case")
    assert "sentence_transformers" not in eb.required_packages(f"{gbdt}-tuned-tile")


@pytest.mark.parametrize("gbdt", ["xgb", "light", "cat"])
def test_tuned_gbdt_tile_frame(caches, gbdt):
    t = table()
    fill_tile(t, caches)
    support = [f"r{i}" for i in range(8)]
    s, q = eb.features_for(f"{gbdt}-tuned-tile", t.features, episode(t, [], "r0").feature_ids, support, ["r9"],
                           support_target=t.target.loc[support], table_id=t.table_id, task_type="classification")
    assert gbdt == "light" or any(c.startswith("review_txt_pca_") for c in s.columns)
    assert list(s.columns) == list(q.columns) and s.attrs["tile_target_encoding"] in ("default", "dropped")


@pytest.mark.parametrize("gbdt", ["xgb", "light", "cat"])
def test_tuned_gbdt_case_frame_appends(caches, gbdt):
    t = table(text=False)
    support, queries = [f"r{i}" for i in range(6)], ["r8"]
    CaseCache(caches / "case").write(t.table_id, support, support + queries,
                                     np.random.default_rng(1).standard_normal((7, 20)))
    ids = episode(t, support, "r8").feature_ids
    plain_s, _ = eb.features_for(gbdt, t.features, ids, support, queries)
    s, q = eb.features_for(f"{gbdt}-tuned-case", t.features, ids, support, queries,
                           support_target=t.target.loc[support], table_id=t.table_id, task_type="classification")
    if gbdt == "light":
        assert s.shape[1] == plain_s.shape[1] + 6
    else:
        assert list(s.columns) == list(plain_s.columns) + [f"lm_pca_{i}" for i in range(6)]
    assert list(q.index) == queries


def test_tuned_gbdt_case_predicts(caches):
    t = table(text=False)
    support = [f"r{i}" for i in range(10)]
    CaseCache(caches / "case").write(t.table_id, support, support + ["r11"],
                                     np.random.default_rng(2).standard_normal((11, 20)))
    rows = eb.predict_queries("cat-tuned-case", t, episode(t, support, "r11"), support, ["r11"], {})
    assert "error" not in rows[0] and set(rows[0]["probabilities"]) == {"no", "yes"}


def test_tabpfn_text_interface_names_and_frames(caches):
    for kind in ("tile", "case"):
        name = f"tabpfnv3p5-{kind}"
        assert eb.base_model_name(name) == "tabpfnv3p5" and eb.text_interface_kind(name) == kind
        assert eb.EXECUTION_CONTRACTS[name][1].startswith(eb.EXECUTION_CONTRACTS["tabpfnv3p5"][1])
    t = table()
    fill_tile(t, caches)
    support = [f"r{i}" for i in range(8)]
    s, _ = eb.features_for("tabpfnv3p5-tile", t.features, episode(t, [], "r0").feature_ids, support, ["r9"],
                           support_target=t.target.loc[support], table_id=t.table_id, task_type="classification")
    assert any(c.startswith("review_txt_pca_") for c in s.columns)
    t = table(text=False)
    support = [f"r{i}" for i in range(6)]
    CaseCache(caches / "case").write(t.table_id, support, support + ["r8"],
                                     np.random.default_rng(1).standard_normal((7, 20)))
    ids = episode(t, support, "r8").feature_ids
    plain, _ = eb.features_for("tabpfnv3p5", t.features, ids, support, ["r8"])
    s, _ = eb.features_for("tabpfnv3p5-case", t.features, ids, support, ["r8"], support_target=t.target.loc[support],
                           table_id=t.table_id, task_type="classification")
    assert list(s.columns) == list(plain.columns) + [f"lm_pca_{i}" for i in range(6)]


def test_tabicl_and_kumo_text_interface_names_and_frames(caches):
    for base in ("icl", "kumo"):
        for kind in ("tile", "case"):
            name = f"{base}-{kind}"
            assert eb.base_model_name(name) == base and eb.text_interface_kind(name) == kind
            assert eb.EXECUTION_CONTRACTS[name][1].startswith(eb.EXECUTION_CONTRACTS[base][1])
            assert eb.EXECUTION_CONTRACTS[name][0] != eb.EXECUTION_CONTRACTS[base][0]
        t = table()
        fill_tile(t, caches)
        support = [f"r{i}" for i in range(8)]
        s, _ = eb.features_for(f"{base}-tile", t.features, episode(t, [], "r0").feature_ids, support, ["r9"],
                               support_target=t.target.loc[support], table_id=t.table_id,
                               task_type="classification")
        assert any(c.startswith("review_txt_pca_") for c in s.columns)
        t = table(text=False)
        support = [f"r{i}" for i in range(6)]
        CaseCache(caches / "case").write(t.table_id, support, support + ["r8"],
                                         np.random.default_rng(1).standard_normal((7, 20)))
        ids = episode(t, support, "r8").feature_ids
        plain, _ = eb.features_for(base, t.features, ids, support, ["r8"])
        s, _ = eb.features_for(f"{base}-case", t.features, ids, support, ["r8"],
                               support_target=t.target.loc[support], table_id=t.table_id,
                               task_type="classification")
        assert list(s.columns) == list(plain.columns) + [f"lm_pca_{i}" for i in range(6)]


def test_limix2_names_contracts_and_frames(caches):
    assert eb.base_model_name("limix2-raw") == "limix2"
    versions = {name: eb.EXECUTION_CONTRACTS[name][1] for name in ("limix2", "limix2-raw", "limix2-tile", "limix2-case")}
    assert len(set(versions.values())) == 4 and len({eb.EXECUTION_CONTRACTS[n][0] for n in versions}) == 4
    assert "sentence_transformers" not in eb.required_packages("limix2-raw")
    t = table()
    support = [f"r{i}" for i in range(8)]
    ids = episode(t, [], "r0").feature_ids
    raw, _ = eb.features_for("limix2-raw", t.features, ids, support, ["r9"])
    assert list(raw.columns) == [f"f{i}" for i in range(len(ids))] or "review" in "".join(map(str, raw.columns))
    assert any(pd.api.types.is_object_dtype(raw[c].dtype) and raw[c].astype(str).str.len().max() > 3 for c in raw.columns)
    fill_tile(t, caches)
    s, _ = eb.features_for("limix2-tile", t.features, ids, support, ["r9"],
                           support_target=t.target.loc[support], table_id=t.table_id, task_type="classification")
    assert any(c.startswith("review_txt_pca_") for c in s.columns)


def test_lightgbm_text_interface_names_are_plain(caches):
    t = table()
    t.features = t.features.rename(columns={"review": 'the "review" {x}'})
    fill_tile(t, caches)
    support = [f"r{i}" for i in range(8)]
    s, q = eb.features_for("light-tuned-tile", t.features, episode(t, [], "r0").feature_ids, support, ["r9"],
                           support_target=t.target.loc[support], table_id=t.table_id, task_type="classification")
    assert list(s.columns) == [f"f{i}" for i in range(s.shape[1])] == list(q.columns)
