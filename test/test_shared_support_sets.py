"""Shared support sets: every query row meets each of N support draws of its table."""

from dataclasses import asdict

import pandas as pd
import pytest

from tabgym.data.sampling import EvaluationSamplingConfig, sample_evaluation_corpus
from tabgym.data.tables import NormalizedTable
from tabgym.core.ids import stable_id
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType

TRAIN = [f"r{i}" for i in range(60)]
TEST = [f"r{i}" for i in range(60, 120)]


def _table():
    row_ids = tuple(f"r{i}" for i in range(120))
    labels = ["a" if i % 2 else "b" for i in range(120)]
    return NormalizedTable(
        table_id="ba-x-s0", source_family_id="ba-x", task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"f": range(120), "g": range(120)}, index=list(row_ids)),
        target=pd.Series(labels, index=list(row_ids)), row_ids=row_ids, target_name="y",
    )


def _manifest(table):
    return TableSplitManifest.build([TableRecord(
        table_id=table.table_id, source_family_id=table.source_family_id,
        task_type=TaskType.CLASSIFICATION, split="evaluation",
        row_count=120, feature_count=2, class_count=2,
    )], seed=0, generation_version="test-v1")


def _config(**kw):
    return EvaluationSamplingConfig(queries_per_class=8, support_size=8, min_class_rows=4, **kw)


def test_each_query_meets_each_set_and_a_set_is_one_prefix():
    table = _table()
    partitions = {table.table_id: (TRAIN, TEST)}
    single = sample_evaluation_corpus([table], _manifest(table), _config(), row_partitions=partitions)
    shared = sample_evaluation_corpus([table], _manifest(table), _config(shared_support_sets=3),
                                      row_partitions=partitions)
    queries = [e.query_row_id for e in single]
    assert len(shared) == 3 * len(single)
    assert len({e.episode_id for e in shared}) == len(shared)
    for set_index in range(3):
        block = shared[set_index * len(queries):(set_index + 1) * len(queries)]
        assert [e.query_row_id for e in block] == queries
        assert len({(e.support_row_ids, e.feature_ids, tuple(e.label_to_symbol)) for e in block}) == 1
        assert set(block[0].support_row_ids) <= set(TRAIN)
    assert len({shared[i * len(queries)].support_row_ids for i in range(3)}) == 3


def test_shared_sets_need_a_partition():
    table = _table()
    with pytest.raises(ValueError, match="partition"):
        sample_evaluation_corpus([table], _manifest(table), _config(shared_support_sets=2))


def test_default_keeps_the_config_id():
    config = _config()
    payload = asdict(config)
    payload.pop("shared_support_sets")
    assert config.config_id == stable_id("evaluation-episode-config", payload)
    assert _config(shared_support_sets=8).config_id != config.config_id


def _rows(seeds):
    """Two support sets that each rank perfectly, at two score levels."""

    scores = [("p", 0.7), ("n", 0.6), ("p", 0.5), ("n", 0.4)]
    rows = []
    for (gold, score), seed in zip(scores, seeds):
        row = {"gold_label": gold, "gold": gold, "predicted_label": "p",
               "class_choices": ["n", "p"], "probabilities_by_label": {"n": 1 - score, "p": score},
               "probabilities": {"n": 1 - score, "p": score}}
        if seed is not None:
            row["support_set_seed"] = seed
        rows.append(row)
    return rows


@pytest.mark.parametrize("seeds, reported, per_set", [
    ((1, 1, 2, 2), 0.5, 1.0),    # shared sets: only the cross-set pairs; the mean inside each set
    ((1, 2, 3, 4), 0.75, 0.75),  # one draw per episode: every pair
    ((None, None, None, None), 0.75, 0.75),  # rows scored before the field existed
    ((1, 1, 1, 1), None, 0.75),  # one shared set: no cross-set pair, no comparable AUC
])
def test_shared_cells_report_the_cross_set_auc(seeds, reported, per_set):
    from tabgym.benchmark.aggregate import _classification_metrics
    from tabgym.benchmark.task_metrics import table_metric, table_roc_auc, table_roc_auc_per_set
    from tabgym.leaderboard.explorer_data import _table_roc_auc

    rows = _rows(seeds)
    # Set 1 holds (p 0.7, n 0.6) and set 2 (p 0.5, n 0.4). Of the two cross
    # pairs, p 0.7 beats n 0.4 and p 0.5 loses to n 0.6: 0.5.
    for value in (table_roc_auc(rows), table_metric(rows, "roc_auc"), _table_roc_auc(rows),
                  _classification_metrics(rows)["roc_auc"]):
        assert value == pytest.approx(reported) if reported is not None else value is None
    assert table_roc_auc_per_set(rows) == pytest.approx(per_set)
    assert table_metric(rows, "roc_auc_per_set") == pytest.approx(per_set)


def test_cross_set_auc_is_the_pooled_count_minus_the_within_set_count():
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from tabgym.benchmark.task_metrics import cross_set_auc

    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 200)
    sets = rng.integers(0, 4, 200)
    scores = truth * 0.3 + sets * 0.2 + rng.normal(0, 0.3, 200)
    wins = pairs = 0.0
    for i in np.flatnonzero(truth == 1):
        for j in np.flatnonzero(truth == 0):
            if sets[i] != sets[j]:
                pairs += 1
                wins += 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
    assert cross_set_auc(truth, scores, sets) == pytest.approx(wins / pairs)
    assert cross_set_auc(truth, scores, sets) < roc_auc_score(truth, scores)


def test_log_loss_ignores_the_support_sets():
    from tabgym.benchmark.task_metrics import table_log_loss

    assert table_log_loss(_rows((1, 1, 2, 2))) == pytest.approx(table_log_loss(_rows((1, 2, 3, 4))))


def test_baselines_fit_a_shared_set_once(monkeypatch):
    """One fit predicts every query row of a set, with the per-episode predictions."""

    import tabgym.benchmark.episode_baselines as eb

    table = _table()
    episodes = sample_evaluation_corpus([table], _manifest(table), _config(shared_support_sets=2),
                                        row_partitions={table.table_id: (TRAIN, TEST)})
    first = episodes[0]
    group = [e for e in episodes if e.episode_seed == first.episode_seed]
    fits = []
    original = eb.fit_and_pin_weights
    monkeypatch.setattr(eb, "fit_and_pin_weights", lambda *a, **k: (fits.append(1), original(*a, **k))[1])
    batch = eb.predict_queries("logreg", table, first, first.support_row_ids,
                               [e.query_row_id for e in group], {})
    assert len(fits) == 1
    for episode, row in zip(group, batch):
        assert eb.support_set_key(episode, episode.support_row_ids) == eb.support_set_key(first, first.support_row_ids)
        alone = eb.predict_queries("logreg", table, episode, episode.support_row_ids, [episode.query_row_id], {})[0]
        assert row["prediction"] == alone["prediction"]
        assert row["probabilities"] == pytest.approx(alone["probabilities"])


def test_shared_prefix_ids_equal_whole_tokenization():
    from transformers import AutoTokenizer

    from tabgym.benchmark.vllm_scoring import QUERY_MARKER, shared_prefix_ids

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    support = "Labeled examples:\n\n[Labeled example 1]\n- \"age\": 41\nAnswer: B"
    texts = [support + QUERY_MARKER + f"\n- \"age\": {age}\nAnswer:" for age in (3, 57, 1999)]
    texts += ["no marker here", "other support" + QUERY_MARKER + "\n- \"age\": 2\nAnswer:"]
    for batch in (texts, texts[:3]):  # the second batch has only prompts of one shared set
        for special in (False, True):
            whole = tokenizer(batch, add_special_tokens=special).input_ids
            assert shared_prefix_ids(tokenizer, batch, special) == [list(x) for x in whole]


def _job(**kw):
    from tabgym.benchmark.job import EvaluationJobConfig

    base = dict(training_config_path="t.json", training_job_id="job", eval_artifact_dir="r",
                eval_manifest_id="m", output_dir="o", task_types=("classification",))
    return EvaluationJobConfig(**{**base, **kw})


def test_fork_engine_identity_and_readouts():
    fork = _job(engine="fork")
    assert fork.evaluation_id != _job(engine="vllm").evaluation_id
    assert fork.evaluation_id == _job(engine="fork", inference_batch_size=8).evaluation_id
    _job(engine="fork", task_types=("regression",), regression_decoding="expected_bin").validate()
    with pytest.raises(ValueError, match="expected_bin"):
        _job(engine="fork", task_types=("regression",)).validate()
    with pytest.raises(ValueError, match="vllm engine"):
        _job(engine="fork", task_types=("regression",), regression_decoding="sample_median").validate()
