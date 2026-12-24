"""Post-cutoff results must stay separable from the main suite.

LLMTabBench ships two suites answering different questions. The post-cutoff
eight were published after October 2024, so a model trained before then cannot
have memorized them: a result that holds only on the main suite is consistent
with memorization, one that holds post-cutoff is not. Pooling them destroys
precisely the comparison that makes the second suite worth having.

Both are materialized from one corpus and each table is evaluated once, so the
separation has to come from membership recorded in the corpus manifest rather
than from separate runs.
"""

import json

import pytest

from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS
from tabgym.leaderboard.explorer_data import (
    SUITE_LABELS,
    load_episode_baselines,
    suite_membership,
)


@pytest.fixture
def corpus(tmp_path):
    """A corpus manifest with one table from each suite."""

    root = tmp_path / "llmtabbench-corpus"
    (root / "k32" / "source").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({
        "format_version": "llmtabbench-corpus-v1",
        "tables": [
            {"table_id": "ltb-credit", "suite": "llmtabbench_main"},
            {"table_id": "ltb-stars", "suite": "llmtabbench_post_cutoff"},
        ],
    }))
    return root


def test_membership_is_read_from_the_manifest_beside_the_episodes(corpus):
    membership = suite_membership(str(corpus / "k32" / "source"))
    assert membership == {
        "ltb-credit": "llmtabbench_main",
        "ltb-stars": "llmtabbench_post_cutoff",
    }


def test_membership_is_empty_when_no_manifest_exists(tmp_path):
    assert suite_membership(str(tmp_path / "nowhere")) == {}


def test_both_suites_have_explorer_labels():
    assert SUITE_LABELS["llmtabbench_post_cutoff"] == "llmtabbench-post-cutoff"
    assert SUITE_LABELS["llmtabbench_main"] == "llmtabbench-main"


def _result(path, table_ids):
    path.write_text(json.dumps({
        "format_version": "episode-baselines-v1",
        "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "episode_dir": str(path.parent / "k32" / "source"),
        "episode_count": len(table_ids) * 2,
        "succeeded": len(table_ids) * 2,
        "predictions": [
            {"episode_id": f"e{i}{j}", "table_id": t, "task_type": "classification",
             "prediction": label, "gold": gold, "correct": label == gold,
             "probabilities": {"a": 0.7, "b": 0.3}}
            for i, t in enumerate(table_ids)
            for j, (label, gold) in enumerate((("a", "a"), ("b", "a")))
        ],
    }))
    return path


def test_each_table_is_reported_under_its_own_suite_and_legacy_umbrella(corpus, tmp_path):
    path = _result(corpus / "res.json", ["ltb-credit", "ltb-stars"])
    frame = load_episode_baselines([path])
    by_dataset = frame.groupby("dataset")["benchmark"].apply(set).to_dict()
    assert by_dataset["ltb-credit"] == {
        "llmtabbench-main", "llmtabbench-legacy-episodes",
    }
    assert by_dataset["ltb-stars"] == {
        "llmtabbench-post-cutoff", "llmtabbench-legacy-episodes",
    }


def test_selecting_one_suite_never_double_counts_a_table(corpus, tmp_path):
    path = _result(corpus / "res.json", ["ltb-credit", "ltb-stars"])
    frame = load_episode_baselines([path])
    for label in (
        "llmtabbench-main", "llmtabbench-post-cutoff",
        "llmtabbench-legacy-episodes",
    ):
        scoped = frame[(frame.benchmark == label) & (frame.metric == "accuracy")]
        assert len(scoped) == scoped["dataset"].nunique()


def test_the_post_cutoff_view_excludes_main_suite_tables(corpus, tmp_path):
    path = _result(corpus / "res.json", ["ltb-credit", "ltb-stars"])
    frame = load_episode_baselines([path])
    post = frame[frame.benchmark == "llmtabbench-post-cutoff"]
    assert set(post["dataset"]) == {"ltb-stars"}
