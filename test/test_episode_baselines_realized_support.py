"""Baselines fitted on the support rows the rendered prompt kept.

The renderer drops trailing demonstrations to fit the token budget, so on a wide
table the language model sees fewer rows than the source episode lists. A
realized-support baseline fits on the same prefix. Its artifact is the reported
baseline for its cell, and the cell's full-support rows move to their own label
so the two never meet in one fit.
"""

import json

import pytest

from tabgym.benchmark.episode_baselines import (
    EXECUTION_CONTRACTS,
    NO_REALIZED_SUPPORT_MESSAGE,
    PREPROCESSING_VERSION,
    REALIZED_SUPPORT_PREPROCESSING_VERSION,
    load_realized_support,
    preprocessing_version,
    reusable_full_support_rows,
)


class _Episode:
    def __init__(self, episode_id, support):
        self.episode_id = episode_id
        self.support_row_ids = tuple(f"r{i}" for i in range(support))


def _rendered(tmp_path, counts, manifest_id="rendered-corpus-x"):
    rendered = tmp_path / "rendered"
    rendered.mkdir()
    (rendered / "rendered-00000.jsonl").write_text("".join(
        json.dumps({"source_episode": {"episode_id": e}, "realized_support_count": c}) + "\n"
        for e, c in counts.items()
    ))
    (rendered / "manifest.json").write_text(json.dumps({"manifest_id": manifest_id}))
    return rendered


def test_the_realized_run_declares_its_own_contract():
    assert preprocessing_version(False, realized_support=True) == REALIZED_SUPPORT_PREPROCESSING_VERSION
    assert REALIZED_SUPPORT_PREPROCESSING_VERSION != PREPROCESSING_VERSION
    with pytest.raises(ValueError):
        preprocessing_version(True, realized_support=True)


def test_realized_counts_are_read_from_the_rendered_corpus(tmp_path):
    counts, manifest_id = load_realized_support(_rendered(tmp_path, {"e0": 4, "e1": 2}))
    assert counts == {"e0": 4, "e1": 2}
    assert manifest_id == "rendered-corpus-x"


def _full_artifact(tmp_path, rows, **overrides):
    payload = {
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1], "split_manifest_id": "s",
        "preprocessing_version": PREPROCESSING_VERSION, "predictions": rows, **overrides,
    }
    path = tmp_path / "full.json"
    path.write_text(json.dumps(payload))
    return path


def test_only_untruncated_error_free_episodes_are_reused(tmp_path):
    episodes = [_Episode("e0", 4), _Episode("e1", 4), _Episode("e2", 4)]
    rows = [
        {"episode_id": "e0", "support_size": 4, "prediction": "a"},
        {"episode_id": "e1", "support_size": 4, "prediction": "b"},
        {"episode_id": "e2", "support_size": 4, "error": "boom"},
    ]
    reusable = reusable_full_support_rows(
        _full_artifact(tmp_path, rows, **dict([EXECUTION_CONTRACTS["xgb"]])),
        model="xgb", episodes=episodes,
        realized={"e0": 4, "e1": 3, "e2": 4}, split_manifest_id="s",
    )
    # e1 was truncated, so its fit input differs; e2 has nothing to reuse.
    assert set(reusable) == {"e0"}


@pytest.mark.parametrize("override", [
    {"model": "cat"}, {"split_manifest_id": "other"},
    {"preprocessing_version": REALIZED_SUPPORT_PREPROCESSING_VERSION},
])
def test_an_artifact_from_another_run_is_refused(tmp_path, override):
    with pytest.raises(ValueError):
        reusable_full_support_rows(
            _full_artifact(tmp_path, [], **override), model="xgb", episodes=[],
            realized={}, split_manifest_id="s",
        )


def _payload(preprocessing, predictions, episode_dir="/x/beyondarena-core/k32/source"):
    return {
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "preprocessing_version": preprocessing, "episode_dir": episode_dir,
        "episode_count": len(predictions),
        "succeeded": sum(1 for row in predictions if "error" not in row),
        "degenerate_tables": [], "predictions": predictions,
    }


def _prediction(episode_id, table_id, error=None):
    row = {"episode_id": episode_id, "table_id": table_id, "task_type": "classification"}
    if error:
        return {**row, "error": error}
    return {**row, "prediction": "a", "gold": "a", "correct": True,
            "probabilities": {"a": 0.9, "b": 0.1}}


def test_a_realized_artifact_takes_the_suite_label_and_drops_tables_it_could_not_fit(tmp_path, monkeypatch):
    from tabgym.leaderboard import explorer_data
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    monkeypatch.setattr(explorer_data, "REPORTED_BASELINE_SUPPORT", "realized")

    # Real BeyondArena task ids, so the suite-membership map knows them.
    predictions = [
        _prediction("e0", "ba-churn-s0"), _prediction("e1", "ba-churn-s0"),
        _prediction("e2", "ba-clock_protein_toxicity-s0",
                    error=f"ValueError: {NO_REALIZED_SUPPORT_MESSAGE}"),
        _prediction("e3", "ba-clock_protein_toxicity-s0"),
    ]
    path = tmp_path / "beyondarena-k32-xgb-realized.json"
    path.write_text(json.dumps(_payload(REALIZED_SUPPORT_PREPROCESSING_VERSION, predictions)))
    frame = load_episode_baselines([path])
    assert set(frame["benchmark"]) == {"beyondarena"}
    # Half a table is a metric over the episodes the model could fit, not the
    # task the other players were rated on.
    assert set(frame["dataset"]) == {"ba-churn-s0"}


def test_a_realized_artifact_moves_its_cells_full_support_rows_to_their_own_label(tmp_path, monkeypatch):
    from tabgym.leaderboard import explorer_data
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    monkeypatch.setattr(explorer_data, "REPORTED_BASELINE_SUPPORT", "realized")

    predictions = [_prediction("e0", "ba-churn-s0"), _prediction("e1", "ba-churn-s0")]
    realized = tmp_path / "beyondarena-k32-xgb-realized.json"
    realized.write_text(json.dumps(_payload(REALIZED_SUPPORT_PREPROCESSING_VERSION, predictions)))
    full = tmp_path / "beyondarena-k32-xgb.json"
    full.write_text(json.dumps(_payload(PREPROCESSING_VERSION, predictions)))
    other = tmp_path / "beyondarena-k16-xgb.json"
    other.write_text(json.dumps(_payload(
        PREPROCESSING_VERSION, predictions, episode_dir="/x/beyondarena-core/k16/source",
    )))
    frame = load_episode_baselines([full, realized, other])
    labels = frame.groupby("shot")["benchmark"].unique().map(set).to_dict()
    # The k=32 cell reports the realized fit; k=16 has no realized artifact
    # and keeps its full-support rows under the suite label.
    assert labels == {32: {"beyondarena", "beyondarena-full-support"}, 16: {"beyondarena"}}
    realized_rows = load_episode_baselines([realized])
    assert len(frame[(frame["shot"] == 32) & (frame["benchmark"] == "beyondarena")]) == len(realized_rows)


def test_a_realized_artifact_with_any_other_error_is_rejected(tmp_path):
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    predictions = [_prediction("e0", "ba-ok-s0"), _prediction("e1", "ba-ok-s0", error="boom")]
    path = tmp_path / "beyondarena-k32-xgb-realized.json"
    path.write_text(json.dumps(_payload(REALIZED_SUPPORT_PREPROCESSING_VERSION, predictions)))
    assert len(load_episode_baselines([path])) == 0


def test_a_truncated_episodes_failure_drops_only_its_table(tmp_path):
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    # A support set cut from 4 rows to 2 can leave every feature constant,
    # which TabPFN v3 refuses; an untruncated failure still condemns the run.
    failed = {**_prediction("e1", "ba-wide-s0", error="TabPFNValidationError: All features are constant"),
              "support_size": 4, "realized_support_size": 2}
    predictions = [_prediction("e0", "ba-ok-s0"), failed, _prediction("e2", "ba-wide-s0")]
    path = tmp_path / "beyondarena-k4-xgb-realized.json"
    path.write_text(json.dumps(_payload(REALIZED_SUPPORT_PREPROCESSING_VERSION, predictions)))
    assert set(load_episode_baselines([path])["dataset"]) == {"ba-ok-s0"}
    untruncated = {**failed, "realized_support_size": 4}
    path.write_text(json.dumps(_payload(
        REALIZED_SUPPORT_PREPROCESSING_VERSION, [predictions[0], untruncated, predictions[2]],
    )))
    assert len(load_episode_baselines([path])) == 0


def test_by_default_full_support_is_reported_and_realized_is_its_own_label(tmp_path):
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    predictions = [_prediction("e0", "ba-churn-s0"), _prediction("e1", "ba-churn-s0")]
    realized = tmp_path / "beyondarena-k32-xgb-realized.json"
    realized.write_text(json.dumps(_payload(REALIZED_SUPPORT_PREPROCESSING_VERSION, predictions)))
    full = tmp_path / "beyondarena-k32-xgb.json"
    full.write_text(json.dumps(_payload(PREPROCESSING_VERSION, predictions)))
    frame = load_episode_baselines([full, realized])
    assert set(frame["benchmark"]) == {"beyondarena", "beyondarena-realized-support"}
    assert len(frame[frame["benchmark"] == "beyondarena"]) == len(load_episode_baselines([full]))


def test_realized_support_maps_label_corrected_episode_ids(tmp_path):
    from tabgym.benchmark.episode_baselines import load_realized_support

    rendered = tmp_path / "k4" / "rendered"
    rendered.mkdir(parents=True)
    (rendered / "rendered-00000.jsonl").write_text(
        json.dumps({"source_episode": {"episode_id": "episode-new"}, "realized_support_count": 3}) + "\n"
        + json.dumps({"source_episode": "episode-plain", "realized_support_count": 4}) + "\n"
    )
    (rendered / "manifest.json").write_text(json.dumps({"manifest_id": "rendered-corpus-x"}))
    corrected = tmp_path / "k4-ps-names-v1" / "rendered"
    corrected.mkdir(parents=True)
    (corrected / "label-correction.json").write_text(json.dumps({"episode_id_map": {"episode-old": "episode-new"}}))

    counts, manifest_id = load_realized_support(rendered)

    assert counts == {"episode-new": 3, "episode-plain": 4, "episode-old": 3}
    assert manifest_id == "rendered-corpus-x"
