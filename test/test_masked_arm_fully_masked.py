"""Tables a masked arm leaves featureless are dropped from the arm's fit."""

import json

import pandas as pd

from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS
from tabgym.leaderboard.masked_arm import (
    ARM_MASK_TOKENS,
    drop_fully_masked,
    fully_masked_datasets,
    masked_column_share,
)


def _render(prompt: str, table_id: str) -> str:
    return json.dumps({"prompt": prompt, "source_episode": {"table_id": table_id}})


ALL_TEXT = '[Row]\n- "title": <TEXT>\n- "body": <TEXT>\nAnswer: A\n'
MIXED = '[Row]\n- "title": <TEXT>\n- "age": 31\nAnswer: A\n'


def _corpus(tmp_path):
    rendered = tmp_path / "k32" / "rendered"
    rendered.mkdir(parents=True)
    (rendered / "rendered-00000.jsonl").write_text(
        _render(ALL_TEXT, "mt-all-text-f0") + "\n" + _render(MIXED, "mt-mixed-f1") + "\n"
    )
    return tmp_path


def test_share_counts_the_columns_the_arm_masks(tmp_path):
    share = masked_column_share(_corpus(tmp_path) / "k32" / "rendered", ARM_MASK_TOKENS["no-text"])
    assert share == {"mt-all-text": 1.0, "mt-mixed": 0.5}


def test_only_a_wholly_masked_dataset_is_listed_and_the_answer_is_cached(tmp_path):
    root = _corpus(tmp_path)
    assert fully_masked_datasets(root, "no-text") == {"mt-all-text"}
    cache = root / "fully-masked-datasets.json"
    assert json.loads(cache.read_text())["datasets"] == ["mt-all-text"]
    # The cache is the answer from then on, so a corpus is scanned once.
    cache.write_text(json.dumps({"arm": "no-text", "shot": 32, "datasets": ["mt-mixed"]}))
    assert fully_masked_datasets(root, "no-text") == {"mt-mixed"}


def test_the_drop_touches_the_arm_alone(tmp_path):
    root = _corpus(tmp_path)
    (tmp_path / "multabench-core-no-text").symlink_to(root)
    frame = pd.DataFrame({
        "benchmark": ["multabench-no-text", "multabench-no-text", "multabench"],
        "dataset_group": ["mt-all-text", "mt-mixed", "mt-all-text"],
        "model": ["xgb", "xgb", "xgb"],
    })
    kept, dropped = drop_fully_masked(frame, "multabench-no-text", artifact_root=tmp_path)
    assert dropped == ("mt-all-text",)
    # The plain suite keeps its row: there the table has its features.
    assert list(zip(kept["benchmark"], kept["dataset_group"])) == [
        ("multabench-no-text", "mt-mixed"), ("multabench", "mt-all-text"),
    ]


def test_a_plain_suite_is_untouched(tmp_path):
    frame = pd.DataFrame({"benchmark": ["multabench"], "dataset_group": ["mt-x"], "model": ["xgb"]})
    kept, dropped = drop_fully_masked(frame, "multabench", artifact_root=tmp_path)
    assert dropped == () and len(kept) == 1


def _payload(preprocessing, predictions, episode_dir="/x/multabench-core-no-text/k32/source"):
    return {
        "format_version": "episode-baselines-v1", "model": "xgb", "xgb_execution_version": EXECUTION_CONTRACTS["xgb"][1],
        "preprocessing_version": preprocessing, "episode_dir": episode_dir,
        "episode_count": len(predictions),
        "succeeded": sum(1 for row in predictions if "error" not in row),
        "degenerate_tables": [], "predictions": predictions,
    }


def _prediction(episode_id, table_id, error=None):
    row = {"episode_id": episode_id, "table_id": table_id, "source_family_id": table_id[:-3],
           "task_type": "classification"}
    if error:
        return {**row, "error": error}
    return {**row, "predicted": "a", "gold": "a", "probabilities": {"a": 0.9, "b": 0.1}}


def test_a_masked_artifact_is_read_despite_the_failures_the_mask_causes(tmp_path):
    """Masking can leave a baseline an all-missing frame it refuses. That is the
    arm's finding, not a truncated run, so the artifact is read and only the
    tables the model could not answer are left out."""

    import json
    from tabgym.benchmark.episode_baselines import TEXT_MASKED_PREPROCESSING_VERSION
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    predictions = [
        _prediction("e0", "mt-ok-f0"), _prediction("e1", "mt-ok-f0"),
        _prediction("e2", "mt-bad-f0", error="TabPFNValidationError: All features are ..."),
        _prediction("e3", "mt-bad-f0"),
    ]
    path = tmp_path / "multabench-no-text-k32-xgb.json"
    path.write_text(json.dumps(_payload(TEXT_MASKED_PREPROCESSING_VERSION, predictions)))
    frame = load_episode_baselines([path])
    assert set(frame["benchmark"]) == {"multabench-no-text"}
    # mt-bad is dropped whole: half a table is a metric over the episodes the
    # model survived, not the task the other players were rated on.
    assert set(frame["dataset"]) == {"mt-ok-f0"}


def test_an_unmasked_artifact_with_errors_is_still_rejected(tmp_path):
    import json
    from tabgym.benchmark.episode_baselines import PREPROCESSING_VERSION
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    predictions = [_prediction("e0", "mt-ok-f0"), _prediction("e1", "mt-ok-f0", error="boom")]
    path = tmp_path / "multabench-k32-xgb.json"
    path.write_text(json.dumps(_payload(PREPROCESSING_VERSION, predictions,
                                        episode_dir="/x/multabench-core/k32/source")))
    assert len(load_episode_baselines([path])) == 0


def test_a_removed_baseline_gives_no_rows(tmp_path):
    """TabFM is not reported: a complete cell of the current contract gives no rows."""

    import json
    from tabgym.benchmark.episode_baselines import PREPROCESSING_VERSION, TABFM_EXECUTION_VERSION
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    predictions = [_prediction("e0", "mt-ok-f0"), _prediction("e1", "mt-ok-f0")]
    path = tmp_path / "multabench-k32-tabfm.json"
    payload = {**_payload(PREPROCESSING_VERSION, predictions, episode_dir="/x/multabench-core/k32/source"),
               "model": "tabfm", "tabfm_execution_version": TABFM_EXECUTION_VERSION}
    path.write_text(json.dumps(payload))
    assert len(load_episode_baselines([path])) == 0
