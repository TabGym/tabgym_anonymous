"""The completion must be the answer alone, and match what evaluation scores.

Previously the prompt ended with a formatting instruction and the completion was
"Answer: X". Completion-only loss therefore covered the fixed "Answer:" prefix,
which the model learns within a few steps and which then dominates the signal:
train and eval loss both plateaued by roughly step 10 and eval_loss stopped
discriminating between checkpoints.

Worse, the two paths disagreed. Evaluation scored `prompt + "\\nAnswer:"` while
training never showed the model that suffix, so the tokens trained on were not
the tokens scored.
"""

import pandas as pd

from tabgym.prompting.render import (
    ANSWER_MARKER,
    RenderingConfig,
    render_training_example,
)
from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.core.targets import TaskType


def _episode(task=TaskType.CLASSIFICATION):
    row_ids = tuple(f"r{i}" for i in range(6))
    features = pd.DataFrame({"f": [f"v{i}" for i in range(6)]}, index=list(row_ids))
    if task == TaskType.CLASSIFICATION:
        target = pd.Series([("yes", "no")[i % 2] for i in range(6)], index=list(row_ids))
        extra = dict(class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
                     support_targets=tuple(("yes", "no")[i % 2] for i in range(5)))
        gold = "yes"
    else:
        target = pd.Series([float(i) + 0.5 for i in range(6)], index=list(row_ids))
        extra = dict(regression_scale=1.0, regression_fallback=0.0)
        gold = "12.5"
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=task, features=features,
        target=target, row_ids=row_ids, target_name="y",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f", task_type=task,
        support_row_ids=row_ids[:5], query_row_id=row_ids[5], feature_ids=("f",),
        episode_seed=1, query_target=gold, target_protocol_id="p", **extra,
    )
    return table, episode


def test_prompt_ends_at_the_answer_marker():
    table, episode = _episode()
    example = render_training_example(table, episode, RenderingConfig())
    assert example.prompt.endswith(ANSWER_MARKER)
    # Exactly one marker at the end: evaluation must not append a second.
    assert example.prompt.count("\nAnswer:") == example.prompt.count(ANSWER_MARKER)


def test_completion_is_the_answer_alone():
    table, episode = _episode()
    example = render_training_example(table, episode, RenderingConfig())
    # No "Answer:" prefix inside the supervised completion.
    assert "Answer" not in example.direct_completion
    assert example.direct_completion == f" {example.gold_answer}"
    assert example.direct_completion.strip() == example.gold_answer


def test_completion_matches_the_continuation_evaluation_scores():
    # tabgym.core.inference scores `" " + value` for each candidate symbol, so the
    # trained completion must be byte-identical to that continuation.
    table, episode = _episode()
    example = render_training_example(table, episode, RenderingConfig())
    mapping = dict(episode.label_to_symbol)
    scored_continuation = " " + mapping[episode.query_target]
    assert example.direct_completion == scored_continuation


def test_regression_completion_is_parseable_after_the_marker():
    from tabgym.benchmark.task_metrics import parse_number

    table, episode = _episode(TaskType.REGRESSION)
    example = render_training_example(table, episode, RenderingConfig())
    assert example.prompt.endswith(ANSWER_MARKER)
    # The parser splits on the final "Answer:" and tolerates a leading space.
    full = example.prompt + example.direct_completion
    assert parse_number(full) == 12.5


def test_demonstrations_keep_their_inline_answers():
    # Only the query's answer moves out of the prompt; labelled demonstrations
    # must still show their answers or there is nothing to learn from.
    table, episode = _episode()
    example = render_training_example(table, episode, RenderingConfig())
    assert example.prompt.count("Answer:") >= 5


def test_regression_r2_is_averaged_per_table_not_pooled():
    """Pooling rows across tables of different scales inflates R-squared.

    A large-scale table dominates the variance denominator, so the score
    approaches 1 even when predictions are poor. An untrained checkpoint scored
    0.991 that way while its normalized MAE was 0.638.
    """


    from tabgym.benchmark.task_metrics import aggregate_prediction_rows

    rows = []
    # Table A: small targets, predictions are useless (R2 well below zero).
    for i in range(10):
        rows.append({
            "task_type": "regression", "table_id": "A",
            "gold": float(i), "effective_prediction": float(10 - i),
            "regression_scale": 1.0, "parsed": True,
        })
    # Table B: huge targets, predictions equally useless in relative terms.
    for i in range(10):
        rows.append({
            "task_type": "regression", "table_id": "B",
            "gold": float(i) * 10000.0, "effective_prediction": float(10 - i) * 10000.0,
            "regression_scale": 10000.0, "parsed": True,
        })
    metrics = aggregate_prediction_rows(rows, metric_prefix="test")
    r2 = metrics["test/regression_r2"]
    assert metrics["test/regression_r2_tables"] == 2
    # Both tables predict badly, so the averaged R2 must be clearly negative.
    # The pooled computation would have been dragged toward 1 by table B.
    assert r2 < 0, f"expected a poor averaged R2, got {r2}"
