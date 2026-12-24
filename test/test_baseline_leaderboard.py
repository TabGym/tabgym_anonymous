import pandas as pd

from tools.audit_final_matrix import SHOTS
from tabgym.leaderboard.explorer_data import TIDY_COLUMNS
import figures.plot_baseline_leaderboard as plot_baseline_leaderboard
from figures.plot_baseline_leaderboard import (
    MODELS,
    Panel,
    complete_cell_summary,
    classification_markdown,
    classification_result_table,
    display_name,
    minmax_cell_summary,
    models_for,
    panels_for,
)


def test_classification_controls_include_majority_vote():
    assert MODELS[0] == "majority"
    assert "tabpfnv3" in MODELS
    assert "tabpfnv3p5" in MODELS
    assert "tabfm" in MODELS
    assert display_name("tabpfnv3") == "TabPFN v3"
    assert display_name("tabpfnv3p5") == "TabPFN v3.5"
    assert display_name("tabfm") == "TabFM v1.0.1"


def test_secondary_plot_panels_are_independent_opt_ins():
    default = panels_for(include_regression=False, include_llmtabbench=False)
    assert [(panel.benchmark, panel.task_type) for panel in default] == [
        ("beyondarena", "classification"),
        ("beyondarena", "classification"),
    ]
    regression = panels_for(include_regression=True, include_llmtabbench=False)
    assert regression[-1].task_type == "regression"
    llmtabbench = panels_for(include_regression=False, include_llmtabbench=True)
    assert llmtabbench[-1].benchmark == "llmtabbench"
    assert len(panels_for(include_regression=True, include_llmtabbench=True)) == 4


def test_materialized_selected_scale_models_are_added_in_size_order(monkeypatch):
    monkeypatch.setattr(plot_baseline_leaderboard, "HIDE_SELECTED_CHECKPOINTS", False)
    frame = pd.DataFrame({
        "model": [
            "t4-sft-32000-kmix-abc12345",
            "legacy-screen-model",
            "t4-sft-2000-kmix-def67890",
            "qwen35-9b-direct-sft-8000-kmix-primary123",
            "qwen35-9b-classification-only-crashed-step2000-4000-kmix-ab97233a",
            "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef",
        ],
    })

    assert models_for(frame)[-4:] == (
        "qwen35-9b-classification-only-crashed-step2000-4000-kmix-ab97233a",
        "qwen35-9b-direct-sft-8000-kmix-primary123",
        "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef",
        "t4-sft-32000-kmix-abc12345",
    )
    assert "t4-sft-2000-kmix-def67890" not in models_for(frame)
    assert display_name("qwen35-9b-direct-sft-8000-kmix-primary123") == (
        "Qwen 3.5 9B Direct-SFT (8k, query-only loss)"
    )
    assert display_name(
        "qwen35-9b-classification-only-crashed-step2000-4000-kmix-ab97233a"
    ) == "Qwen 3.5 9B classification-only Direct-SFT (4k, query-only loss)"
    assert display_name(
        "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef"
    ) == "Qwen 3.5 9B classification-only Direct-SFT (16k, query-only loss)"


def _row(model, dataset, value, *, shot=4):
    return {
        "benchmark": "beyondarena",
        "task_type": "regression",
        "class_kind": "regression",
        "metric": "normalized_rmse",
        "model": model,
        "dataset": dataset,
        "seed": None,
        "shot": shot,
        "value": value,
    }


def test_leaderboard_omits_models_without_exact_reference_keys():
    frame = pd.DataFrame([
        _row("xgb", "a", 1.0),
        _row("xgb", "b", 2.0),
        _row("cat", "a", 1.5),
        _row("cat", "b", 2.5),
        _row("light", "a", 1.2),
    ])
    panel = Panel(
        "beyondarena", "regression", "regression", "normalized_rmse",
        "Regression", "Normalized RMSE", lower_is_better=True,
    )

    summary = complete_cell_summary(frame, panel)

    assert set(summary["model"]) == {"xgb", "cat"}
    assert set(summary["comparison_keys"]) == {2}


def test_regression_panel_uses_median_and_interquartile_range():
    frame = pd.DataFrame([
        _row("xgb", "a", 1.0),
        _row("xgb", "b", 2.0),
        _row("xgb", "c", 100.0),
    ])
    panel = Panel(
        "beyondarena", "regression", "regression", "normalized_rmse",
        "Regression", "Normalized RMSE", lower_is_better=True, robust=True,
    )

    row = complete_cell_summary(frame, panel).iloc[0]

    assert row["mean"] == 2.0
    assert row["lo"] == 1.5
    assert row["hi"] == 51.0


def test_minmax_score_orients_lower_metrics_so_one_is_best():
    frame = pd.DataFrame([
        _row("xgb", "a", 1.0),
        _row("cat", "a", 3.0),
        _row("light", "a", 2.0),
        _row("xgb", "b", 4.0),
        _row("cat", "b", 2.0),
        _row("light", "b", 3.0),
    ])
    panel = Panel(
        "beyondarena", "regression", "regression", "normalized_rmse",
        "Regression", "Normalized RMSE", lower_is_better=True,
    )

    summary = minmax_cell_summary(frame, panel).set_index("model")

    assert summary.loc["xgb", "mean"] == 0.5
    assert summary.loc["cat", "mean"] == 0.5
    assert summary.loc["light", "mean"] == 0.5
    assert summary["lo"].between(0, 1).all()
    assert summary["hi"].between(0, 1).all()


def test_classification_rank_table_respects_metric_direction():
    frame = pd.DataFrame([
        {
            "benchmark": "beyondarena", "task_type": "classification",
            "class_kind": "multiclass", "metric": "log_loss",
            "model": model, "dataset": "a", "seed": None, "shot": 4,
            "value": value,
        }
        for model, value in (("xgb", 0.8), ("cat", 0.5), ("light", 1.0))
    ])
    panel = Panel(
        "beyondarena", "classification", "multiclass", "log_loss",
        "Multiclass", "Log loss", lower_is_better=True,
    )

    ranks = classification_result_table(frame, panel, ranks=True).set_index("Artifact model label")

    assert ranks.loc["cat", 4] == 1
    assert ranks.loc["xgb", 4] == 2
    assert ranks.loc["light", 4] == 3


def test_classification_rank_is_average_of_dataset_ranks_not_rank_of_mean():
    rows = []
    # XGBoost wins two datasets narrowly and loses one by a large margin. Its
    # average metric is worse, but its average rank is better.
    for dataset, xgb, cat in (("a", 0.9, 0.8), ("b", 0.9, 0.8), ("c", 0.0, 0.8)):
        for model, value in (("xgb", xgb), ("cat", cat)):
            rows.append({
                "benchmark": "beyondarena", "task_type": "classification",
                "class_kind": "binary", "metric": "roc_auc", "model": model,
                "dataset": dataset, "seed": None, "shot": 4, "value": value,
            })
    panel = Panel(
        "beyondarena", "classification", "binary", "roc_auc",
        "Binary", "ROC AUC",
    )

    ranks = classification_result_table(
        pd.DataFrame(rows), panel, ranks=True,
    ).set_index("Artifact model label")

    assert ranks.loc["xgb", 4] == 4 / 3
    assert ranks.loc["cat", 4] == 5 / 3


def test_classification_markdown_contains_metric_and_rank_tables():
    rows = []
    for class_kind, metric, values in (
        ("binary", "roc_auc", {"xgb": 0.7, "cat": 0.8}),
        ("multiclass", "log_loss", {"xgb": 0.9, "cat": 0.6}),
    ):
        for model, value in values.items():
            for shot in (4, 8, 16, 32):
                rows.append({
                    "benchmark": "beyondarena", "task_type": "classification",
                    "class_kind": class_kind, "metric": metric, "model": model,
                    "dataset": "a", "seed": None, "shot": shot, "value": value,
                })

    rendered = classification_markdown(pd.DataFrame(rows))

    assert "## Binary classification" in rendered
    assert "### Binary classification ranks" in rendered
    assert "## Multiclass classification" in rendered
    assert "### Multiclass classification ranks" in rendered
    assert rendered.count("**1.00**") == 8


def test_local_final_best_checkpoint_joins_the_classification_only_family(monkeypatch):
    monkeypatch.setattr(plot_baseline_leaderboard, "HIDE_SELECTED_CHECKPOINTS", False)
    frame = pd.DataFrame({
        "model": [
            "qwen35-9b-local-final-best-32000-kmix-93421f41",
            "local-t4-sft-step9600-32000-kmix-93421f41",
        ],
    })

    assert models_for(frame)[-1] == "qwen35-9b-local-final-best-32000-kmix-93421f41"
    assert display_name("qwen35-9b-local-final-best-32000-kmix-93421f41") == (
        "Qwen 3.5 9B classification-only Direct-SFT (32k, query-only loss)"
    )
    # Same training job, earlier checkpoint. Both evaluated at scale 32000, so
    # plotting both would collapse them onto one legend entry and one color.
    assert "local-t4-sft-step9600-32000-kmix-93421f41" not in models_for(frame)


def test_classification_markdown_appends_elo_sections():
    from figures.plot_baseline_leaderboard import ELO_ANCHOR_MODELS, classification_markdown

    rows = []
    for class_kind, metric, values in (
        ("binary", "roc_auc", {"xgb": 0.7, "cat": 0.8, "light": 0.75}),
        ("multiclass", "log_loss", {"xgb": 0.9, "cat": 0.6, "light": 0.8}),
    ):
        for model, value in values.items():
            for shot in SHOTS:
                for i in range(3):
                    rows.append({
                        "benchmark": "beyondarena", "task_type": "classification",
                        "class_kind": class_kind, "metric": metric, "model": model,
                        "dataset": f"ba-{class_kind}{i}-s0", "seed": None, "shot": shot,
                        "value": value, "dataset_group": f"ba-{class_kind}{i}",
                    })
    rendered = classification_markdown(pd.DataFrame(rows, columns=TIDY_COLUMNS))
    assert "## BeyondArena Elo, all task types" in rendered
    assert "## BeyondArena Elo, classification" in rendered
    assert "## BeyondArena Elo, regression" not in rendered
    assert "| CatBoost | `cat` | **" in rendered
    assert "| LightGBM | `light` |" in rendered
    assert rendered.count("**1.00**") == 8
    assert ELO_ANCHOR_MODELS == ("xgb", "light", "cat", "tabpfnv2p5", "tabpfnv3", "tabpfnv3p5", "icl")


def test_every_row_loss_labels_join_the_scale_family(monkeypatch):
    monkeypatch.setattr(plot_baseline_leaderboard, "HIDE_SELECTED_CHECKPOINTS", False)
    frame = pd.DataFrame({"model": [
        "qwen35-9b-classification-only-direct-sft-8000-every-row-loss-8614fd91",
        "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef",
        "xgb",
    ]})
    models = models_for(frame)
    assert models[-2:] == (
        "qwen35-9b-classification-only-direct-sft-8000-every-row-loss-8614fd91",
        "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef",
    )
    assert display_name(models[-2]) == "Qwen 3.5 9B classification-only Direct-SFT (8k)"
    assert display_name(models[-1]) == "Qwen 3.5 9B classification-only Direct-SFT (16k, query-only loss)"


def test_row_causal_t4c4000_label_counts_its_classification_tables(monkeypatch):
    monkeypatch.setattr(plot_baseline_leaderboard, "HIDE_SELECTED_CHECKPOINTS", False)
    """The 4,000-table corpus is mixed; the run saw 1,957 classification tables."""

    label = "qwen35-9b-classification-only-direct-sft-t4c4000-row-causal-v3-onceper-90aa37bf"
    frame = pd.DataFrame({"model": [label, "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef"]})
    assert models_for(frame)[-2] == label
    assert display_name(label) == (
        "Qwen 3.5 9B classification-only Direct-SFT (2k, row-causal prompt)"
    )


def test_recipes_sharing_a_scale_color_get_distinct_line_styles():
    from figures.plot_baseline_leaderboard import model_color, model_style

    kmix = "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef"
    every_row = "qwen35-9b-classification-only-direct-sft-16000-every-row-loss-d8322381"
    assert model_color(kmix) == model_color(every_row)
    assert model_style(kmix) != model_style(every_row)
    assert model_style("xgb") == {"linestyle": "-", "marker": "o"}


def test_study_recipes_join_the_leaderboard_after_the_scale_ladder():
    from figures.plot_baseline_leaderboard import model_color, model_style

    frame = pd.DataFrame({"model": [
        "qwen35-9b-direct-sft-study-depth-semantic-0043b479",
        "qwen35-9b-direct-sft-study-query-semantic-51bc13f5",
        "qwen35-9b-classification-only-direct-sft-16000-kmix-deadbeef", "xgb",
    ]})
    models = models_for(frame)
    assert models[-2:] == (
        "qwen35-9b-direct-sft-study-query-semantic-51bc13f5",
        "qwen35-9b-direct-sft-study-depth-semantic-0043b479",
    )
    assert display_name(models[-1]) == "Qwen 3.5 9B study 4k (depth-balanced loss)"
    assert model_style(models[-1]) != model_style(models[-2])
    assert model_color(models[-1]) == model_color(models[-2])


def test_schedule_end_label_replaces_the_selected_checkpoint_once_complete():
    from figures.plot_baseline_leaderboard import scale_label, superseded

    selected = "qwen35-9b-classification-only-direct-sft-16000-every-row-loss-d8322381"
    last_step = "qwen35-9b-every-row-16000-last-step-38d274a5"
    assert display_name(last_step) != display_name(selected)
    assert display_name(last_step).endswith(", schedule end)")
    assert scale_label(last_step).recipe == scale_label(selected).recipe
    rows = [
        {"model": last_step, "benchmark": "beyondarena", "shot": shot}
        for shot in SHOTS
    ] + [{"model": selected, "benchmark": "beyondarena", "shot": 32}]
    frame = pd.DataFrame(rows)
    assert superseded(selected, set(frame["model"]), frame)
    assert not superseded(last_step, set(frame["model"]), frame)
    assert selected not in models_for(frame) and last_step in models_for(frame)
    # Selected checkpoints stay hidden even while the schedule end is partial.
    partial = frame[frame["shot"] != 4]
    assert selected not in models_for(partial) and last_step in models_for(partial)


def test_nested_8k_replaces_the_non_nested_8k_run_when_complete():
    old = "qwen35-9b-chat-scale-end-8000-tables-1-epoch-2798c420"
    nested = "qwen35-9b-chat-scale-end-8000-tables-1-epoch-81a82681"
    frame = pd.DataFrame([
        {"model": model, "benchmark": "beyondarena", "shot": shot}
        for model in (old, nested)
        for shot in SHOTS
    ])

    models = models_for(frame)

    assert old not in models
    assert nested in models


def test_the_query_only_run_sits_at_the_episodes_it_saw():
    """8,000 steps at batch 1 on the 16k corpus is an 8k exposure, like the 8k every-row run."""

    from figures.plot_baseline_leaderboard import scale_label, scale_size_of

    for label in ("qwen35-9b-kmix-16000-last-step-2f1ba149",
                  "qwen35-9b-classification-only-direct-sft-16000-kmix-09a5d242"):
        assert scale_size_of(scale_label(label)) == 8000
    assert display_name("qwen35-9b-kmix-16000-last-step-2f1ba149").startswith(
        "Qwen 3.5 9B classification-only Direct-SFT (8k, query-only loss")
    assert scale_size_of(scale_label("qwen35-9b-kmix-16000-last-step-deadbeef")) == 16000
