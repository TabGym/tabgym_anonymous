import pandas as pd
import pytest

from tabgym.leaderboard.explorer_data import TIDY_COLUMNS
from tabgym.leaderboard.rating_table import (
    ALL_SHOTS, absolute_elo_bootstrap, elo_bootstrap, elo_table, elo_wide, protocol_scores,
)


def _row(model, dataset, value, *, class_kind="binary", metric=None, shot=4, group=None,
         benchmark="beyondarena"):
    task_type = "regression" if class_kind == "regression" else "classification"
    metric = metric or {"binary": "roc_auc", "multiclass": "log_loss",
                        "regression": "normalized_rmse"}[class_kind]
    return {
        "benchmark": benchmark, "task_type": task_type, "class_kind": class_kind,
        "model": model, "dataset": dataset, "fold": None, "shot": shot, "seed": None,
        "metric": metric, "value": value, "source": "test", "dataset_group": group,
    }


def _frame(rows):
    return pd.DataFrame(rows, columns=TIDY_COLUMNS)


def test_elo_orders_by_protocol_direction_and_anchors_the_pool():
    rows = []
    for i in range(6):
        rows += [_row("cat", f"b{i}", 0.9), _row("xgb", f"b{i}", 0.7)]
        rows += [_row("cat", f"m{i}", 0.3, class_kind="multiclass"),
                 _row("xgb", f"m{i}", 0.8, class_kind="multiclass")]
    table = elo_table(_frame(rows), shots=(4,), anchor_models=("xgb", "cat"), pooled=False)
    elo = table.set_index("model")["elo"]
    assert elo["cat"] > elo["xgb"]
    assert elo.mean() == pytest.approx(1000.0)
    classification = elo_table(_frame(rows), shots=(4,), anchor_models=("xgb", "cat"),
                               scope="classification", pooled=False)
    assert set(classification["model"]) == {"cat", "xgb"}
    assert elo_table(_frame(rows), shots=(4,), anchor_models=("xgb",), scope="regression").empty


def test_dataset_splits_share_one_unit_of_weight():
    rows = []
    for split in range(3):
        rows += [_row("a", f"ba-x-s{split}", 0.9, group="ba-x"), _row("b", f"ba-x-s{split}", 0.6, group="ba-x")]
    rows += [_row("a", "ba-y-s0", 0.6, group="ba-y"), _row("b", "ba-y-s0", 0.9, group="ba-y")]
    weighted = elo_table(_frame(rows), shots=(4,), anchor_models=("a", "b"), pooled=False)
    assert weighted.set_index("model")["win_rate"].tolist() == pytest.approx([0.5, 0.5])
    assert weighted.set_index("model")["elo"]["a"] == pytest.approx(1000.0)
    assert weighted.set_index("model")["datasets"].tolist() == [2, 2]
    unweighted = elo_table(_frame([{**row, "dataset_group": None} for row in rows]),
                           shots=(4,), anchor_models=("a", "b"), pooled=False)
    assert unweighted.set_index("model")["elo"]["a"] > 1000.0


def test_models_without_regression_are_rated_on_classification_only():
    rows = []
    for i in range(4):
        rows += [_row("icl", f"b{i}", 0.9), _row("xgb", f"b{i}", 0.7),
                 _row("xgb", f"r{i}", 0.5, class_kind="regression"),
                 _row("cat", f"r{i}", 0.4, class_kind="regression"), _row("cat", f"b{i}", 0.8)]
    table = elo_table(_frame(rows), shots=(4,), anchor_models=("xgb", "cat"), pooled=False)
    by_model = table.set_index("model")
    assert by_model.loc["icl", "tables"] == 4
    assert by_model.loc["xgb", "tables"] == 8
    regression = elo_table(_frame(rows), shots=(4,), anchor_models=("xgb", "cat"),
                           scope="regression", pooled=False)
    assert "icl" not in set(regression["model"])


def test_only_the_exact_benchmark_label_counts_and_protocol_rows_only():
    rows = [_row("a", "t", 0.9), _row("b", "t", 0.6),
            _row("a", "t", 0.9, benchmark="beyondarena-structural"),
            _row("b", "t", 0.6, benchmark="beyondarena-structural"),
            _row("a", "t", 0.99, metric="accuracy"), _row("b", "t", 0.1, metric="protocol_roc_auc")]
    scores = protocol_scores(_frame(rows), shots=(4,))
    assert len(scores) == 2
    assert set(scores["metric"]) == {"roc_auc"}
    table = elo_table(_frame(rows), shots=(4,), anchor_models=("a", "b"), pooled=False)
    assert table.set_index("model")["tables"].tolist() == [1, 1]


def test_pooled_fit_plays_every_table_shot_pair():
    rows = []
    for shot in (4, 8):
        for i in range(3):
            rows += [_row("a", f"t{i}", 0.9, shot=shot), _row("b", f"t{i}", 0.5, shot=shot)]
    table = elo_table(_frame(rows), shots=(4, 8), anchor_models=("a", "b"))
    pooled = table[table["shot"].eq(ALL_SHOTS)].set_index("model")
    per_shot = table[table["shot"].ne(ALL_SHOTS)].groupby("model")["games"].sum()
    assert pooled["games"].tolist() == pytest.approx(per_shot.tolist())
    wide = elo_wide(table, shots=(4, 8))
    assert list(wide.columns) == ["model", "k=4", "k=8", ALL_SHOTS]
    assert wide.iloc[0]["model"] == "a"
    assert elo_wide(elo_table(_frame([]), shots=(4,), anchor_models=("a",)), shots=(4,)).empty


def test_strable_plays_the_beyondarena_games():
    """STRABLE multiclass is a log-loss game and regression a normalized-RMSE game."""

    rows = []
    for i in range(6):
        # a wins multiclass on ROC AUC, loses on log loss
        rows += [_row("a", f"m{i}", 0.9, class_kind="multiclass", metric="roc_auc", benchmark="strable"),
                 _row("b", f"m{i}", 0.6, class_kind="multiclass", metric="roc_auc", benchmark="strable"),
                 _row("a", f"m{i}", 0.9, class_kind="multiclass", metric="log_loss", benchmark="strable"),
                 _row("b", f"m{i}", 0.3, class_kind="multiclass", metric="log_loss", benchmark="strable")]
        # a wins regression on R², loses on normalized RMSE
        rows += [_row("a", f"r{i}", 0.8, class_kind="regression", metric="r2", benchmark="strable"),
                 _row("b", f"r{i}", 0.2, class_kind="regression", metric="r2", benchmark="strable"),
                 _row("a", f"r{i}", 0.9, class_kind="regression", metric="normalized_rmse", benchmark="strable"),
                 _row("b", f"r{i}", 0.4, class_kind="regression", metric="normalized_rmse", benchmark="strable")]
    table = elo_table(_frame(rows), shots=(4,), anchor_models=("a", "b"),
                      benchmark="strable", pooled=False).set_index("model")
    assert table.loc["b", "elo"] > table.loc["a", "elo"]
    assert table.loc["a", "tables"] == 12


def test_fold_tables_of_one_suite_dataset_share_one_unit_of_weight():
    from tabgym.leaderboard.explorer_data import dataset_group_for

    assert dataset_group_for("st-yelp_business-f2") == "st-yelp_business"
    assert dataset_group_for("mt-book-price-f0") == "mt-book-price"
    assert dataset_group_for("ba-adult-s3") == "ba-adult"
    assert dataset_group_for("some-other-table") == "some-other-table"


def test_pooled_fit_excludes_a_shot_only_part_of_the_board_ran():
    """k=64 is rated per shot but kept out of the pooled fit.

    Only ``cat`` and ``xgb`` are scored at k=64 here, and ``cat`` wins every
    one of those tables. Pooling them would lift its pooled rating on games
    ``llm`` never had a chance to play.
    """

    rows = []
    for i in range(6):
        for shot in (4, 64):
            rows += [_row("cat", f"b{i}", 0.9, shot=shot), _row("xgb", f"b{i}", 0.7, shot=shot)]
        rows.append(_row("llm", f"b{i}", 0.8, shot=4))
    frame = _frame(rows)
    shots = (4, 64)
    restricted = elo_table(frame, shots=shots, anchor_models=("xgb",), pooled_shots=(4,))
    everything = elo_table(frame, shots=shots, anchor_models=("xgb",))

    assert set(restricted[restricted["shot"].ne(ALL_SHOTS)]["shot"]) == {4, 64}
    pooled = restricted[restricted["shot"].eq(ALL_SHOTS)].set_index("model")
    assert set(pooled.index) == {"cat", "xgb", "llm"}
    at_four = restricted[restricted["shot"].eq(4)].set_index("model")["elo"]
    assert pooled["elo"].to_dict() == pytest.approx(at_four.to_dict())
    assert pooled.loc["cat", "games"] < everything[
        everything["shot"].eq(ALL_SHOTS)].set_index("model").loc["cat", "games"]


def test_bootstrap_intervals_bracket_the_point_estimate_and_are_reproducible():
    rows = []
    for i in range(12):
        rows += [_row("a", f"t{i}", 0.9 if i % 4 else 0.4), _row("b", f"t{i}", 0.6)]
    frame = _frame(rows)
    plain = elo_table(frame, shots=(4,), anchor_models=("a", "b"), pooled=False).set_index("model")
    table = elo_table(frame, shots=(4,), anchor_models=("a", "b"), pooled=False,
                      bootstrap=200, bootstrap_seed=7).set_index("model")
    # The point estimate is the same fit whether or not an interval is asked for.
    assert table["elo"].to_dict() == pytest.approx(plain["elo"].to_dict())
    for model in ("a", "b"):
        assert table.loc[model, "elo_lo"] <= table.loc[model, "elo"] <= table.loc[model, "elo_hi"]
        assert table.loc[model, "elo_hi"] > table.loc[model, "elo_lo"]
        assert table.loc[model, "replicates"] == 200
    again = elo_table(frame, shots=(4,), anchor_models=("a", "b"), pooled=False,
                      bootstrap=200, bootstrap_seed=7).set_index("model")
    assert again["elo_lo"].to_dict() == pytest.approx(table["elo_lo"].to_dict())
    other = elo_table(frame, shots=(4,), anchor_models=("a", "b"), pooled=False,
                      bootstrap=200, bootstrap_seed=8).set_index("model")
    assert other["elo_lo"].to_dict() != pytest.approx(table["elo_lo"].to_dict())


def test_the_bootstrap_resamples_datasets_not_split_tables():
    """Splitting a dataset five ways does not make it five times the evidence.

    The splits of one dataset repeat one comparison and already share a unit
    of weight in the fit, so they must move together in the resample. Drawing
    tables instead would narrow the interval for free.
    """

    def rows_for(groups, splits):
        rows = []
        for group in range(groups):
            for split in range(splits):
                winner = "a" if group % 3 else "b"
                loser = "b" if winner == "a" else "a"
                rows += [_row(winner, f"g{group}-s{split}", 0.9, group=f"g{group}"),
                         _row(loser, f"g{group}-s{split}", 0.6, group=f"g{group}")]
        return _frame(rows)

    def width(frame):
        table = elo_table(frame, shots=(4,), anchor_models=("a",), pooled=False,
                          bootstrap=300, bootstrap_seed=11).set_index("model")
        return table.loc["b", "elo_hi"] - table.loc["b", "elo_lo"]

    assert width(rows_for(groups=5, splits=4)) == pytest.approx(width(rows_for(groups=5, splits=1)))
    assert width(rows_for(groups=20, splits=1)) < 0.6 * width(rows_for(groups=5, splits=4))


def test_contrasts_are_anchor_free_and_report_the_replicate_share():
    rows = []
    for i in range(10):
        rows += [_row("a", f"t{i}", 0.9), _row("b", f"t{i}", 0.6), _row("c", f"t{i}", 0.3)]
    frame = _frame(rows)
    first = elo_bootstrap(frame, shots=(4,), anchor_models=("a",), pooled=False,
                          replicates=200, seed=3).contrasts(reference="c").set_index("model")
    second = elo_bootstrap(frame, shots=(4,), anchor_models=("b", "c"), pooled=False,
                           replicates=200, seed=3).contrasts(reference="c").set_index("model")
    # Moving the anchor shifts every rating by one constant, so a difference of
    # two ratings is unchanged.
    assert first["delta"].to_dict() == pytest.approx(second["delta"].to_dict())
    assert first["lo"].to_dict() == pytest.approx(second["lo"].to_dict())
    assert first.loc["a", "delta"] > 0 and first.loc["a", "lo"] > 0
    assert first.loc["a", "share_positive"] == 1.0
    assert first.loc["c", "delta"] == pytest.approx(0.0)


def test_a_model_rated_in_too_few_replicates_gets_no_interval():
    """A model that plays one dataset is absent whenever that dataset is not drawn."""

    rows = []
    for i in range(8):
        rows += [_row("a", f"t{i}", 0.9), _row("b", f"t{i}", 0.6)]
    rows += [_row("rare", "t0", 0.95)]
    table = elo_table(_frame(rows), shots=(4,), anchor_models=("a", "b"), pooled=False,
                      bootstrap=300, bootstrap_seed=5).set_index("model")
    assert table.loc["rare", "replicates"] < 300
    assert pd.isna(table.loc["rare", "elo_lo"])
    assert table.loc["a", "replicates"] == 300


def test_absolute_fit_puts_every_shot_on_one_scale():
    rows = []
    for i in range(8):
        noise = 0.01 * (i % 3)
        for shot, base in ((4, 0.6), (32, 0.8)):
            rows += [_row("a", f"b{i}", base + 0.05 + noise, shot=shot, group=f"g{i}"),
                     _row("b", f"b{i}", base, shot=shot, group=f"g{i}")]
    per_shot = elo_table(_frame(rows), shots=(4, 32), anchor_models=("a", "b"), pooled=False)
    per_shot = per_shot.set_index(["model", "shot"])["elo"]
    assert per_shot[("a", 4)] == pytest.approx(per_shot[("a", 32)])
    boot = absolute_elo_bootstrap(_frame(rows), shots=(4, 32), anchor_models=("a", "b"), replicates=40)
    elo = boot.point.set_index(["model", "shot"])["elo"]
    assert elo.mean() == pytest.approx(1000.0)
    assert elo[("b", 32)] > elo[("a", 4)] > elo[("b", 4)]
    assert elo[("a", 32)] > elo[("a", 4)]
    assert set(boot.elo) == {4, 32}
    table = boot.table().set_index(["model", "shot"])
    assert (table["elo_lo"] <= table["elo"] + 1e-3).all() and (table["elo"] <= table["elo_hi"] + 1e-3).all()
    contrast = boot.contrasts(reference="b").set_index(["model", "shot"])
    assert contrast.loc[("a", 4), "delta"] > 0


def test_absolute_fit_pools_as_the_mean_over_shots_and_backs_the_flag():
    rows = []
    for i in range(8):
        noise = 0.01 * (i % 3)
        for shot, base in ((4, 0.6), (32, 0.8)):
            rows += [_row("a", f"b{i}", base + 0.05 + noise, shot=shot, group=f"g{i}"),
                     _row("b", f"b{i}", base, shot=shot, group=f"g{i}")]
    rows.append(_row("c", "b0", 0.7, shot=4, group="g0"))
    kwargs = dict(shots=(4, 32), anchor_models=("a", "b"), pooled=True)
    boot = elo_bootstrap(_frame(rows), replicates=20, absolute=True, **kwargs)
    elo = boot.point.set_index(["model", "shot"])["elo"]
    assert elo[("a", ALL_SHOTS)] == pytest.approx((elo[("a", 4)] + elo[("a", 32)]) / 2)
    assert ("c", ALL_SHOTS) not in elo.index
    assert boot.elo[ALL_SHOTS]["a"].to_numpy() == pytest.approx(
        ((boot.elo[4]["a"] + boot.elo[32]["a"]) / 2).to_numpy())
    pooled = boot.contrasts(reference="b").set_index(["model", "shot"])
    assert pooled.loc[("a", ALL_SHOTS), "delta"] > 0
    table = elo_table(_frame(rows), absolute=True, **kwargs).set_index(["model", "shot"])["elo"]
    assert table[("a", 32)] == pytest.approx(elo[("a", 32)])
