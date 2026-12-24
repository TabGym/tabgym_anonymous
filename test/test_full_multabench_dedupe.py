import json

from tabgym.leaderboard.explorer_data import load_tabgym_aggregations


def _aggregation(path, benchmark, tables, value):
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "config": {"benchmark": benchmark, "model_label": "m", "support_size": 4},
        "table_metrics": [{"table_id": t, "task_type": "classification", "protocol_kind": "binary",
                           "metrics": {"roc_auc": value}} for t in tables],
    }))
    return path


def test_core_row_wins_over_the_full_row_of_a_native_table(tmp_path):
    core = _aggregation(tmp_path / "core/aggregation.json", "multabench-real-target-budget64k",
                        ["mt-jigsaw-toxicity-f0"], 0.7)
    full = _aggregation(tmp_path / "full/aggregation.json", "multabench-full-real-target-budget64k",
                        ["mt-jigsaw-toxicity-f0", "mt-book-price-q4-f0"], 0.9)
    frame = load_tabgym_aggregations([core, full])
    rows = frame[frame["metric"].eq("roc_auc")].set_index(["benchmark", "dataset"])["value"]
    assert rows.to_dict() == {
        ("multabench-real-target-budget64k", "mt-jigsaw-toxicity-f0"): 0.7,
        ("multabench-binned-real-target-budget64k", "mt-book-price-q4-f0"): 0.9,
    }


def test_full_result_alone_keeps_its_native_tables(tmp_path):
    full = _aggregation(tmp_path / "full/aggregation.json", "multabench-full-budget64k",
                        ["mt-jigsaw-toxicity-f0"], 0.9)
    frame = load_tabgym_aggregations([full])
    assert set(frame["benchmark"]) == {"multabench-budget64k"}
