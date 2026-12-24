import pandas as pd

from tabgym.data.text_tables import beyondarena_text_datasets, is_text_table


def test_upstream_flags_sixteen_beyondarena_text_datasets():
    text = beyondarena_text_datasets()
    assert len(text) == 16
    assert {"emscad", "kickstarter", "drug_induced_autoimmunity_prediction"} <= text
    assert "coil_2000" not in text


def test_every_strable_and_multabench_table_is_text():
    groups = pd.Series(["ba-emscad", "ba-emscad-s1", "ba-coil_2000", "st-mercari", "mt-fake-job-posting"])
    assert is_text_table(groups).tolist() == [True, True, False, True, True]


def test_same_task_copies_share_one_pooled_group():
    from tabgym.leaderboard.aggregate_suites import pooled_rows

    rows = []
    for suite, group in (("beyondarena", "ba-kickstarter"), ("strable", "st-kickstarter-projects"),
                         ("multabench", "mt-kickstarter-funding"), ("strable", "st-mercari")):
        rows.append({"benchmark": suite, "model": "m", "shot": 4, "class_kind": "binary",
                     "metric": "roc_auc", "dataset": f"{group}-f0", "dataset_group": group, "value": 0.7})
    frame = pd.DataFrame(rows)
    merged = pooled_rows(frame)
    assert merged["dataset_group"].nunique() == 2
    assert pooled_rows(frame, merge_same_task=False)["dataset_group"].nunique() == 4
