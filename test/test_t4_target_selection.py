import nltk
import pandas as pd

from tabgym.data.t4.target_selection import _summarize_column


def test_header_word_feature_requires_no_downloaded_nltk_data(monkeypatch):
    """Fresh CI/Cluster environments must score T4 targets from locked deps only."""

    monkeypatch.setattr(nltk.data, "path", [])
    series = pd.Series(["yes", "no", "yes"], name="customer status")

    summary = _summarize_column(series)

    assert summary["header_num_words"] == 2
    assert summary["header_num_chars"] == len("customer status")
