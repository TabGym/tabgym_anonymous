import pytest


@pytest.fixture(autouse=True)
def _token_cache_in_tmp(tmp_path_factory, monkeypatch):
    """Put the shared tokenized caches of the training runner in a temporary directory.

    Without this, a test of ``run_training_job`` writes into the artifact root.
    """

    monkeypatch.setenv("TABGYM_TOKEN_CACHE_DIR", str(tmp_path_factory.mktemp("token-cache")))
