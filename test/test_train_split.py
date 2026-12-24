"""TABGYM_TRAIN_SPLIT_MAX_MEMORY: the placement of a model that one process splits over GPUs."""

import pytest

from tabgym.post_training import runner


def test_no_split_without_the_variable(monkeypatch):
    monkeypatch.delenv(runner.TRAIN_SPLIT_ENV, raising=False)
    assert runner._split_placement() == {}


def test_split_gives_device_map_and_limits(monkeypatch):
    monkeypatch.setenv(runner.TRAIN_SPLIT_ENV, "0:24GiB, 1:64GiB")
    monkeypatch.setattr(runner, "world_size", lambda: 1)
    assert runner._split_placement() == {"device_map": "auto", "max_memory": {0: "24GiB", 1: "64GiB"}}


def test_split_refuses_several_processes(monkeypatch):
    monkeypatch.setenv(runner.TRAIN_SPLIT_ENV, "0:24GiB,1:64GiB")
    monkeypatch.setattr(runner, "world_size", lambda: 2)
    with pytest.raises(ValueError, match="one process"):
        runner._split_placement()


def test_one_device_model_gets_no_hook():
    class Model:
        hf_device_map = {"": 0}

        def get_submodule(self, name):  # pragma: no cover - must not be called
            raise AssertionError(name)

    runner._set_device_per_layer(Model())
