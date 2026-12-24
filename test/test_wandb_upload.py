from types import SimpleNamespace

from tabgym.post_training.wandb_upload import MAX_METADATA_KEYS, guard_wandb_model_upload, trim_metadata


class _FakeWandb:
    def __init__(self):
        self.artifacts = []

    def Artifact(self, name, type, metadata=None):  # noqa: A002, N802
        if metadata is not None and len(metadata) > MAX_METADATA_KEYS:
            raise ValueError("Artifact must not have more than 100 metadata keys.")
        self.artifacts.append(metadata)
        return name


class WandbCallback:  # the guard matches the class name of the Transformers callback
    def __init__(self, wandb, fail=None):
        self._wandb = wandb
        self.fail = fail

    def on_train_end(self, args, state, control, **kwargs):
        if self.fail:
            raise self.fail
        metadata = {f"eval/table_{i:03d}_roc_auc": 0.5 for i in range(150)}
        metadata["eval/loss"] = 1.0
        metadata["final_model"] = True
        return self._wandb.Artifact(name="model-x", type="model", metadata=metadata)


def _trainer(callback):
    return SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[object(), callback]))


def test_trim_keeps_final_model_and_short_names():
    metadata = {f"eval/table_{i:03d}": i for i in range(150)} | {"eval/loss": 1.0, "final_model": True}
    trimmed = trim_metadata(metadata)
    assert len(trimmed) == MAX_METADATA_KEYS
    assert trimmed["final_model"] is True and "eval/loss" in trimmed
    assert trim_metadata({"a": 1}) == {"a": 1}


def test_guard_trims_the_metadata_of_the_upload():
    wandb = _FakeWandb()
    callback = WandbCallback(wandb)
    assert guard_wandb_model_upload(_trainer(callback)) == 1
    assert callback.on_train_end(None, None, None) == "model-x"
    assert len(wandb.artifacts[0]) == MAX_METADATA_KEYS
    assert callback._wandb is wandb
    assert guard_wandb_model_upload(_trainer(callback)) == 0


def test_guard_turns_an_upload_failure_into_a_warning(capsys):
    callback = WandbCallback(_FakeWandb(), fail=RuntimeError("network"))
    guard_wandb_model_upload(_trainer(callback))
    assert callback.on_train_end(None, None, None) is None
    assert "W&B model upload failed" in capsys.readouterr().out
