"""Keep the W&B model upload at the end of training from stopping the run.

With ``WANDB_LOG_MODEL=end``, the ``WandbCallback`` of Transformers uploads the
model in ``on_train_end``. It puts every numeric value of the run summary into
the artifact metadata, and a run with per-table eval metrics has more than the
100 keys that W&B 0.30 accepts. W&B then raises, and the exception stops the
run before its final save. ``guard_wandb_model_upload`` trims the metadata to
the limit and turns any other upload failure into a warning: the adapter on
disk is the record, and the W&B artifact is a copy.
"""

from __future__ import annotations

from typing import Any

#: The most metadata keys that W&B accepts in one artifact.
MAX_METADATA_KEYS = 100


def trim_metadata(metadata: dict[str, Any] | None, limit: int = MAX_METADATA_KEYS) -> dict[str, Any] | None:
    """Return at most ``limit`` keys of ``metadata``.

    ``final_model`` stays. The other keys go in order of name length, so the
    short aggregate names (``eval/loss``) stay before the long per-table names.
    """

    if metadata is None or len(metadata) <= limit:
        return metadata
    keep = ["final_model"] if "final_model" in metadata else []
    rest = sorted((key for key in metadata if key != "final_model"), key=lambda key: (len(key), key))
    keep += rest[: limit - len(keep)]
    return {key: metadata[key] for key in keep}


class _TrimmedWandb:
    """The ``wandb`` module, with ``Artifact`` metadata trimmed to the limit."""

    def __init__(self, module: Any):
        self._module = module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def Artifact(self, *args: Any, metadata: dict[str, Any] | None = None, **kwargs: Any) -> Any:  # noqa: N802
        return self._module.Artifact(*args, metadata=trim_metadata(metadata), **kwargs)


def _guarded_on_train_end(callback: Any, original: Any):
    def on_train_end(*args: Any, **kwargs: Any) -> Any:
        module = getattr(callback, "_wandb", None)
        if module is not None:
            callback._wandb = _TrimmedWandb(module)
        try:
            return original(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - an upload failure must not stop the run.
            print(f"WARNING: the W&B model upload failed ({type(error).__name__}: {error}); "
                  "the adapter on disk is not affected.", flush=True)
            return None
        finally:
            if module is not None:
                callback._wandb = module

    return on_train_end


def guard_wandb_model_upload(trainer: Any) -> int:
    """Guard the ``on_train_end`` of each W&B callback of ``trainer``; return their count."""

    handler = getattr(trainer, "callback_handler", None)
    guarded = 0
    for callback in getattr(handler, "callbacks", []):
        if type(callback).__name__ == "WandbCallback" and not getattr(callback, "_tabgym_guarded", False):
            callback.on_train_end = _guarded_on_train_end(callback, callback.on_train_end)
            callback._tabgym_guarded = True
            guarded += 1
    return guarded
