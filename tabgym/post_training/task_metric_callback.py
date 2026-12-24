"""Expose task metrics to the Trainer at every evaluation.

The Trainer selects the exported checkpoint with ``metric_for_best_model``, read
from the dict its own evaluation loop produces, and that loop only knows
token-level loss. ``Trainer.evaluate`` calls ``on_evaluate`` with the metrics
dict and ``_determine_best_metric`` reads that same dict afterwards, so adding
the task metrics in place makes them selectable. Without this, naming a task
metric as the selection criterion raises ``KeyError`` at the first checkpoint
evaluation.

``eval_loss`` is not a substitute: it plateaus within about ten steps and then
varies by ~0.01 with no trend, so choosing among later checkpoints by it is
arbitrary.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from collections.abc import Callable, Iterator, Mapping, Sequence

from tabgym.post_training.distributed import broadcast_object, world_size

#: Task metrics arrive namespaced under "evaluation/". HuggingFace requires the
#: "eval_" prefix on anything it should treat as an evaluation metric.
SOURCE_PREFIX = "evaluation/"
TRAINER_PREFIX = "eval_"


def evaluation_batch_kwargs(inference_batch_size: int) -> dict[str, int]:
    """Pass a batch size to the evaluator only when it differs from the default."""

    return {"inference_batch_size": inference_batch_size} if inference_batch_size > 1 else {}


def to_trainer_metric_names(metrics: dict[str, Any]) -> dict[str, Any]:
    """Rename task metrics into the namespace the Trainer searches."""

    renamed: dict[str, Any] = {}
    for key, value in metrics.items():
        if key.startswith(SOURCE_PREFIX):
            key = TRAINER_PREFIX + key[len(SOURCE_PREFIX):]
        elif not key.startswith(TRAINER_PREFIX):
            key = TRAINER_PREFIX + key
        renamed[key] = value
    return renamed


@contextmanager
def scoring_model(model: Any) -> Iterator[Any]:
    """Yield the module that a rank gives to the evaluator.

    For an FSDP root, every rank gathers the parameters of the root unit only
    (the embeddings, the head, the final norm), and the context yields the
    wrapped module. The evaluator then never calls the forward of the root,
    which FSDP does not permit inside ``summon_full_params``. Each decoder
    layer gathers its own parameters in its forward with a collective, so
    every rank must run the same forward passes. ``generate`` sets
    ``synced_gpus`` for an FSDP module, so a rank that stops early continues
    to join the gathers. For any other model, the context yields the model.
    """

    from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel as FSDP

    if isinstance(model, FSDP):
        with FSDP.summon_full_params(model, recurse=False, writeback=False):
            yield model.module
    elif isinstance(model, FSDPModule):
        # FSDP2: the root is the model itself. ``unshard`` gathers the root
        # unit only; the decoder layers are units of their own.
        model.unshard()
        try:
            yield model
        finally:
            model.reshard()
    else:
        yield model


def score_on_every_rank(model: Any, score: Callable[[Any], Any]) -> Any:
    """Return ``score`` of rank 0 on every rank.

    In one process, the function calls ``score`` and does nothing more. With
    more processes, every rank calls ``score`` on the same inputs, because the
    forward passes of a sharded model are collective. ``broadcast_object``
    then gives the result of rank 0 to all ranks, so all ranks agree.
    """

    if world_size() == 1:
        return score(model)
    with scoring_model(model) as scored:
        result = score(scored)
    return broadcast_object(result)


def build_task_metric_callback(
    *,
    examples: Sequence[Any],
    tokenizer: Any,
    evaluator: Callable[..., Any],
    tracking_run: Any = None,
    finite: Callable[[dict[str, Any]], dict[str, Any]] = lambda m: m,
    inference_batch_size: int = 1,
    trigger: str = "evaluate",
    constants: Mapping[str, Any] | None = None,
):
    """Create a callback that scores the task at every evaluation or every save.

    `trigger="evaluate"` injects task metrics into the Trainer's own evaluation
    so checkpoint selection can read them. `trigger="save"` scores the task when
    a checkpoint is written and appends the result to log_history itself, for a
    trainer that runs no evaluation loop: GRPO's evaluation generates every eval
    prompt through vLLM, which cost more than the training between evaluations
    and crashed the interpreter in a C extension after a thousand generate calls.

    ``constants`` are values that do not change over the run, such as the
    reference pool's frozen ratings; they ride along in every tracker row so a
    chart draws them as flat lines beside the checkpoint's curve. They are
    kept out of the Trainer's metrics dict and log_history.

    Returns None when there is nothing to evaluate, so callers can pass the
    result straight through to the trainer factory.
    """

    if trigger not in ("evaluate", "save"):
        raise ValueError(f"unknown task-metric trigger {trigger!r}")

    if inference_batch_size < 1:
        raise ValueError("task evaluation batch size must be positive")
    if not examples:
        return None

    from transformers import TrainerCallback

    trigger_mode = trigger
    tracked_constants = to_trainer_metric_names(dict(constants or {}))

    class TaskMetricCallback(TrainerCallback):
        trigger = trigger_mode
        #: (step, metrics under their evaluation/ names, prediction rows) of
        #: the last scoring; the runner reuses it for the final scoring when
        #: the exported weights are the ones scored here.
        last_scoring: tuple[int, dict[str, Any], list[dict[str, Any]]] | None = None

        def _score(self, model, step: int):
            evaluator_kwargs = evaluation_batch_kwargs(inference_batch_size)
            # Every rank gets the metrics of rank 0, so all ranks select the
            # same checkpoint.
            raw, predictions = score_on_every_rank(
                model,
                lambda scored: evaluator(scored, tokenizer, examples, **evaluator_kwargs),
            ) or ({}, [])
            self.last_scoring = (int(step), dict(raw), list(predictions))
            return finite(to_trainer_metric_names(raw or {}))

        def _track(self, task_metrics, state):
            if tracking_run is not None:
                # Transformers' W&B callback has already committed its own row,
                # so passing global_step as W&B's ``step=`` can go backwards and
                # get the point rejected. Log a new row carrying
                # train/global_step as a field instead; charts use it as the x
                # axis and every point is retained, including step zero.
                tracking_run.log({
                    **tracked_constants,
                    **task_metrics,
                    "train/global_step": state.global_step,
                })

        def on_save(self, args, state, control, **kwargs):
            if self.trigger != "save":
                return control
            model = kwargs.get("model")
            if model is None:
                return control
            task_metrics = self._score(model, state.global_step)
            # No trainer evaluation wrote a row for this step, so the record is
            # appended here; trainer_metric_history.json reads it from here.
            history = getattr(state, "log_history", None)
            if history is not None:
                history.append({**task_metrics, "step": state.global_step})
            self._track(task_metrics, state)
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if self.trigger != "evaluate":
                return control
            # metrics is None for evaluation calls that report no metrics; there
            # is nothing to contribute to and nothing to select on.
            if metrics is None:
                return control
            model = kwargs.get("model")
            if model is None:
                return control
            task_metrics = self._score(model, state.global_step)
            # In place: _determine_best_metric reads this same dict afterwards.
            metrics.update(task_metrics)
            # Trainer.log already fired for this evaluation before on_evaluate,
            # so without this the deciding metric would be absent from
            # trainer_metric_history.json and the tracker. The row carries
            # eval_runtime whether or not the loss loop ran.
            history = getattr(state, "log_history", None)
            if history and any(key.startswith("eval_") for key in history[-1]):
                history[-1].update(task_metrics)
            self._track(task_metrics, state)
            return control

    return TaskMetricCallback()
