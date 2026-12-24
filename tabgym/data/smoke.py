"""Small deterministic corpus exercising the production artifact path."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig
from tabgym.data.pipeline import MaterializationJobConfig, build_episode_artifacts
from tabgym.data.sampling import EpisodeSamplingConfig
from tabgym.data.tables import normalize_table
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.prompting.render import RenderingConfig
from tabgym.core.targets import TaskType
from tabgym.post_training.job import TrainingJobConfig


SMOKE_MODEL = "yujiepan/llama-2-tiny-random"
SMOKE_MODEL_REVISION = "74bb065d6381fdf9fcde5896cb32267ba2c0ee0a"


def _tables():
    train_cls = normalize_table(
        table_id="smoke-cls-train", source_family_id="smoke-cls-train",
        task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({
            "age": [19, 24, 31, 36, 43, 48, 55, 62],
            "segment": ["a", "a", "b", "b", "a", "b", "a", "b"],
        }),
        target=pd.Series(["no", "no", "yes", "yes", "no", "yes", "no", "yes"], name="responded"),
        task_description="Predict whether a customer responded.",
    )
    train_reg = normalize_table(
        table_id="smoke-reg-train", source_family_id="smoke-reg-train",
        task_type=TaskType.REGRESSION,
        features=pd.DataFrame({
            "area": [40, 50, 60, 70, 80, 90, 100, 110],
            "zone": ["x", "y", "x", "y", "x", "y", "x", "y"],
        }),
        target=pd.Series([80, 95, 120, 135, 160, 175, 200, 215], name="price"),
        task_description="Predict the property price.",
    )
    validation_cls = normalize_table(
        table_id="smoke-cls-validation", source_family_id="smoke-cls-validation",
        task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({
            "temperature": [10, 12, 14, 16, 18, 20, 22, 24],
            "weather": ["rain", "sun"] * 4,
        }),
        target=pd.Series(["stay", "go", "stay", "go", "stay", "go", "stay", "go"], name="decision"),
    )
    validation_reg = normalize_table(
        table_id="smoke-reg-validation", source_family_id="smoke-reg-validation",
        task_type=TaskType.REGRESSION,
        features=pd.DataFrame({
            "hours": [1, 2, 3, 4, 5, 6, 7, 8],
            "group": ["m", "n"] * 4,
        }),
        target=pd.Series([3, 5, 7, 9, 11, 13, 15, 17], name="score"),
    )
    return [train_cls, train_reg, validation_cls, validation_reg]


def create_smoke_artifacts(output_dir: str | Path) -> dict[str, str]:
    root = Path(output_dir).resolve()
    tables = _tables()
    records = [
        TableRecord(
            table.table_id, table.source_family_id, table.task_type,
            "train" if table.table_id.endswith("train") else "validation",
            len(table.features), len(table.features.columns),
            len(table.class_choices) if table.task_type == TaskType.CLASSIFICATION else None,
        )
        for table in tables
    ]
    split_manifest = TableSplitManifest.build(records, seed=0)
    split_path = root / "split.json"
    write_json_atomic(split_path, split_manifest.to_dict())

    rendered_paths: dict[str, Path] = {}
    for split, total in (("train", 16), ("validation", 8)):
        selected = [
            table for table in tables
            if (table.table_id.endswith("train")) == (split == "train")
        ]
        config = MaterializationJobConfig(
            split_manifest_path=str(split_path), split=split,
            source_output_dir=str(root / split / "source"),
            rendered_output_dir=str(root / split / "rendered"),
            sampling=EpisodeSamplingConfig(
                total_episodes=total, support_size=4, global_seed=0,
            ),
            rendering=RenderingConfig(max_chars_per_cell=100),
            shard_size=4,
        )
        build_episode_artifacts(selected, split_manifest, config)
        rendered_paths[split] = Path(config.rendered_output_dir)

    run_dir = root / "direct-sft-run"
    training = TrainingJobConfig(
        stage="direct_sft",
        base_model_name_or_path=SMOKE_MODEL,
        model_revision=SMOKE_MODEL_REVISION,
        train_artifact_dir=str(rendered_paths["train"]),
        eval_artifact_dir=str(rendered_paths["validation"]),
        output_dir=str(run_dir),
        sft=SFTStageConfig(
            runtime=TrainerRuntimeConfig(
                output_dir=str(run_dir), seed=0, per_device_train_batch_size=2,
                gradient_accumulation_steps=1, learning_rate=2e-4, max_steps=2,
                logging_steps=1, save_steps=1, eval_steps=1, bf16=False,
                gradient_checkpointing=False, report_to=("wandb",),
                # Gates have no reference pool to be rated against.
                metric_for_best_model="eval_classification_roc_auc",
            ),
            max_length=512,
            packing=False,
        ),
    )
    training_path = root / "direct-sft-job.json"
    write_json_atomic(training_path, training.to_dict())
    return {
        "root": str(root),
        "split_manifest": str(split_path),
        "train_rendered": str(rendered_paths["train"]),
        "validation_rendered": str(rendered_paths["validation"]),
        "training_config": str(training_path),
        "training_job_id": training.job_id,
    }
