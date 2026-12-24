from tabgym.data.smoke import create_smoke_artifacts
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.materialize import load_rendered_manifest


def test_smoke_artifacts_are_complete_paired_and_idempotent(tmp_path):
    first = create_smoke_artifacts(tmp_path / "smoke")
    second = create_smoke_artifacts(tmp_path / "smoke")
    assert second == first
    train = load_rendered_manifest(first["train_rendered"])
    validation = load_rendered_manifest(first["validation_rendered"])
    assert (train.example_count, train.classification_count, train.regression_count) == (16, 8, 8)
    assert (validation.example_count, validation.classification_count, validation.regression_count) == (8, 4, 4)
    job = TrainingJobConfig.from_json(first["training_config"])
    assert job.job_id == first["training_job_id"]
    assert job.train_artifact_dir == first["train_rendered"]
