import json

import pandas as pd
import pytest

from tools.audit_final_matrix import (
    FOUNDATIONS,
    GBDTS,
    LLMTABBENCH_SEEDS,
    SHOTS,
    audit_frame,
    beyondarena_required_table_ids,
    llmtabbench_required_dataset_ids,
    selected_labels,
    validate_sft_handoff,
)
from tabgym.core.ids import stable_id


SIZES = (2000, 4000, 8000, 16000, 32000)


def _submission():
    return {
        "scales": [
            {
                "size": size,
                "model_label": f"scale-{size}",
                "training_job_id": f"training-{size}",
                "final_model_path": f"/models/{size}",
            }
            for size in SIZES
        ]
    }


def _handoff(submission, *, digest="submission-digest"):
    scales = [dict(scale) for scale in submission["scales"]]
    parent = {
        "size": 32000,
        "training_job_id": "training-32000",
        "final_model_path": "/models/32000",
    }
    identity = {
        "submission": {"sha256": digest},
        "scales": scales,
        "grpo_parent": parent,
    }
    return {
        "format_version": "sft-to-grpo-handoff-v1",
        "status": "verified",
        "handoff_id": stable_id("sft-handoff", identity),
        **identity,
    }


def test_final_audit_declares_every_cell_and_none_not_applicable():
    columns = (
        "benchmark model shot task_type metric class_kind value dataset seed".split()
    )
    frame = pd.DataFrame(columns=columns)
    coverage = {
        "beyondarena": {
            "evaluable_task_type_counts": {"classification": 1, "regression": 1},
        },
    }

    audited = audit_frame(
        frame,
        scale_labels=selected_labels(_submission()),
        coverage=coverage,
        beyondarena_table_ids={
            "classification": frozenset({"classification-table"}),
            "regression": frozenset({"regression-table"}),
        },
    )

    # Every model (the GBDTs, the foundation models, the base model and the
    # scale rungs) x 4 shots x 2 BeyondArena rows. Counted from the lists so a
    # baseline joining FOUNDATIONS widens the matrix instead of failing here.
    models = len(GBDTS) + len(FOUNDATIONS) + 1 + len(selected_labels(_submission()))
    assert len(audited) == models * len(SHOTS) * 2
    # TabICL has a regressor, so no cell is not applicable and an empty
    # frame completes no cell.
    assert not audited["complete"].any()
    assert "not_applicable" not in set(audited["status"])

    duplicate = _submission()
    duplicate["scales"][-1]["model_label"] = duplicate["scales"][0]["model_label"]
    with pytest.raises(ValueError, match="exactly the five T4 scale rungs"):
        selected_labels(duplicate)


def test_final_audit_requires_exact_scale_lineage_and_submission_digest():
    submission = _submission()
    handoff = _handoff(submission)
    validate_sft_handoff(
        submission, handoff, submission_sha256="submission-digest",
    )

    wrong_digest = _handoff(submission, digest="different")
    with pytest.raises(ValueError, match="different submission bytes"):
        validate_sft_handoff(
            submission, wrong_digest, submission_sha256="submission-digest",
        )

    wrong_parent = _handoff(submission)
    wrong_parent["grpo_parent"] = {**wrong_parent["grpo_parent"], "size": 16000}
    wrong_parent["handoff_id"] = stable_id("sft-handoff", {
        "submission": wrong_parent["submission"],
        "scales": wrong_parent["scales"],
        "grpo_parent": wrong_parent["grpo_parent"],
    })
    with pytest.raises(ValueError, match="exact 32k GRPO parent"):
        validate_sft_handoff(submission, wrong_parent)


def test_beyondarena_denominator_uses_exact_filtered_table_identities():
    coverage = {
        "beyondarena": {
            "unsupported": {"too-many-classes": "class_count_gt_10"},
            "evaluable_task_type_counts": {"classification": 1, "regression": 1},
        }
    }
    manifest = {
        "suite": "beyondarena",
        "tables": [
            {"dataset": "binary", "task_type": "classification", "table_id": "c1"},
            {"dataset": "continuous", "task_type": "regression", "table_id": "r1"},
            {
                "dataset": "too-many-classes",
                "task_type": "classification",
                "table_id": "excluded",
            },
        ],
    }

    assert beyondarena_required_table_ids(manifest, coverage) == {
        "classification": frozenset({"c1"}),
        "regression": frozenset({"r1"}),
    }

    manifest["tables"][0]["table_id"] = None
    with pytest.raises(ValueError, match="invalid task table"):
        beyondarena_required_table_ids(manifest, coverage)


def test_llmtabbench_denominator_requires_disjoint_groups_and_frozen_protocol(tmp_path):
    coverage = {"llmtabbench": {"evaluable_dataset_count": 2}}
    paths = []
    for index, name in enumerate(("adult", "bank")):
        path = tmp_path / f"group-{index}.json"
        path.write_text(json.dumps({
            "dataset_names": [name],
            "shots": list(SHOTS),
            "seeds": list(LLMTABBENCH_SEEDS),
            "serializations": ["feat_val"],
        }))
        paths.append(path)

    assert llmtabbench_required_dataset_ids(paths, coverage) == frozenset(
        {"adult", "bank"}
    )

    duplicate = json.loads(paths[1].read_text())
    duplicate["dataset_names"] = ["adult"]
    paths[1].write_text(json.dumps(duplicate))
    with pytest.raises(ValueError, match="overlapping"):
        llmtabbench_required_dataset_ids(paths, coverage)
