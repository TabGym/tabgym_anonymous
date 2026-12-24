import json

import pytest

from tabgym.core.artifacts import load_typed_json, write_json_atomic
from tabgym.core.ids import canonical_json, stable_id, stable_seed
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType


def _records():
    return [
        TableRecord("cls_train", "family-a", TaskType.CLASSIFICATION, "train", 100, 5, 2),
        TableRecord("reg_val", "family-b", TaskType.REGRESSION, "validation", 80, 4),
        TableRecord("cls_test", "family-c", TaskType.CLASSIFICATION, "evaluation", 60, 3, 3),
    ]


def test_stable_identity_ignores_mapping_and_set_order():
    left = {"b": {3, 1, 2}, "a": [True, None]}
    right = {"a": [True, None], "b": {2, 3, 1}}
    assert canonical_json(left) == canonical_json(right)
    assert stable_id("example", left) == stable_id("example", right)


def test_nonfinite_identity_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        stable_id("example", {"loss": float("nan")})


def test_stable_seed_is_deterministic_and_bounded():
    assert stable_seed(1, "table", 3) == stable_seed(1, "table", 3)
    assert stable_seed(1, "table", 3) != stable_seed(1, "table", 4)
    assert 0 <= stable_seed("anything") < 2**32


def test_manifest_round_trip_and_order_independent_id(tmp_path):
    manifest = TableSplitManifest.build(_records(), seed=17)
    reversed_manifest = TableSplitManifest.build(list(reversed(_records())), seed=17)
    assert manifest.manifest_id == reversed_manifest.manifest_id

    path = tmp_path / "nested" / "split.json"
    write_json_atomic(path, manifest.to_dict())
    restored = load_typed_json(path, TableSplitManifest.from_dict)
    assert restored == manifest
    assert not list(path.parent.glob("*.tmp"))


def test_manifest_rejects_source_family_leakage():
    records = _records() + [
        TableRecord("variant", "family-a", TaskType.CLASSIFICATION, "evaluation", 50, 5, 2)
    ]
    with pytest.raises(ValueError, match="crosses splits"):
        TableSplitManifest.build(records, seed=0)


def test_manifest_rejects_invalid_task_metadata():
    with pytest.raises(ValueError, match="at least two classes"):
        TableSplitManifest.build(
            [TableRecord("bad", "bad-family", TaskType.CLASSIFICATION, "train", 10, 2, 1)],
            seed=0,
        )


def test_manifest_detects_tampering(tmp_path):
    manifest = TableSplitManifest.build(_records(), seed=17)
    payload = manifest.to_dict()
    payload["seed"] = 18
    path = tmp_path / "split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_typed_json(path, TableSplitManifest.from_dict)
