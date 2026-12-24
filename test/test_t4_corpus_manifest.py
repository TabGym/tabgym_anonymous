"""The end of a T4 selection run must actually write its manifest.

A dead manifest literal sat between the selection loop and the real write and
referenced a name that no longer existed, so every complete run died with
NameError *after* doing all of its work -- while every interrupted run, which
took the incremental write path, looked fine. The failure was therefore
invisible until a run was allowed to finish.

These tests execute the completion path, which is the only way that class of bug
shows up.
"""

import json
import random
import subprocess
import sys

import numpy as np
import pandas as pd

from tabgym.data.t4.select_corpus import reservoir_sample


def _table(tmp, name, rows=200, seed=0):
    rng = np.random.RandomState(seed)
    frame = pd.DataFrame({
        "f_num": rng.randn(rows),
        "f_cat": rng.choice(["p", "q", "r"], size=rows),
        "f_int": rng.randint(0, 500, size=rows),
        "label": rng.choice(["yes", "no"], size=rows),
    })
    path = tmp / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return path


def _run(root, out, scan=50):
    """Run selection in a fresh interpreter.

    Selection forks a process pool. By the time the full suite reaches this
    test, pytest is holding ~57 threads, and forking from a multi-threaded
    parent deadlocks -- the test passes alone and hangs the suite, which is
    worse than not having it. A subprocess forks from a clean interpreter and
    still exercises the real end-to-end path.
    """

    result = subprocess.run(
        [sys.executable, "-m", "tabgym.data.t4.select_corpus",
         "--root", str(root), "--output", str(out),
         "--scan", str(scan), "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, (
        f"selection failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
    return result


def test_a_completed_run_writes_a_complete_manifest(tmp_path):
    root = tmp_path / "t4"
    root.mkdir()
    for i in range(6):
        _table(root, f"t{i}", seed=i)
    out = tmp_path / "corpus"

    _run(root, out)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["complete"] is True, "the completion path never ran"
    assert manifest["accepted_count"] == len(manifest["tables"])


def test_the_manifest_records_what_the_sample_was_drawn_from(tmp_path):
    """A kept-count alone cannot describe the corpus; the frame is needed too."""

    root = tmp_path / "t4"
    root.mkdir()
    for i in range(6):
        _table(root, f"t{i}", seed=i)
    out = tmp_path / "corpus"
    _run(root, out, scan=3)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sampled_paths"] == 3
    assert manifest["total_paths_walked"] == 6
    assert manifest["sampled_paths"] <= manifest["total_paths_walked"]


def test_reservoir_sample_reports_the_walk(tmp_path):
    root = tmp_path / "t4"
    root.mkdir()
    for i in range(10):
        _table(root, f"t{i}", rows=64, seed=i)
    sample, walked = reservoir_sample(root, 4, random.Random(0))
    assert len(sample) == 4
    assert walked == 10


def test_reservoir_sample_below_k_keeps_everything(tmp_path):
    root = tmp_path / "t4"
    root.mkdir()
    for i in range(3):
        _table(root, f"t{i}", rows=64, seed=i)
    sample, walked = reservoir_sample(root, 100, random.Random(0))
    assert len(sample) == 3 and walked == 3


def test_the_manifest_carries_a_content_address_for_its_generation(tmp_path):
    """"T4, 60k scan, seed X" cannot rebuild a corpus.

    The eligibility boundary, the binning policy, the quotas, the contamination
    artifacts and the code that applied them all change what survives selection.
    Two corpora could differ in every one of them and be described identically.
    """

    root = tmp_path / "t4"
    root.mkdir()
    for i in range(4):
        _table(root, f"t{i}", seed=i)
    out = tmp_path / "corpus"
    _run(root, out)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["generation_id"].startswith("t4-corpus-generation-")
    inputs = manifest["generation_inputs"]
    for key in ("root", "scan", "seed", "eligibility", "binning",
                "contamination_artifacts", "overlap_policy", "code_commit"):
        assert key in inputs, f"{key} does not enter the corpus identity"


def test_a_different_eligibility_or_filter_gives_a_different_identity(tmp_path):
    """Otherwise two different corpora are indistinguishable by their manifests."""

    root = tmp_path / "t4"
    root.mkdir()
    for i in range(4):
        _table(root, f"t{i}", seed=i)

    first = tmp_path / "a"
    _run(root, first, scan=4)
    second = tmp_path / "b"
    _run(root, second, scan=2)

    a = json.loads((first / "manifest.json").read_text())["generation_id"]
    b = json.loads((second / "manifest.json").read_text())["generation_id"]
    assert a != b, "scan size does not participate in the corpus identity"


def test_the_contamination_artifact_enters_by_content_not_by_path(tmp_path):
    """A path says nothing about which evaluation tables were excluded."""

    root = tmp_path / "t4"
    root.mkdir()
    _table(root, "t0", seed=0)

    artifact = tmp_path / "fp.json"
    artifact.write_text(json.dumps({"tables": []}))
    first = tmp_path / "a"
    _run_with_artifact(root, first, str(artifact))

    artifact.write_text(json.dumps({"tables": [
        {"table_id": "x", "is_test_set": True, "schema": "s", "columns": []},
    ]}))
    second = tmp_path / "b"
    _run_with_artifact(root, second, str(artifact))

    a = json.loads((first / "manifest.json").read_text())["generation_id"]
    b = json.loads((second / "manifest.json").read_text())["generation_id"]
    assert a != b, "the filter's contents do not participate in the corpus identity"


def _run_with_artifact(root, out, artifact):
    result = subprocess.run(
        [sys.executable, "-m", "tabgym.data.t4.select_corpus",
         "--root", str(root), "--output", str(out), "--scan", "10",
         "--workers", "1", "--eval-fingerprints", artifact],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
