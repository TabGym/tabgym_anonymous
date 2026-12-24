"""One training output directory has one writer, also after the daemon moves the run."""

import json
import time

import pytest

from tabgym.post_training.run_claim import (
    RUN_CLAIM,
    RunClaim,
    RunOwnedElsewhere,
    build_run_claim_callback,
    read_run_claim,
)


def unknown(owner):
    return None


def write_moved_to(output_dir, target):
    path = output_dir / RUN_CLAIM
    claim = json.loads(path.read_text())
    claim["moved_to"] = target
    path.write_text(json.dumps(claim))


def age_heartbeat(output_dir, seconds):
    path = output_dir / RUN_CLAIM
    claim = json.loads(path.read_text())
    claim["heartbeat"] = time.time() - seconds
    path.write_text(json.dumps(claim))


def test_missing_claim_is_free(tmp_path):
    assert read_run_claim(tmp_path) is None
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=unknown).acquire()
    claim = read_run_claim(tmp_path)
    assert claim["owner"] == "box-a:tabgym-a.service"
    assert claim["moved_to"] is None
    assert set(claim) == {"owner", "started", "heartbeat", "moved_to"}


def test_requeued_copy_refused_by_run_claim(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    write_moved_to(tmp_path, "box-a:tabgym-x.service")   # the daemon moved the run
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "n315:slurm-9", alive=unknown).acquire()   # same Slurm job, requeued


def test_moved_claim_refuses_even_when_stale_and_dead(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    write_moved_to(tmp_path, "box-a:tabgym-x.service")
    age_heartbeat(tmp_path, 5000)
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "n317:slurm-9", alive=lambda owner: False).acquire()


def test_same_owner_reacquires(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    started = read_run_claim(tmp_path)["started"]
    # Slurm requeued the job on another node; no move happened.
    RunClaim(tmp_path, "n320:slurm-9", alive=unknown).acquire()
    claim = read_run_claim(tmp_path)
    assert claim["owner"] == "n320:slurm-9"
    assert claim["started"] == started


def test_live_claim_of_another_owner_refuses(tmp_path):
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=unknown).acquire()
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "box-b:tabgym-a.service", alive=unknown).acquire()


def test_stale_claim_of_dead_owner_is_taken(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    age_heartbeat(tmp_path, 1300)
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=lambda owner: False).acquire()
    assert read_run_claim(tmp_path)["owner"] == "box-a:tabgym-a.service"


def test_dead_owner_frees_at_once_and_unknown_means_alive(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "box-a:tabgym-a.service", alive=unknown).acquire()
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=lambda owner: False).acquire()
    assert read_run_claim(tmp_path)["owner"] == "box-a:tabgym-a.service"


def test_moved_to_owner_acquires(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    write_moved_to(tmp_path, "box-a:tabgym-x.service")
    RunClaim(tmp_path, "box-a:tabgym-x.service", alive=unknown).acquire()
    claim = read_run_claim(tmp_path)
    assert claim["owner"] == "box-a:tabgym-x.service"
    # The new owner has the run, so the move record goes. The live claim of
    # the new owner still refuses the old owner.
    assert claim["moved_to"] is None
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()


def test_refresh_moves_the_heartbeat_and_keeps_the_rest(tmp_path):
    claim = RunClaim(tmp_path, "n317:slurm-9", alive=unknown)
    claim.acquire()
    age_heartbeat(tmp_path, 600)
    before = read_run_claim(tmp_path)
    claim.refresh()
    after = read_run_claim(tmp_path)
    assert after["heartbeat"] > before["heartbeat"] + 500
    assert after["started"] == before["started"]


def test_refresh_refuses_a_claim_that_moved_away(tmp_path):
    claim = RunClaim(tmp_path, "n317:slurm-9", alive=unknown)
    claim.acquire()
    write_moved_to(tmp_path, "box-a:tabgym-x.service")
    with pytest.raises(RunOwnedElsewhere):
        claim.refresh()
    assert read_run_claim(tmp_path)["moved_to"] == "box-a:tabgym-x.service"


def test_release_removes_only_an_own_claim(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=unknown).release()
    assert read_run_claim(tmp_path) is not None
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).release()
    assert read_run_claim(tmp_path) is None
    assert not list(tmp_path.iterdir())


class _Claim:
    def __init__(self):
        self.refreshes = 0
        self.lost = None

    def refresh(self):
        self.refreshes += 1

    def check(self):
        if self.lost:
            raise RunOwnedElsewhere(self.lost)


def test_callback_refreshes_at_each_save_and_stops_a_lost_run_at_step_end():
    pytest.importorskip("transformers")
    claim = _Claim()
    callback = build_run_claim_callback(claim)
    callback.on_save(None, None, None)
    assert claim.refreshes == 1
    callback.on_step_end(None, None, None)
    claim.lost = "moved to box-a:tabgym-x.service"
    with pytest.raises(RunOwnedElsewhere):
        callback.on_step_end(None, None, None)


def test_stale_claim_of_a_queued_slurm_job_is_kept(tmp_path):
    RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
    age_heartbeat(tmp_path, 5000)
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "box-a:tabgym-a.service", alive=lambda owner: True).acquire()


def test_stale_claim_of_an_unknown_owner_is_taken(tmp_path):
    RunClaim(tmp_path, "box-b:tabgym-a.service", alive=unknown).acquire()
    age_heartbeat(tmp_path, 1300)
    RunClaim(tmp_path, "box-a:tabgym-a.service", alive=unknown).acquire()
    assert read_run_claim(tmp_path)["owner"] == "box-a:tabgym-a.service"


def wait_for(condition, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_heartbeat_thread_keeps_the_claim_fresh_and_marks_a_lost_claim(tmp_path):
    claim = RunClaim(tmp_path, "n317:slurm-9", alive=unknown)
    claim.acquire()
    age_heartbeat(tmp_path, 5000)
    claim.start_heartbeat(interval=0.02)
    try:
        # The thread writes the heartbeat with no step and no save.
        assert wait_for(lambda: time.time() - read_run_claim(tmp_path)["heartbeat"] < 60)
        claim.check()
        write_moved_to(tmp_path, "box-a:tabgym-x.service")
        assert wait_for(lambda: claim.lost is not None)
        with pytest.raises(RunOwnedElsewhere):
            claim.check()
        # The thread does not overwrite the claim of the new owner.
        assert read_run_claim(tmp_path)["moved_to"] == "box-a:tabgym-x.service"
    finally:
        claim.stop()
    assert claim.thread is None


def test_release_stops_the_heartbeat_thread(tmp_path):
    claim = RunClaim(tmp_path, "n317:slurm-9", alive=unknown)
    claim.acquire()
    claim.start_heartbeat(interval=0.02)
    thread = claim.thread
    claim.release()
    assert not thread.is_alive()
    time.sleep(0.1)
    assert read_run_claim(tmp_path) is None


def test_acquire_read_back_of_a_vanished_claim_is_a_refusal(tmp_path, monkeypatch):
    from tabgym.post_training import run_claim

    calls = []
    real = run_claim.read_run_claim

    def vanish_after_write(output_dir):
        calls.append(1)
        return real(output_dir) if len(calls) == 1 else None

    monkeypatch.setattr(run_claim, "read_run_claim", vanish_after_write)
    with pytest.raises(RunOwnedElsewhere):
        RunClaim(tmp_path, "n317:slurm-9", alive=unknown).acquire()
