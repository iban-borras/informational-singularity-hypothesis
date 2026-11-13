import pytest

import hsi_v2_b_recursive_core_fringe_verify_48h as launcher
from v2.predictive_growth.runtime import atomic, read


def test_budget_extension_preserves_consumed_time_and_guards(tmp_path):
    atomic(tmp_path/'runtime/clock.json', dict(active_seconds=86401, peak_rss_bytes=123))
    progress = launcher.Progress(tmp_path)
    assert progress.clock.previous == 86401
    assert progress.clock.seconds == 172800
    assert progress.clock.rss_limit == 20 << 30
    progress.guard()
    assert progress.clock.elapsed >= 86401
    progress.save_samples()
    assert read(tmp_path/'runtime/extension_48h.json')['previous_active_seconds'] == 86401
    assert read(tmp_path/'runtime/profile_48h.json')['samples']
    progress.clock.previous = 172801
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        progress.clock.sample()


def test_existing_independent_pipeline_and_resume_with_extension(tmp_path, monkeypatch):
    from tests.test_recursive_core_fringe_verify_patch1 import (
        test_patch_cli_three_stages_identity_resume_and_immutable_inputs as pipeline)
    monkeypatch.setattr(launcher.verifier, 'Progress', launcher.Progress)
    pipeline(tmp_path, monkeypatch)


def test_dry_run(tmp_path):
    assert launcher.main(['--run-dir', str(tmp_path/'absent')]) == 0
    assert not list(tmp_path.iterdir())
