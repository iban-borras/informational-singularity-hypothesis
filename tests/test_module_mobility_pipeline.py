from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

import hsi_v2_b_module_mobility_census as cli
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.runtime import atomic, sha


def synthetic_parent(tmp_path, monkeypatch):
    source = tmp_path/'source'
    (source/'sources').mkdir(parents=True)
    g = graph.Graph()
    def word(text):
        return g.join(g.add(3, (1, int(c))) if c in '01' else g.add(1 if c == '(' else 2) for c in text)
    g.root = word('(00)(11)(00)(11)01')
    payload = g.encode(16 << 20)
    decoded = graph.decode(payload, 16 << 20)
    atomic(source/'sources/B23.bin', payload)
    atomic(source/'sources/B23.json', dict(summary=asdict(decoded.summaries[decoded.root]),
        snapshot_payload_reads=0, snapshot_payload_writes=0, independent_snapshot_payload_equality_claim=False))
    # B24 deliberately does not exist. Any attempt to open it must fail this test.
    atomic(source/'manifest.json', dict(artifacts={
        'sources/'+n: sha(source/'sources'/n) for n in ('B23.bin', 'B23.json')}))
    monkeypatch.setattr(cli, 'B5_SHA', sha(source/'manifest.json'))
    monkeypatch.setattr(cli, 'LEVELS', [1, 2, 3, 5])
    return source


def test_full_synthetic_source_pipeline_resume_and_separate_replay(tmp_path, monkeypatch):
    source = synthetic_parent(tmp_path, monkeypatch)
    run = tmp_path/'run'
    args = ['--stage', 'run', '--run-dir', str(run), '--source-run', str(source), '--workers', '1', '--execute']
    assert cli.main(args) == 0
    h = sha(run/'manifest.json')
    assert not run.with_name('run_review.json').exists()
    assert cli.main(args) == 0 and sha(run/'manifest.json') == h
    verify = ['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', h, '--execute']
    assert cli.main(verify) == 0
    report = run.with_name('run_review.json')
    value = json.loads(report.read_text())
    assert value['status'] == 'verified' and value['modules'] == 15
    old = sha(report)
    assert cli.main(verify) == 0 and sha(report) == old
    assert sha(run/'manifest.json') == h


def test_interrupted_scale_resumes_but_incomplete_checkpoint_cannot_skip(tmp_path, monkeypatch):
    source = synthetic_parent(tmp_path, monkeypatch)
    run = tmp_path/'run'
    worker = cli.scale_worker
    def interrupt(task):
        if task[1] == 3:
            raise RuntimeError('deliberate interruption')
        return worker(task)
    monkeypatch.setattr(cli, 'scale_worker', interrupt)
    args = ['--stage', 'run', '--run-dir', str(run), '--source-run', str(source), '--workers', '1', '--execute']
    with pytest.raises(RuntimeError, match='interruption'):
        cli.main(args)
    stop = json.loads(next((run/'runtime').glob('stop-*.json')).read_text())
    assert stop['completed_scales'] == [1, 2] and stop['unresolved_scales'] == [3, 5]
    assert not (run/'manifest.json').exists()
    first = sha(run/'scale-1/checkpoint.json')
    monkeypatch.setattr(cli, 'scale_worker', worker)
    assert cli.main(args) == 0 and sha(run/'scale-1/checkpoint.json') == first
    value = json.loads((run/'identity.json').read_text())
    atomic(run/'scale-1/checkpoint.json', dict(identity_sha256=cli.digest(value), level=1, artifacts={}))
    with pytest.raises(ValueError, match='checkpoint'):
        cli.checkpoint(run/'scale-1', value)


def test_parallel_spawn_workers_use_only_identified_b23_copy(tmp_path, monkeypatch):
    source = synthetic_parent(tmp_path, monkeypatch)
    run = tmp_path/'parallel'
    assert cli.main(['--stage', 'run', '--run-dir', str(run), '--source-run', str(source),
                     '--workers', '2', '--execute']) == 0
    h = sha(run/'manifest.json')
    assert cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', h, '--execute']) == 0
    summary = json.loads((run/'summary.json').read_text())
    assert [s['level'] for s in summary['scales']] == [1, 2, 3, 5]


def test_independent_replay_resumes_without_repeating_completed_scales(tmp_path, monkeypatch):
    from v2.predictive_growth import module_mobility_oracle as oracle
    source = synthetic_parent(tmp_path, monkeypatch)
    run = tmp_path/'run'
    assert cli.main(['--stage', 'run', '--run-dir', str(run), '--source-run', str(source),
                     '--workers', '1', '--execute']) == 0
    verify = ['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', sha(run/'manifest.json'), '--execute']
    replay, calls = oracle.verify, []
    def interrupt(source, level, *args):
        calls.append(level)
        if level == 3:
            raise RuntimeError('oracle interruption')
        return replay(source, level, *args)
    monkeypatch.setattr(oracle, 'verify', interrupt)
    with pytest.raises(RuntimeError, match='oracle interruption'):
        cli.main(verify)
    assert calls == [1, 2, 3]
    calls.clear()
    def finish(source, level, *args):
        calls.append(level)
        return replay(source, level, *args)
    monkeypatch.setattr(oracle, 'verify', finish)
    assert cli.main(verify) == 0 and calls == [3, 5]
    cache = run.with_name('run_verification')/'scale-1-review.json'
    old = json.loads(cache.read_text()); old['result']['modules'] = 0
    atomic(cache, old)
    with pytest.raises(ValueError, match='review checkpoint'):
        cli.main(verify)


def test_input_identity_and_forbidden_b24_are_not_waived(tmp_path, monkeypatch):
    source = synthetic_parent(tmp_path, monkeypatch)
    blobs, _ = cli.source_inputs(source)
    assert set(blobs) == {'B23.bin', 'B23.json', 'parent_manifest.json'}
    with (source/'sources/B23.bin').open('ab') as out:
        out.write(b'corruption')
    with pytest.raises(ValueError, match='identity differs'):
        cli.source_inputs(source)


def test_dry_run_opens_no_source_and_unidentified_directories_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'source_inputs', lambda *args: pytest.fail('dry run opened source'))
    assert cli.main(['--stage', 'run', '--run-dir', str(tmp_path)]) == 0
    (tmp_path/'keep.txt').write_text('keep', encoding='utf-8')
    with pytest.raises(ValueError, match='Nonempty unidentified'):
        cli.main(['--stage', 'run', '--run-dir', str(tmp_path), '--execute'])
    assert (tmp_path/'keep.txt').read_text() == 'keep'


def test_cli_help_has_no_payload_generation_or_scale_tuning_option():
    p = subprocess.run([sys.executable, cli.__file__, '--help'], capture_output=True, text=True, check=True)
    assert '--source-run' in p.stdout and '--execute' in p.stdout
    assert '--levels' not in p.stdout and '--generate' not in p.stdout


def test_guard_retains_limits_and_polling_errors_do_not_become_scientific_failures(tmp_path, monkeypatch):
    clock = cli.Clock(tmp_path)
    monkeypatch.setattr(clock, 'sample', lambda: (_ for _ in ()).throw(RuntimeError('ceiling')))
    with pytest.raises(RuntimeError, match='ceiling'):
        clock.guard()
    assert cli.telemetry(tmp_path/'absent.json') == {}
    (tmp_path/'bad.json').write_text('{', encoding='utf-8')
    assert cli.telemetry(tmp_path/'bad.json') == {}
    assert cli.LIMITS['aggregate_rss_bytes'] == 20 << 30
