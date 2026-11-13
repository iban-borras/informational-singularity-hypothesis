from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_finite_memory_comparison as runner
from v2.predictive_growth import dependency_grammar as grammar
from v2.predictive_growth import dependency_grammar_source as old
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import finite_memory_source as source
from v2.predictive_growth import finite_memory_verify as independent
from v2.predictive_growth.runtime import atomic, digest, read, sha


def completed_fixture(tmp_path, n=200):
    run = tmp_path/'run'
    folder = run/'panels'/'fixture'
    folder.mkdir(parents=True)
    train = np.tile([0, 0, 1, 0, 1, 1], 40)
    target = np.tile([0, 0, 1, 1, 0], (n+4)//5)[:n]
    originals = {b: grammar.fit(train, b) for b in grammar.BUDGETS}
    payload = source.train(folder, train, originals)
    baseline = {b: grammar.loss_trace(target, grammar.compile_model(originals[b]),
                grammar.compile_ablation(originals[b])) for b in grammar.BUDGETS}
    payload.update(source.score(folder, folder, target, baseline, payload))
    identity = dict(stage='synthetic', keys=['fixture'])
    atomic(run/'identity.json', identity)
    source.seal(folder, digest(identity), 'fixture', 'synthetic', payload)
    rows = independent.table(folder/'scores.csv')
    source.write_csv(run/'scores.csv', [dict(panel='fixture', **r) for r in rows])
    atomic(run/'summary.json', dict(panels=1, rows=64))
    atomic(run/'manifest.json', dict(identity_sha256=digest(identity),
        artifacts={p.relative_to(run).as_posix(): sha(p) for p in run.rglob('*') if p.is_file()}))
    return run


def test_complete_independent_reader_and_empty_rows(tmp_path):
    run = completed_fixture(tmp_path, n=159)
    verified = independent.verify(run)
    assert verified['status'] == 'verified'
    assert verified['rows'] == 64
    assert any(r['n'] == '0' and r['loss_mean'] == '' for r in independent.table(run/'scores.csv'))


@pytest.mark.parametrize('defect', ['provenance', 'model-domain'])
def test_independent_reader_rejects_inconsistent_cost_records(tmp_path, defect):
    run = completed_fixture(tmp_path)
    path = run/'panels/fixture/checkpoint.json'
    checkpoint = read(path)
    if defect == 'provenance':
        checkpoint['payload']['candidate_ledger_bytes'] += 1
        message = 'provenance size differs'
    else:
        checkpoint['payload']['models'][0] = checkpoint['payload']['models'][1]
        message = 'Model domain differs'
    atomic(path, checkpoint)
    manifest = read(run/'manifest.json')
    manifest['artifacts'][path.relative_to(run).as_posix()] = sha(path)
    atomic(run/'manifest.json', manifest)
    with pytest.raises(ValueError, match=message):
        independent.verify(run)


def test_inventory_tamper_stops_without_editing_the_run(tmp_path):
    run = completed_fixture(tmp_path)
    path = run/'panels/fixture/F2-65536.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='Artifact differs'):
        independent.verify(run)


def test_changed_loss_rejected_even_with_resealed_hashes(tmp_path):
    run = completed_fixture(tmp_path)
    path = run/'panels/fixture/losses-65536.npy'
    losses = np.load(path)
    losses[128, 1] += 1.
    old.save_array(path, losses)
    manifest = read(run/'manifest.json')
    manifest['artifacts'][path.relative_to(run).as_posix()] = sha(path)
    atomic(run/'manifest.json', manifest)
    with pytest.raises(ValueError, match='oracle differs'):
        independent.verify(run)


def task_fixture(root, key, folder):
    panel = dict(horizon=16, ell=1 << 20, phase_quarters=0, ownership='left')
    values = np.tile([0, 0, 1, 0, 1, 1], 25)
    events = np.zeros((len(values), 9), np.int64)
    starts = np.arange(len(values))
    events[:, 0] = events[:, 2] = starts
    events[:, 1] = events[:, 3] = starts+1
    events[:, 4], events[:, 5], events[:, 6] = 1, values, 1
    source_dir = root/'source'/key
    source_dir.mkdir(parents=True)
    old.save_array(source_dir/'events.npy', events)
    old.save_array(source_dir/'event_lineage.npy', np.zeros((len(values), 5), np.int64))
    payload = dict(depth=23, key='B23-'+key, **panel, event_fields=old.EVENT_FIELDS,
        events=len(values), source_chars=len(values), source_bits=len(values))
    parent = 'A'*64
    atomic(source_dir/'receipt.json', dict(identity=parent, payload=payload, payload_sha256=digest(payload),
        artifacts={name: sha(source_dir/name) for name in ('events.npy', 'event_lineage.npy')}))
    binding = dict(key=key, panel=panel, B23={name: dict(path=f'{key}/{file}', sha256=sha(source_dir/file))
        for name, file in (('events', 'events.npy'), ('lineage', 'event_lineage.npy'), ('receipt', 'receipt.json'))})
    trained = root/'old'/'panels'/key
    trained.mkdir(parents=True)
    hashes = {}
    for b in grammar.BUDGETS:
        path = trained/f'model-{b}.json'
        atomic(path, grammar.fit(values, b))
        hashes[path.name] = sha(path)
    atomic(trained/'checkpoint.json', dict(payload=dict(training_token_sha256=old.token_digest(values))))
    return dict(stage='prepare', identity='B'*64, seconds=600, key=key, folder=str(folder),
        binding=binding, source=str(root/'source'), old_prepared=str(root/'old'), parent_identity=parent,
        old_checkpoint_sha256=sha(trained/'checkpoint.json'), old_models=hashes)


def test_workers_and_checkpoint_resume_preserve_scientific_bytes(tmp_path):
    first = task_fixture(tmp_path, 'one', tmp_path/'run/one')
    second = task_fixture(tmp_path, 'two', tmp_path/'run/two')
    source.worker(first)
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert pool.submit(source.worker, second).result(timeout=180) == 'two'
    for filename in ('candidates.json', 'train.npy', *[f'{name}-{b}.json'
                     for name in source.STATES for b in grammar.BUDGETS]):
        assert sha(Path(first['folder'])/filename) == sha(Path(second['folder'])/filename)
    path = Path(first['folder'])/'checkpoint.json'
    before, stamp = path.read_bytes(), path.stat().st_mtime_ns
    assert source.worker(first) == 'one'
    assert path.read_bytes() == before and path.stat().st_mtime_ns == stamp
    atomic(Path(first['folder'])/'F2-65536.json', dict(broken=True))
    with pytest.raises(ValueError, match='Checkpoint member differs'):
        source.worker(first)


def test_synthetic_stage_identity_does_not_touch_hsi(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('HSI path read by synthetic stage')
    monkeypatch.setattr(runner, 'parent_chain', forbidden)
    monkeypatch.setattr(runner, 'approved_synthetics', forbidden)
    from argparse import Namespace
    identity = runner.identity_for(Namespace(stage='synthetic'))
    assert identity['keys'][0] == 'iid-seed1' and len(identity['keys']) == 32
    assert identity['snapshot_reads'] == 0


def test_scoring_does_not_refit_or_change_retained_models(tmp_path, monkeypatch):
    trained = tmp_path/'prepared'
    trained.mkdir()
    sequence = np.tile([0, 1, 0, 1, 1], 35)
    originals = {b: grammar.fit(sequence, b) for b in grammar.BUDGETS}
    payload = source.train(trained, sequence, originals)
    hashes = {p.name: sha(p) for p in trained.iterdir()}
    def forbidden(*args, **kwargs):
        raise AssertionError('Learner entered during evaluation')
    monkeypatch.setattr(memory, 'fit', forbidden)
    monkeypatch.setattr(grammar, 'fit', forbidden)
    target = np.tile([0, 1, 0, 1, 1], 40)
    baselines = {b: grammar.loss_trace(target, grammar.compile_model(originals[b]),
                 grammar.compile_ablation(originals[b])) for b in grammar.BUDGETS}
    source.score(tmp_path/'evaluated', trained, target, baselines, payload)
    assert {p.name: sha(p) for p in trained.iterdir()} == hashes


def test_cli_finalization_and_completed_resume_do_not_mutate_inventory(tmp_path, monkeypatch):
    from argparse import Namespace
    run = tmp_path/'completed'
    identity = dict(stage='prepare', keys=['one'])
    task = task_fixture(tmp_path, 'one', run/'panels/one')
    task['identity'] = digest(identity)
    source.worker(task)
    monkeypatch.setattr(runner, 'identity_for', lambda args: identity)
    args = Namespace(stage='prepare', run_dir=run, workers=1)
    assert runner.execute(args, run) == 0
    assert read(run/'progress.json')['status'] == 'completed'
    assert read(run.with_name(run.name+'_review.json'))['status'] == 'verified'
    before = {p.relative_to(run).as_posix(): sha(p) for p in run.rglob('*') if p.is_file()}
    assert runner.execute(args, run) == 0
    assert before == {p.relative_to(run).as_posix(): sha(p) for p in run.rglob('*') if p.is_file()}
