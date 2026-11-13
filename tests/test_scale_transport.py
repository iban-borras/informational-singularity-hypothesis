from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_scale_probability_transport as runner
from v2.predictive_growth import cross_scale as old
from v2.predictive_growth import cross_scale_source as receipts
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import scale_transport as core
from v2.predictive_growth import scale_transport_source as adapter
from v2.predictive_growth import scale_transport_verify as independent
from v2.predictive_growth.runtime import atomic, canonical, digest, read, sha


@pytest.fixture(scope='module')
def models():
    train = np.tile(np.array([0, 1, 1, 0, 0, 1, 1, 1], np.uint8), 64)
    reference = memory.base(np.tile(np.array([0, 0, 0, 1], np.uint8), 128))
    pool = memory.candidates(train, lengths=(2, 3, 4))
    anchor = memory.fit(train, pool, 'F4', 262144)[0]
    return anchor, reference, train


@pytest.mark.parametrize('exponent', [24, 26, 28, 30, 32, 34, 36])
def test_full_formula_and_suffix_independent_oracle(models, exponent):
    anchor, ref, target = models
    bundle = core.bundle(anchor, ref, targets=tuple(range(24, 37, 2)))
    actual, used = core.trace(core.compile_state(bundle, exponent), target)
    expected, lengths = independent.trace(bundle, exponent, target)
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-11)
    assert np.array_equal(used, lengths)
    assert np.isfinite(actual).all()


def test_zero_delta_and_equal_reference_reproduce_anchor(models):
    anchor, ref, target = models
    for reference, target_scale in ((ref, 24), (anchor, 36)):
        state = core.bundle(anchor, reference, targets=(24, 36))
        actual, used = core.trace(core.compile_state(state, target_scale), target)
        expected, lengths = old.trace(old.compile_state(anchor), target)
        assert np.allclose(actual[:, 3], expected[:, 0], rtol=1e-12, atol=1e-11)
        assert np.allclose(actual[:, 4], expected[:, 3], rtol=1e-12, atol=1e-11)
        assert np.array_equal(used, lengths)


@pytest.mark.parametrize('n', [0, 1, 5, 100, 256])
def test_empty_short_fallback_and_causality(models, n):
    anchor, ref, target = models
    state = core.bundle(anchor, ref)
    compiled = core.compile_state(state, 26)
    actual, used = core.trace(compiled, target[:n])
    assert actual.shape == (n, 5) and len(used) == n
    assert np.array_equal(actual[used == 0, 2], actual[used == 0, 3])
    assert np.array_equal(actual[used == 0, 2], actual[used == 0, 4])
    if n > 10:
        changed = target[:n].copy()
        changed[10:] = 71
        after, _ = core.trace(compiled, changed)
        assert np.array_equal(actual[:10], after[:10])


def test_log_normalization_extreme_and_domain_errors(models):
    weights = np.linspace(-100000, 100000, 72)
    normalized = core.log_normalize(weights)
    assert np.isfinite(normalized).all() and np.exp(normalized).sum() == 1.
    for bad in (np.ones(71), np.full(72, np.inf), np.full(72, np.nan)):
        with pytest.raises(ValueError):
            core.log_normalize(bad)
    anchor, ref, _ = models
    with pytest.raises(ValueError):
        core.bundle(anchor, ref, pair=(24, 22))
    with pytest.raises(ValueError):
        core.compile_state(core.bundle(anchor, ref), 25)


@pytest.mark.parametrize('family', core.FAMILIES)
def test_namespaced_synthetic_streams_are_fixed_and_distinct(family):
    a = core.synthetic(family, 1, 24, 'training', 256)
    assert np.array_equal(a, core.synthetic(family, 1, 24, 'training', 256))
    assert not np.array_equal(a, core.synthetic(family, 1, 24, 'evaluation', 256))
    assert set(a.tolist()) <= {0, 1}


@pytest.mark.parametrize('n', [0, 100, 256])
def test_all_loss_copy_and_cost_ledgers_independent(models, tmp_path, n):
    anchor, ref, train = models
    target = train[:n]
    state = core.bundle(anchor, ref)
    supports = receipts.synthetic_support(target)
    lineage = np.column_stack((np.ones(n, np.int64), supports[:, :4]))
    training = [(supports, target)]
    references = dict(local=anchor, mg=anchor, shared=anchor)
    rows = adapter.score(tmp_path, 'fixture', state, target, supports, lineage, training, references,
        dict(model='F4', budget_bytes=262144, target_scale=26, instrument='unit'), lambda: None)
    losses = adapter.array(tmp_path, 'fixture-losses.npy')
    used = adapter.array(tmp_path, 'fixture-used.npy')
    assert independent.check_rows(rows, state, references, target, supports, lineage, training, losses, used) == 4
    assert rows[0]['serving_bytes'] == len(canonical(state)) > len(canonical(anchor))
    assert sum(r['n'] for r in rows[0]['diagnostics']['common_anchor_copy']) == rows[0]['n']
    if n:
        changed = losses.copy()
        changed[-1, 3] += 1
        with pytest.raises(ValueError, match='probability replay'):
            independent.check_rows(rows, state, references, target, supports, lineage, training, changed, used)


def test_prepare_fails_without_synthetic_gate_before_opening_sources(monkeypatch):
    args = Namespace(stage='prepare', synthetic_run=None, synthetic_manifest_sha256=None)
    monkeypatch.setattr(runner, 'code_identity', lambda a: dict(code={}, design_sha256=runner.SPEC_SHA))
    monkeypatch.setattr(runner.events, 'parent', lambda *a: pytest.fail('Opened HSI before synthetic gate'))
    with pytest.raises(ValueError, match='synthetic run'):
        runner.identity_for(args)


def test_unreviewed_run_rejected_before_data_access(tmp_path):
    args = Namespace(audit=None, audit_sha256=None)
    with pytest.raises(ValueError, match='code review'):
        runner.code_identity(args)


def test_checkpoint_tamper_and_resume(tmp_path):
    atomic(tmp_path/'answer.json', {'n': 1})
    payload = dict(rows=4)
    atomic(tmp_path/'checkpoint.json', dict(identity_sha256='identity', key='case', stage='synthetic',
        payload=payload, payload_sha256=digest(payload), artifacts={'answer.json': sha(tmp_path/'answer.json')}))
    assert receipts.checkpoint(tmp_path, 'identity', 'case', 'synthetic')['payload'] == payload
    atomic(tmp_path/'answer.json', {'n': 2})
    with pytest.raises(ValueError, match='member differs'):
        receipts.checkpoint(tmp_path, 'identity', 'case', 'synthetic')


def test_positive_and_failure_activity_not_reinterpreted():
    def row(family, seed, model, **contrasts):
        return dict(family=family, seed=seed, model=model, target_scale=26,
                    budget_bytes=262144, q=1, contrasts=contrasts)
    checks = core.activity('drift', 1, [row('drift', 1, 'F1', base_drift_gain=.049)])
    assert len(checks) == 1 and checks[0]['passed'] is False
    checks = core.activity('memory', 1, [row('memory', 1, 'F4', context_gain=.2, qa_gain=.1)])
    assert len(checks) == 2 and all(c['passed'] for c in checks)
    assert core.activity('break', 1, [row('break', 1, 'F4')]) == []


def test_synthetic_small_complete_panel_independent_and_tamper(tmp_path):
    payload = adapter.synthetic_case(tmp_path, 'drift', 1, lambda: None, n=160)
    rows, count = independent.verify_panel(tmp_path, 'synthetic')
    assert count == payload['rows'] == 128
    assert {r['target_scale'] for r in rows} == {24, 26}
    assert len({r['primitive_tag'] for r in rows}) == 32
    flat, aggregates, costs = adapter.merged(rows)
    from v2.predictive_growth.finite_memory_source import write_csv
    for filename, values in (('contrasts.csv', flat), ('aggregates.csv', aggregates), ('portfolios.csv', costs)):
        write_csv(tmp_path/filename, values)
    independent.verify_tables(tmp_path, rows)
    tampered = read(tmp_path/'f26-F1-262144-bundle.json')
    tampered['reference']['unigram'][0] += 1
    atomic(tmp_path/'f26-F1-262144-bundle.json', tampered)
    with pytest.raises(ValueError, match='Source counts'):
        independent.verify_panel(tmp_path, 'synthetic')


def test_one_line_powershell_resume_quotes_spaces_and_apostrophes(tmp_path):
    args = Namespace(stage='synthetic', run_dir=tmp_path/"a'b c", workers=4,
                     audit=tmp_path/'audit code.md', audit_sha256='AB')
    result = runner.command(args)
    assert result.startswith('& ') and "a''b c" in result and '\n' not in result
    assert '--source-run' not in result and "'--execute'" in result


def test_no_execute_never_creates_output(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(['--stage', 'synthetic', '--run-dir', str(tmp_path/'not-created')])
    assert not (tmp_path/'not-created').exists()


def test_source_adapter_freeze_evaluate_and_independent_bindings(tmp_path, monkeypatch):
    slot = dict(horizon=16, phase_quarters=0, ownership='left')
    roots = {name: tmp_path/name for name in ('source_run', 'b6_prepared_run',
        'b6b_prepared_run', 'b6b_evaluated_run', 'b6c_prepared_run', 'prepared_run')}
    tokens = np.tile(np.array([0, 1, 1, 0, 0, 1, 1, 1], np.uint8), 20)
    supports = receipts.synthetic_support(tokens)
    lineage = np.column_stack((np.ones(len(tokens), np.int64), supports[:, :4]))
    pool = memory.candidates(tokens)
    states = {(m, b): memory.fit(tokens, pool, m, b)[0]
              for m in memory.MODELS for b in (65536, 262144)}
    mg = memory.export_grammar(adapter.grammar.fit(tokens, 65536))
    members = {}
    for e in range(20, 37, 2):
        key = old.panel(slot, e)
        panel = dict(slot, ell=1 << e)
        for depth in (23, 24):
            folder = roots['source_run']/'rows'/f'B{depth}-{key}'
            folder.mkdir(parents=True)
            adapter.events.save_array(folder/'events.npy', supports)
            adapter.events.save_array(folder/'event_lineage.npy', lineage)
            payload = dict(panel, depth=depth, key=f'B{depth}-{key}', events=len(tokens),
                source_chars=len(tokens), source_bits=len(tokens),
                event_fields=adapter.events.EVENT_FIELDS, lineage_fields=adapter.events.LINEAGE_FIELDS)
            artifacts = {f: sha(folder/f) for f in ('events.npy', 'event_lineage.npy')}
            atomic(folder/'receipt.json', dict(identity='parent', payload=payload,
                payload_sha256=digest(payload), artifacts=artifacts))
            members.update({p.relative_to(roots['source_run']).as_posix(): sha(p) for p in folder.iterdir()})
        for (m, b), state in states.items():
            atomic(receipts.model_path(roots['b6b_prepared_run'], key, m, b), state)
            atomic(roots['b6c_prepared_run']/'panels'/old.slot_key(slot)/f'{m}-{b}.json', state)
        for b in (65536, 262144):
            atomic(receipts.model_path(roots['b6b_prepared_run'], key, 'MG', b), mg)
        for name, file in (('b6b_prepared_run', 'train.npy'), ('b6b_evaluated_run', 'target.npy')):
            adapter.events.save_array(roots[name]/'panels'/key/file, tokens)
        atomic(roots['b6_prepared_run']/'panels'/key/'checkpoint.json', dict(payload=dict(
            source_chars=len(tokens), source_bits=len(tokens))))
    atomic(roots['source_run']/'manifest.json', dict(artifacts=members))
    panels = [dict(slot, ell=1 << e) for e in range(20, 37, 2)]
    identity = dict({k: str(v) for k, v in roots.items()}, parent_identity='parent',
        bindings=adapter.events.bindings(dict(artifacts=members), panels),
        pinned_manifests=dict(source_run=sha(roots['source_run']/'manifest.json')))
    prepared = roots['prepared_run']/'panels'/old.slot_key(slot)
    prepared.mkdir(parents=True)
    task = dict(slot=slot, inputs=identity)
    original = adapter.events.load_events
    def only_b23(*args, **kwargs):
        assert args[2] == 23, 'Preparation opened B24'
        return original(*args, **kwargs)
    monkeypatch.setattr(adapter.events, 'load_events', only_b23)
    assert adapter.prepare_slot(prepared, task, lambda: None)['target_payload_reads'] == 0
    rows, count = independent.verify_panel(prepared, 'prepare')
    assert count == 64
    independent.source_bindings(identity, old.slot_key(slot), prepared, prepared, 'prepare', rows)
    state_path = prepared/'F1-65536.json'
    clean = read(state_path)
    changed = dict(clean, target_exponents=[26])
    atomic(state_path, changed)
    with pytest.raises(ValueError, match='Production bundle'):
        independent.source_bindings(identity, old.slot_key(slot), prepared, prepared, 'prepare', rows)
    atomic(state_path, clean)
    monkeypatch.setattr(adapter.events, 'load_events', original)
    evaluated = tmp_path/'evaluated'
    evaluated.mkdir()
    assert adapter.evaluate_slot(evaluated, task, lambda: None)['rows'] == 384
    rows, count = independent.verify_panel(evaluated, 'evaluate', prepared)
    assert count == 384
    independent.source_bindings(identity, old.slot_key(slot), evaluated, prepared, 'evaluate', rows)
    assert adapter.array(evaluated, 'target-26.npy').dtype == np.uint8


def test_code_review_binds_design_and_five_new_files(tmp_path, monkeypatch):
    source = tmp_path/'scale_transport.py'
    source.write_bytes(b'synthetic code identity fixture')
    monkeypatch.setattr(runner, 'CODE', [source])
    monkeypatch.setattr(runner, 'REPO', tmp_path)
    review = tmp_path/'review.md'
    review.write_bytes(runner.SPEC_SHA.encode())
    args = Namespace(audit=review, audit_sha256=sha(review))
    with pytest.raises(ValueError, match='full digests'):
        runner.code_identity(args)
    review.write_bytes((runner.SPEC_SHA+'\n'+sha(source)).encode())
    args.audit_sha256 = sha(review)
    assert runner.code_identity(args)['code'] == {'scale_transport.py': sha(source)}


def test_worker_interruption_then_verified_resume(tmp_path, monkeypatch):
    calls = []
    def fixture(folder, family, seed, guard):
        calls.append(seed)
        atomic(folder/'answer.json', dict(family=family, seed=seed))
        if len(calls) == 1:
            raise RuntimeError('fixture interruption')
        return dict(rows=1)
    monkeypatch.setattr(adapter, 'synthetic_case', fixture)
    task = dict(folder=str(tmp_path), stage='synthetic', identity='unit', key='drift-seed1',
                family='drift', seed=1, seconds=60)
    with pytest.raises(RuntimeError, match='fixture interruption'):
        adapter.worker(task)
    assert not (tmp_path/'checkpoint.json').exists()
    expected = sha(tmp_path/'answer.json')
    assert adapter.worker(task) == task['key']
    assert sha(tmp_path/'answer.json') == expected and calls == [1, 1]
    assert adapter.worker(task) == task['key'] and calls == [1, 1]
