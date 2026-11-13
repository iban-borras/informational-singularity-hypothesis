from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_target_base_diagnostic as runner
from v2.predictive_growth import cross_scale as previous
from v2.predictive_growth import cross_scale_source as io
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import scale_transport_source as inherited
from v2.predictive_growth import target_base as core
from v2.predictive_growth import target_base_source as adapter
from v2.predictive_growth import target_base_verify as independent
from v2.predictive_growth.runtime import atomic, canonical, digest, read, sha


@pytest.fixture(scope='module')
def models():
    tokens = np.tile(np.array([0, 1, 1, 0, 0, 1, 1, 1], np.uint8), 32)
    pool = memory.candidates(tokens, lengths=(2, 3, 4))
    anchor = memory.fit(tokens, pool, 'F4', 262144)[0]
    target = memory.base(np.tile(np.array([0, 0, 0, 1], np.uint8), 64))
    return tokens, anchor, target


@pytest.mark.parametrize('n', [0, 1, 5, 128, 256])
@pytest.mark.parametrize('f', [26, 28, 36])
def test_independent_formula_suffix_and_causality(models, n, f):
    tokens, anchor, target = models
    state = core.bundle(anchor, {f: target})
    actual, used = core.trace(core.compile_state(state, f), tokens[:n])
    expected, lengths = independent.trace(state, f, tokens[:n])
    assert actual.shape == (n, 3) and np.isfinite(actual).all()
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-11)
    assert np.array_equal(used, lengths)
    assert np.array_equal(actual[used == 0, 0], actual[used == 0, 1])
    assert np.array_equal(actual[used == 0, 0], actual[used == 0, 2])
    if n > 10:
        changed = tokens[:n].copy()
        changed[10:] = 71
        after, _ = core.trace(core.compile_state(state, f), changed)
        assert np.array_equal(actual[:10], after[:10])


def test_anchor_base_recovery_no_reprior_fitting(models):
    tokens, anchor, target = models
    actual, used = core.trace(core.compile_state(core.bundle(anchor, {26: anchor}), 26), tokens)
    old, old_used = previous.trace(previous.compile_state(anchor), tokens)
    assert np.allclose(actual[:, 1], old[:, 0], rtol=1e-12, atol=1e-11)
    assert np.allclose(actual[:, 2], old[:, 3], rtol=1e-12, atol=1e-11)
    assert np.array_equal(used, old_used)
    state = core.bundle(anchor, {26: target})
    compiled = core.compile_state(state, 26)
    qb = memory.compile_state(anchor)[1]
    star = memory.compile_state(target)[1]
    pg = previous.compile_state(anchor)[0][2]
    for i, c in enumerate(anchor['contexts']):
        p = pg[i]*star[c['word'][-1]]/qb[c['word'][-1]]
        assert np.allclose(np.exp(compiled[5][i]), p/p.sum(), rtol=1e-12, atol=1e-12)
    assert np.allclose(np.exp(compiled[4]).sum(axis=1), 1., rtol=0, atol=1e-12)
    assert np.all(np.exp(compiled[5]) > 0)


def test_f1_and_sparse_target_base(models):
    tokens, _, target = models
    for base in (memory.base([]), target):
        state = core.bundle(memory.base(tokens), {26: base})
        loss, used = core.trace(core.compile_state(state, 26), tokens)
        assert not np.any(used)
        assert np.array_equal(loss[:, 0], loss[:, 1])
        assert np.array_equal(loss[:, 0], loss[:, 2])


def test_deterministic_active_zero_adverse_witnesses():
    actual, expected = core.witnesses(), independent.activity_checks()
    assert len(actual) == 4 and all(c['passed'] for c in actual)
    for a, b in zip(actual, expected):
        assert a['name'] == b['name'] and a['passed'] == b['passed']
        assert a['value'] == pytest.approx(b['value'], rel=1e-12, abs=1e-11)


def test_schema_cost_and_nonuniform_target_identity(models):
    _, anchor, target = models
    state = core.bundle(anchor, {26: target, 28: target})
    assert len(canonical(state)) > len(canonical(anchor))
    for invalid in (dict(state, formula='other'), dict(state, target_bases={}),
                    dict(state, target_bases={'26': {'unigram': []}})):
        with pytest.raises((ValueError, KeyError)):
            core.validate(invalid)
    with pytest.raises(KeyError):
        core.compile_state(state, 30)


def test_saved_synthetic_replay_complete_no_fitting_and_tamper(tmp_path, monkeypatch):
    source = tmp_path/'old'/'panels'/'drift-seed1'
    source.mkdir(parents=True)
    inherited.synthetic_case(source, 'drift', 1, lambda: None, n=160)
    out = tmp_path/'new'
    out.mkdir()
    monkeypatch.setattr(memory, 'fit', lambda *a, **k: pytest.fail('Repeated context fitting'))
    inputs = dict(b6d_synthetic_run=str(tmp_path/'old'))
    assert adapter.measured_slot(out, inputs, 'drift-seed1', 'synthetic', lambda: None)['rows'] == 128
    rows, originals = list(io.lines(out/'rows.jsonl')), list(io.lines(source/'rows.jsonl'))
    for j in range(0, len(rows), 4):
        tag = rows[j]['primitive_tag']
        state = read(out/(tag+'-bundle.json'))
        independent.check_group(out, source, source, state, rows[j:j+4], originals[j:j+4])
    for name, data in zip(('contrasts', 'aggregates', 'portfolios'), adapter.merged(rows)):
        adapter.tables.write_csv(out/(name+'.csv'), data)
    independent.verify_tables(out, rows)
    tag = rows[0]['primitive_tag']
    bad = inherited.array(out, tag+'-losses.npy').copy()
    bad[-1, 10] += 1
    adapter.events.save_array(out/(tag+'-losses.npy'), bad)
    with pytest.raises(ValueError, match='probability replay'):
        independent.check_group(out, source, source, read(out/(tag+'-bundle.json')), rows[:4], originals[:4])


def test_supplied_state_preparation_evaluation_and_empty_costs(tmp_path, models, monkeypatch):
    tokens, anchor, _ = models
    slot = dict(horizon=16, phase_quarters=0, ownership='left')
    key = previous.slot_key(slot)
    paths = {n: tmp_path/n for n in ('b6b_prepared_run', 'b6d_prepared_run', 'b6d_evaluated_run', 'prepared_run')}
    inputs = {k: str(v) for k, v in paths.items()}
    source = paths['b6d_prepared_run']/'panels'/key
    source.mkdir(parents=True)
    supports = io.synthetic_support(tokens)
    ancestry = np.column_stack((np.ones(len(tokens), np.int64), supports[:, :4]))
    for e in (22, 24):
        adapter.events.save_array(source/f'train-{e}.npy', tokens)
        adapter.events.save_array(source/f'events-{e}.npy', supports)
    for m in memory.MODELS:
        for b in (65536, 262144):
            atomic(source/f'{m}-{b}.json', inherited.core.bundle(anchor, anchor, routing=slot))
    oldout = paths['b6d_evaluated_run']/'panels'/key
    oldout.mkdir(parents=True)
    originals = []
    for e in range(26, 37, 2):
        panel = previous.panel(slot, e)
        for m in memory.MODELS:
            for b in (65536, 262144):
                atomic(io.model_path(paths['b6b_prepared_run'], panel, m, b), anchor)
        adapter.events.save_array(paths['b6b_prepared_run']/'panels'/panel/'train.npy', tokens)
        target = tokens if e == 26 else np.array([], np.uint8)
        support = supports if len(target) else supports[:0]
        lineage = ancestry if len(target) else ancestry[:0]
        for name, a in (('target', target), ('supports', support), ('ancestry', lineage)):
            adapter.events.save_array(oldout/f'{name}-{e}.npy', a)
        for m in memory.MODELS:
            for b in (65536, 262144):
                originals.extend(inherited.score(oldout, f'f{e}-{m}-{b}', read(source/f'{m}-{b}.json'),
                    target, support, lineage, [(supports, tokens)]*2,
                    dict(local=anchor, mg=anchor, shared=anchor), dict(model=m, budget_bytes=b,
                    target_scale=e, instrument='retrospective-B24', **slot), lambda: None))
    io.jsonlines(oldout/'rows.jsonl', originals)
    frozen = paths['prepared_run']/'panels'/key
    frozen.mkdir(parents=True)
    load = inherited.array
    def source_only(root, name):
        assert paths['b6d_evaluated_run'] not in Path(root).parents, 'Prepare opened B24'
        return load(root, name)
    monkeypatch.setattr(inherited, 'array', source_only)
    assert adapter.prepare_slot(frozen, inputs, key, lambda: None)['target_payload_reads'] == 0
    for m in memory.MODELS:
        for b in (65536, 262144):
            independent.frozen_state(inputs, key, m, b, read(frozen/f'{m}-{b}.json'))
    monkeypatch.setattr(inherited, 'array', load)
    out = tmp_path/'new-eval'
    out.mkdir()
    assert adapter.measured_slot(out, inputs, key, 'evaluate', lambda: None)['rows'] == 384
    rows = list(io.lines(out/'rows.jsonl'))
    for j in range(0, len(rows), 4):
        tag = rows[j]['primitive_tag']
        independent.check_group(out, oldout, source, read(out/(tag+'-bundle.json')), rows[j:j+4], originals[j:j+4])
    _, _, costs = adapter.merged(rows)
    for c in costs:
        assert c['declared_targets'] == 6 and c['evaluable_targets'] == 1
        assert c['diagnostic_serving_bytes'] == len(canonical(read(frozen/f'{c["model"]}-{c["budget_bytes"]}.json')))
    for name, data in zip(('contrasts', 'aggregates', 'portfolios'), adapter.merged(rows)):
        adapter.tables.write_csv(out/(name+'.csv'), data)
    independent.verify_tables(out, rows)
    # A changed baseline must fail, not silently alter the comparator identity.
    changed = dict(anchor, unigram=[1]*72)
    atomic(io.model_path(paths['b6b_prepared_run'], previous.panel(slot, 26), 'F2', 65536), changed)
    with pytest.raises(ValueError, match='first-order counts'):
        adapter.prepare_slot(frozen, inputs, key, lambda: None)


def test_missing_synthetic_gate_cannot_open_hsi(monkeypatch):
    monkeypatch.setattr(runner, 'code_identity', lambda a: dict(code={}, design_sha256=runner.SPEC_SHA))
    monkeypatch.setattr(runner, 'pin', lambda identity, args, name: None if name == 'b6d_synthetic_run'
                        else pytest.fail('Opened HSI before B6e capability gate'))
    monkeypatch.setattr(runner, 'read', lambda p: dict(status='verified', rows=4096,
        manifest_sha256=runner.EXPECTED['b6d_synthetic_run'], full_probability_replay=True,
        full_copy_replay=True, full_source_count_replay=True, full_paired_reductions=True))
    monkeypatch.setattr(runner, 'sha', lambda p: runner.REVIEWS['b6d_synthetic_run'])
    args = Namespace(stage='prepare', b6d_synthetic_run=Path('synthetic'), synthetic_run=None,
                     synthetic_manifest_sha256=None)
    with pytest.raises(ValueError, match='B6e synthetic replay'):
        runner.identity_for(args)


def test_no_review_no_execute_and_powershell_quotes(tmp_path):
    with pytest.raises(ValueError, match='code review'):
        runner.code_identity(Namespace(audit=None, audit_sha256=None))
    with pytest.raises(SystemExit):
        runner.main(['--stage', 'synthetic', '--run-dir', str(tmp_path/'not-created')])
    assert not (tmp_path/'not-created').exists()
    args = Namespace(stage='synthetic', run_dir=tmp_path/"a'b c", workers=4,
                     audit=tmp_path/'audit code.md', audit_sha256='AB')
    text = runner.command(args)
    assert text.startswith('& ') and "a''b c" in text and '\n' not in text
    assert '--b6d-evaluated-run' not in text and '--b6b-prepared-run' not in text


def test_worker_interruption_resume_and_tamper(tmp_path, monkeypatch):
    calls = []
    def fixture(folder, inputs, key, stage, guard):
        calls.append(key)
        atomic(folder/'answer.json', dict(key=key))
        if len(calls) == 1:
            raise RuntimeError('fixture interruption')
        return dict(rows=1)
    monkeypatch.setattr(adapter, 'measured_slot', fixture)
    task = dict(folder=str(tmp_path), inputs={}, stage='synthetic', identity='unit', key='case', seconds=60)
    with pytest.raises(RuntimeError, match='fixture interruption'):
        adapter.worker(task)
    assert not (tmp_path/'checkpoint.json').exists()
    assert adapter.worker(task) == adapter.worker(task) == 'case' and calls == ['case', 'case']
    atomic(tmp_path/'answer.json', dict(key='tampered'))
    with pytest.raises(ValueError, match='member differs'):
        adapter.worker(task)


def test_review_binds_new_files(tmp_path, monkeypatch):
    file = tmp_path/'target_base.py'
    atomic(file, b'code fixture')
    monkeypatch.setattr(runner, 'REPO', tmp_path)
    monkeypatch.setattr(runner, 'CODE', [file])
    monkeypatch.setattr(runner, 'NEW_CODE', [file])
    review = tmp_path/'review.md'
    atomic(review, runner.SPEC_SHA.encode())
    args = Namespace(audit=review, audit_sha256=sha(review))
    with pytest.raises(ValueError, match='five new code files'):
        runner.code_identity(args)
    atomic(review, (runner.SPEC_SHA+'\n'+sha(file)).encode())
    args.audit_sha256 = sha(review)
    assert runner.code_identity(args)['code'] == {'target_base.py': sha(file)}


def test_prepare_identity_never_pins_evaluated_inputs(tmp_path, monkeypatch):
    code = dict(code={}, design_sha256=runner.SPEC_SHA)
    monkeypatch.setattr(runner, 'code_identity', lambda a: code.copy())
    called = []
    def pin(identity, args, name):
        assert name != 'b6d_evaluated_run', 'Prepare touched B24 inputs'
        called.append(name)
        identity[name] = str(tmp_path/name)
        identity['pinned_manifests'][name] = runner.EXPECTED[name]
    monkeypatch.setattr(runner, 'pin', pin)
    monkeypatch.setattr(runner.verifier, 'inventory', lambda *a: None)
    monkeypatch.setattr(runner, 'sha', lambda p: runner.REVIEWS['b6d_synthetic_run'])
    def read(path):
        path = Path(path)
        if path.name == 'identity.json':
            return code
        if path.name == 'summary.json':
            return dict(activity_passed=True, activity_checks=[{}]*4)
        return dict(status='verified', rows=4096, manifest_sha256=runner.EXPECTED['b6d_synthetic_run'],
            full_probability_replay=True, full_copy_replay=True, full_source_count_replay=True, full_paired_reductions=True)
    monkeypatch.setattr(runner, 'read', read)
    args = Namespace(stage='prepare', b6d_synthetic_run=tmp_path/'old', synthetic_run=tmp_path/'synthetic',
                     synthetic_manifest_sha256=runner.EXPECTED['b6d_synthetic_run'])
    ident = runner.identity_for(args)
    assert called == ['b6d_synthetic_run', 'b6d_prepared_run', 'b6b_prepared_run']
    assert 'b6d_evaluated_run' not in ident and ident['stage'] == 'prepare'


def test_execute_human_console_manifest_and_no_repeated_work(tmp_path, monkeypatch, capsys):
    source = tmp_path/'old'
    source.mkdir()
    atomic(source/'witness.json', dict(n=1))
    inputs = dict(schema_version=1, stage='synthetic', keys=['unit'], pinned_manifests={},
                  b6d_synthetic_run=str(source))
    monkeypatch.setattr(runner, 'identity_for', lambda a: inputs)
    def worker(task):
        folder = Path(task['folder'])
        atomic(folder/'answer.json', dict(n=1))
        payload = dict(rows=1)
        atomic(folder/'checkpoint.json', dict(identity_sha256=digest(inputs), key='unit', stage='synthetic',
            payload=payload, payload_sha256=digest(payload), artifacts={'answer.json': sha(folder/'answer.json')}))
    def schedule(function, tasks, workers, clock, phase):
        assert phase == 'saved synthetic probability controls'
        for task in tasks:
            worker(task)
    monkeypatch.setattr(runner, 'schedule', schedule)
    def merge(run, identity, payloads):
        result = dict(outcome='unit-completed', activity_passed=True)
        atomic(run/'summary.json', result)
        return result
    monkeypatch.setattr(adapter, 'merge', merge)
    run = tmp_path/'new'
    run.mkdir()
    args = Namespace(stage='synthetic', run_dir=run, workers=1)
    assert runner.execute(args, run) == 0
    output = capsys.readouterr().out
    assert '[start] B6e / synthetic' in output and 'Resume: &' in output
    assert 'No fitting or snapshots' in output and 'Verify separately' in output
    assert read(run/'progress.json')['status'] == 'completed'
    assert runner.check_manifest(run)['outcome'] == 'unit-completed'
    manifest_sha = sha(run/'manifest.json')
    assert runner.execute(args, run) == 0 and sha(run/'manifest.json') == manifest_sha
    assert '[verified complete]' in capsys.readouterr().out


def test_cli_rejects_nested_output_before_any_input_read(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'execute', lambda *a: pytest.fail('Nested output accepted'))
    with pytest.raises(SystemExit):
        runner.main(['--stage', 'synthetic', '--run-dir', str(tmp_path/'input'/'nested'),
                     '--b6d-synthetic-run', str(tmp_path/'input'), '--execute'])
    assert not (tmp_path/'input').exists()


def test_complete_prepare_manifest_receipts_and_scope_flags(tmp_path, monkeypatch, models):
    _, anchor, target = models
    keys = [previous.slot_key(s) for s in previous.slots()]
    identity = dict(stage='prepare', keys=keys, pinned_manifests={})
    atomic(tmp_path/'identity.json', identity)
    bundle = core.bundle(anchor, {e: target for e in adapter.TARGETS})
    for key in keys:
        folder = tmp_path/'panels'/key
        for m in memory.MODELS:
            for b in (65536, 262144):
                atomic(folder/f'{m}-{b}.json', bundle)
        payload = dict(frozen_bundles=16, target_bases=6, target_payload_reads=0, snapshot_reads=0)
        atomic(folder/'checkpoint.json', dict(identity_sha256=digest(identity), key=key, stage='prepare',
            payload=payload, payload_sha256=digest(payload), artifacts={}))
    payloads = [read(tmp_path/'panels'/k/'checkpoint.json')['payload'] for k in keys]
    summary = adapter.merge(tmp_path, identity, payloads)
    def seal():
        atomic(tmp_path/'manifest.json', dict(stage='prepare', identity_sha256=digest(identity),
            outcome=summary['outcome'], artifacts={p.relative_to(tmp_path).as_posix(): sha(p)
            for p in tmp_path.rglob('*') if p.is_file() and p.name != 'manifest.json'}))
    checked = []
    def frozen(inputs, key, model, budget, state):
        assert state == bundle
        checked.append((key, model, budget))
    monkeypatch.setattr(independent, 'frozen_state', frozen)
    seal()
    report = independent.verify(tmp_path)
    assert report['status'] == 'verified' and report['rows'] == 0 and len(checked) == 256
    assert not (tmp_path/'rows.jsonl').exists()
    bad = dict(summary, unobserved_scale_forecast=True)
    atomic(tmp_path/'summary.json', bad)
    seal()
    with pytest.raises(ValueError, match='Scope flags'):
        independent.verify(tmp_path)


def test_explicit_post_execution_review_authority_is_not_an_audit(tmp_path, monkeypatch):
    decision = runner.REPO.parent/'msgs/20261013T2250_iban_to-ariadna_b6e-review-after-results.md'
    args = Namespace(execution_authorization=decision, execution_authorization_sha256=runner.POST_REVIEW_AUTH_SHA,
                     audit=None, audit_sha256=None)
    identity = runner.code_identity(args)
    assert identity['review_status'] == 'pending_post_execution'
    assert identity['audit_path'] is None and identity['audit_sha256'] is None
    assert identity['execution_authorization_sha256'] == sha(decision)
    assert len(identity['code']) == len(runner.CODE)
    args.run_dir, args.stage, args.workers = tmp_path/'output', 'synthetic', 4
    command = runner.command(args)
    assert "'--execution-authorization'" in command and '\n' not in command and "'--audit'" not in command


@pytest.mark.parametrize('problem', ['missing_digest', 'wrong_file', 'mixed_audit'])
def test_post_review_authority_rejects_unbound_or_mixed_claim(tmp_path, problem):
    decision = runner.REPO.parent/'msgs/20261013T2250_iban_to-ariadna_b6e-review-after-results.md'
    args = Namespace(execution_authorization=decision, execution_authorization_sha256=runner.POST_REVIEW_AUTH_SHA,
                     audit=None, audit_sha256=None)
    if problem == 'missing_digest':
        args.execution_authorization_sha256 = None
    elif problem == 'wrong_file':
        args.execution_authorization = tmp_path/'unapproved.md'
        atomic(args.execution_authorization, b'not the decision')
    else:
        args.audit_sha256 = 'AB'
    with pytest.raises(ValueError, match='exact B6e post-execution review decision'):
        runner.code_identity(args)
