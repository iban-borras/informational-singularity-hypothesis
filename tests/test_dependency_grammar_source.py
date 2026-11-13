from copy import deepcopy
import csv
import io
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_dependency_grammar_source as cli
from v2.predictive_growth import dependency_grammar as core
from v2.predictive_growth import dependency_grammar_source as adapter
from v2.predictive_growth.ordered_composition import Event, token
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, schedule, sha


PANELS = [dict(horizon=16, ell=1 << 20, phase_quarters=p, ownership='left') for p in (0, 1)]


def source_fixture(root, panels=PANELS, n=256):
    """Tiny coherent receipts/arrays only; never accesses a real HSI source."""
    root.mkdir(parents=True)
    identity, artifacts = digest('synthetic B5 fixture'), {}
    for panel in panels:
        step, span = panel['ell']//8+16, panel['ell']//8
        old_size = (n+1)*step
        for depth in (23, 24):
            size = n if depth == 23 or n == 0 else n+16
            events = np.zeros((size, 9), dtype=np.int64)
            lineage = np.full((size, 5), -1, dtype=np.int64)
            lineage[:, 0] = 0
            for i in range(size):
                start = bit_start = i*step
                kind = 0
                if depth == 24:
                    if i < n//2:
                        kind = 1
                    elif i < n:
                        kind = 2
                        start = old_size+2+(i-n//2)*step
                        bit_start = old_size+1+(i-n//2)*step
                    else:
                        start = bit_start = 3*old_size+i*step
                events[i, :7] = start, start+span, bit_start, bit_start+span, 1, (i//2) % 2, 1
                events[i, 7:] = ((start, bit_start) if i == 0 else
                                 (start-events[i-1, 1], bit_start-events[i-1, 3]))
                if kind:
                    shifts = np.array([0]*4 if kind == 1 else [old_size+2]*2+[old_size+1]*2)
                    lineage[i] = np.r_[kind, events[i, :4]-shifts]
            folder = root/'rows'/f'B{depth}-{adapter.panel_key(panel)}'
            adapter.save_array(folder/'events.npy', events)
            adapter.save_array(folder/'event_lineage.npy', lineage)
            p = dict(panel, key=folder.name, depth=depth, events=size,
                     event_fields=adapter.EVENT_FIELDS, lineage_fields=adapter.LINEAGE_FIELDS,
                     source_chars=old_size if depth == 23 else 5*old_size,
                     source_bits=old_size if depth == 23 else 5*old_size)
            members = {name: sha(folder/name) for name in ('events.npy', 'event_lineage.npy')}
            atomic(folder/'receipt.json', dict(identity=identity, payload=p,
                                              payload_sha256=digest(p), artifacts=members))
            for path in folder.iterdir():
                artifacts[path.relative_to(root).as_posix()] = sha(path)
    atomic(root/'manifest.json', dict(identity_sha256=identity, artifacts=artifacts,
        outcome='descriptive-whole-source-ordered-composition-completed'))
    return identity, adapter.bindings(read(root/'manifest.json'), panels)


def task(root, folder, binding, parent_identity, stage='prepare', **extra):
    return dict(root=str(root), folder=str(folder), binding=binding, parent_identity=parent_identity,
                identity=digest(stage), stage=stage, seconds=120, **extra)


def test_registry_is_the_complete_fixed_domain():
    panels = adapter.registry()
    assert len(panels) == len({adapter.panel_key(p) for p in panels}) == 144
    assert {p['ell'] for p in panels} == {1 << k for k in range(20, 37, 2)}
    assert {p['horizon'] for p in panels} == {16, 32}
    assert {p['phase_quarters'] for p in panels} == set(range(4))
    assert {p['ownership'] for p in panels} == {'left', 'right'}


def test_native_tokenizer_matches_b5_at_every_boundary():
    ell, rows, expected = 1024, [], []
    for rank in range(1, 33):
        for span in (1, 255, 256, 511, 512, 1023, 1024, 2047, 2048, 4095, 4096):
            for bit in (0, 1):
                event = Event(0, span, 0, span, rank, bit)
                rows.append([0, span, 0, span, rank, bit, 1, 0, 0])
                r, s, b = token(event, ell)
                expected.append((r*6+s)*2+b)
    np.testing.assert_array_equal(adapter.event_tokens(np.array(rows, dtype=np.int64), ell), expected)
    assert adapter.event_tokens(np.empty((0, 9), dtype=np.int64), ell).size == 0


def test_member_confinement_size_and_digest(tmp_path):
    root = tmp_path/'root'
    atomic(root/'ok.json', {})
    record = dict(path='ok.json', sha256=sha(root/'ok.json'))
    assert adapter.member(root, record) == root/'ok.json'
    for changed in (dict(record, path='../outside'), dict(record, sha256='0'*64)):
        with pytest.raises(ValueError):
            adapter.member(root, changed)
    with pytest.raises(ValueError, match='size'):
        adapter.member(root, record, limit=1)


def test_load_schema_support_and_lineage_validation(tmp_path):
    identity, bindings = source_fixture(tmp_path/'source')
    root, binding = tmp_path/'source', bindings[0]
    events, p, _ = adapter.load_events(root, binding, 23, identity)
    target, _, lineage = adapter.load_events(root, binding, 24, identity, True, p)
    assert set(lineage[:, 0]) == {0, 1, 2}
    for column in (1, 2, 3, 4):
        broken = lineage.copy()
        broken[0, column] += 1
        with pytest.raises(ValueError, match='translation'):
            adapter.validate_lineage(target, broken, p)
    broken = lineage.copy()
    broken[-1, 1] = 0
    with pytest.raises(ValueError, match='sentinel'):
        adapter.validate_lineage(target, broken, p)
    bad = deepcopy(binding)
    bad['panel']['phase_quarters'] = 3
    with pytest.raises(ValueError, match='schema/grid'):
        adapter.load_events(root, bad, 23, identity)
    assert len(events) == 256


@pytest.mark.parametrize('failure', ['gap', 'rank', 'value', 'overlap', 'dtype', 'fields', 'payload'])
def test_invalid_events_fail_before_fitting(tmp_path, failure):
    root = tmp_path/'source'
    identity, bindings = source_fixture(root, panels=PANELS[:1])
    binding = bindings[0]
    records = binding['B23']
    path = root/records['events']['path']
    a = np.load(path)
    receipt_path = root/records['receipt']['path']
    receipt = read(receipt_path)
    if failure == 'gap':
        a[1, 7] += 1
    elif failure == 'rank':
        a[0, 4] = 17
    elif failure == 'value':
        a[0, 5] = 2
    elif failure == 'overlap':
        a[1, 0] = a[0, 0]
    elif failure == 'dtype':
        a = a.astype(np.float64)
    elif failure == 'fields':
        receipt['payload']['event_fields'] = []
    else:
        receipt['payload']['events'] += 1
    adapter.save_array(path, a)
    records['events']['sha256'] = sha(path)
    receipt['artifacts']['events.npy'] = sha(path)
    if failure != 'payload':
        receipt['payload_sha256'] = digest(receipt['payload'])
    atomic(receipt_path, receipt)
    records['receipt']['sha256'] = sha(receipt_path)
    with pytest.raises(ValueError):
        adapter.load_events(root, binding, 23, identity)


def test_prepare_never_opens_target_or_lineage_files(tmp_path, monkeypatch):
    root, folder = tmp_path/'source', tmp_path/'prepare'
    identity, bindings = source_fixture(root, panels=PANELS[:1])
    original_open = Path.open

    def bounded_open(path, *args, **kwargs):
        if 'B24-' in str(path) or path.name == 'event_lineage.npy':
            raise AssertionError(f'Unexpected preparation read: {path}')
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', bounded_open)
    payload = adapter.train_panel(root, bindings[0], identity, folder)
    assert payload['target_payload_reads'] == 0
    assert len(payload['models']) == 2
    assert payload['training_tokens'] == 256


def test_complete_prepare_boundary_including_manifest_closure(tmp_path, monkeypatch):
    root, output = tmp_path/'source', tmp_path/'prepare'
    source_fixture(root, panels=PANELS[:1])
    source_sha = sha(root/'manifest.json')
    original_open = Path.open

    def bounded_open(path, *args, **kwargs):
        if root in path.parents and ('B24-' in str(path) or path.name == 'event_lineage.npy'):
            pytest.fail(f'Target/lineage opened during prepare: {path}')
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', bounded_open)
    monkeypatch.setattr(adapter, 'registry', lambda: PANELS[:1])
    monkeypatch.setattr(cli, 'synthetic_gate', lambda p: dict(path=str(p), manifest_sha256=digest('fixture')))
    monkeypatch.setattr(cli, 'schedule', lambda f, jobs, *a: [f(job) for job in jobs])
    cli.main(['--stage', 'prepare', '--run-dir', str(output), '--b5-run', str(root),
              '--b5-manifest-sha256', source_sha, '--execute'])
    assert read(output/'summary.json')['target_payload_reads'] == 0
    assert check_manifest(output)['stage'] == 'prepare'


def test_conditioning_groups_include_full_past_context_not_the_answer():
    kinds = np.array([1, 1, 1, 2, 2, 2, 0, 1], dtype=np.int64)
    contexts = np.array([-1, -1, 0, 0, -1, 0, 0, -1], dtype=np.int64)
    actual = adapter.conditioning_groups(contexts, np.array([2], dtype=np.int64), kinds)
    np.testing.assert_array_equal(actual, [1, 1, 1, 0, 2, 2, 0, 0])


def test_source_evaluation_never_fits_and_retains_paired_accounting(tmp_path, monkeypatch):
    root, prepared, output = tmp_path/'source', tmp_path/'prepared', tmp_path/'evaluation'
    identity, bindings = source_fixture(root, panels=PANELS[:1])
    binding = bindings[0]
    cli.worker(task(root, prepared, binding, identity))
    before = sha(prepared/'checkpoint.json')
    monkeypatch.setattr(core, 'fit', lambda *a, **k: pytest.fail('No evaluation refit'))
    payload = adapter.evaluate_panel(root, binding, identity, prepared, output)
    assert sha(prepared/'checkpoint.json') == before
    assert payload['training_tokens'] == 256 and payload['target_tokens'] == 272
    assert len(payload['rows']) == 8
    for r in payload['rows']:
        assert len(r['arrangements']) == 31
        assert r['literal_max_error'] <= 1e-11
        assert r['original']['gain'] == pytest.approx(r['original']['smoothing_gain']+r['original']['context_gain'])
        cats = r['conditioning_categories']
        assert sum(c['n'] for c in cats) == r['original']['n']
        sums = np.sum([c['loss_sums'] for c in cats if c['n']], axis=0)
        np.testing.assert_allclose(sums, r['original']['loss_sums'], rtol=1e-12, atol=1e-9)
        losses = np.load(output/f'losses-{r["budget_bytes"]}.npy')
        groups = np.load(output/f'contexts-groups-{r["budget_bytes"]}.npy')
        assert losses.shape == (272, 4) and groups.shape == (272, 2)
        q = r['q']
        positions = np.arange(128, 272//q*q, q)
        assert adapter.reduce_losses(losses, positions, 272 % q) == r['original']
    rows = list(csv.DictReader(io.StringIO(cli.matrix_csv([payload]).decode())))
    assert len(rows) == 8 and rows[0]['training_tokens'] == '256'


def test_selected_context_is_prefix_causal():
    model = core.fit([0, 0, 1, 1]*64)
    compiled = core.compile_model(model)
    prefix = [0, 0, 1, 1]*35
    a = adapter.context_ids(core.tokens(prefix+[0]*32), compiled[3], compiled[4])
    b = adapter.context_ids(core.tokens(prefix+[71]*32), compiled[3], compiled[4])
    np.testing.assert_array_equal(a[:len(prefix)+1], b[:len(prefix)+1])


def test_empty_panels_are_retained_without_manufacturing_success(tmp_path):
    root = tmp_path/'source'
    identity, bindings = source_fixture(root, panels=PANELS[:1], n=0)
    prepared = tmp_path/'prepared'
    cli.worker(task(root, prepared, bindings[0], identity))
    payload = adapter.evaluate_panel(root, bindings[0], identity, prepared, tmp_path/'evaluation')
    assert payload['training_tokens'] == 0
    assert all(r['original']['n'] == 0 and r['original']['context_gain'] is None for r in payload['rows'])


def test_checkpoint_resume_tamper_and_interrupted_panel(tmp_path):
    root, folder = tmp_path/'source', tmp_path/'prepare'
    identity, bindings = source_fixture(root, panels=PANELS[:1])
    work = task(root, folder, bindings[0], identity)
    atomic(folder/'budget.json', dict(active_seconds=0))
    atomic(folder/'model-65536.json', b'interrupted stale output')
    cli.worker(work)
    before = sha(folder/'checkpoint.json')
    cli.worker(work)
    assert before == sha(folder/'checkpoint.json')
    atomic(folder/'model-65536.json', b'tampered')
    with pytest.raises(ValueError, match='digest'):
        cli.checkpoint(folder, work['identity'], bindings[0], 'prepare')


def test_worker_counts_preserve_models_and_scientific_payloads(tmp_path):
    root = tmp_path/'source'
    identity, bindings = source_fixture(root)
    for workers in (1, 2):
        run = tmp_path/f'w{workers}'
        run.mkdir()
        jobs = [task(root, run/b['key'], b, identity) for b in bindings]
        schedule(cli.worker, jobs, workers, cli.RunBudget(run, seconds=120, rss_limit=cli.RSS_LIMIT), 'fixture')
        output = tmp_path/f'e{workers}'
        output.mkdir()
        jobs = [task(root, output/b['key'], b, identity, 'evaluate', prepared=str(run/b['key']),
                     prepared_checkpoint_sha256=sha(run/b['key']/'checkpoint.json'),
                     prepared_identity=digest('prepare')) for b in bindings]
        schedule(cli.worker, jobs, workers, cli.RunBudget(output, seconds=120, rss_limit=cli.RSS_LIMIT), 'fixture')
    for b in bindings:
        a, z = [read(tmp_path/f'w{w}'/b['key']/'checkpoint.json') for w in (1, 2)]
        assert a['payload'] == z['payload']
        for name in ('model-65536.json', 'model-262144.json'):
            assert a['artifacts'][name] == z['artifacts'][name]
        a, z = [read(tmp_path/f'e{w}'/b['key']/'checkpoint.json') for w in (1, 2)]
        assert a['payload'] == z['payload']
        for name in ('losses-65536.npy', 'losses-262144.npy',
                     'contexts-groups-65536.npy', 'contexts-groups-262144.npy'):
            assert a['artifacts'][name] == z['artifacts'][name]


def test_both_stages_close_inventories_and_resume_unchanged(tmp_path, monkeypatch, capsys):
    root, prepared, output = tmp_path/'source', tmp_path/'prepare', tmp_path/'evaluate'
    source_fixture(root, panels=PANELS[:1])
    monkeypatch.setattr(adapter, 'registry', lambda: PANELS[:1])
    monkeypatch.setattr(cli, 'synthetic_gate', lambda p: dict(path=str(p), manifest_sha256=digest('fixture')))
    common = ['--workers', '1', '--b5-run', str(root), '--b5-manifest-sha256', sha(root/'manifest.json'), '--execute']
    cli.main(['--stage', 'prepare', '--run-dir', str(prepared), *common])
    first = sha(prepared/'manifest.json')
    assert check_manifest(prepared)['stage'] == 'prepare'
    assert 'Next PowerShell command: &' in capsys.readouterr().out
    cli.main(['--stage', 'prepare', '--run-dir', str(prepared), *common])
    assert sha(prepared/'manifest.json') == first
    cli.main(['--stage', 'evaluate', '--run-dir', str(output), '--prepared-run', str(prepared),
              '--prepared-manifest-sha256', first, *common])
    assert sha(prepared/'manifest.json') == first
    assert check_manifest(output)['stage'] == 'evaluate'
    assert read(output/'summary.json')['rows'] == 8
    assert read(output/'progress.json')['status'] == 'completed'
    with monkeypatch.context() as patch:
        patch.setattr(core, 'QS', (1,))
        with pytest.raises(ValueError, match='configuration/code changed: qs'):
            cli.freeze_identity('evaluate', root.resolve(), sha(root/'manifest.json'),
                                cli.synthetic_gate(cli.SYNTHETIC_RUN), prepared, first)
    altered = deepcopy(read(prepared/'identity.json'))
    altered['qs'] = [1]
    atomic(prepared/'identity.json', altered)
    with pytest.raises(ValueError, match='integrity'):
        cli.freeze_identity('evaluate', root.resolve(), sha(root/'manifest.json'),
                            cli.synthetic_gate(cli.SYNTHETIC_RUN), prepared, first)


def test_budget_suspend_clock_disk_ceiling_and_human_log(tmp_path, monkeypatch, capsys):
    active = [10.]
    monkeypatch.setattr(cli, 'active_seconds', lambda: active[0])
    budget = cli.RunBudget(tmp_path, previous=5, seconds=120, rss_limit=cli.RSS_LIMIT)
    active[0] = 12.
    assert budget.elapsed == 7
    budget.show('small fixture', 0, 1, 1, 0, True)
    assert 'RAM' in capsys.readouterr().out and read(tmp_path/'progress.json')['eta_seconds'] is None
    monkeypatch.setattr(cli, 'OUTPUT_LIMIT', 1)
    budget.last_disk = 0
    with pytest.raises(RuntimeError, match='Output ceiling'):
        budget.sample()
    budget.seconds = 1
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        budget.sample()


@pytest.mark.parametrize('extra', [[], ['--execute', '--workers', '5'],
    ['--execute', '--prepared-run', 'x'], ['--execute', '--prepared-manifest-sha256', 'x']])
def test_prepare_cli_rejects_missing_permission_and_target_configuration(tmp_path, extra):
    with pytest.raises(SystemExit):
        cli.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'never-created'), *extra])
    assert not (tmp_path/'never-created').exists()


def test_evaluate_requires_freeze_and_rejects_nested_output(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(['--stage', 'evaluate', '--run-dir', str(tmp_path/'no'), '--execute'])
    with pytest.raises(ValueError, match='non-nested'):
        cli.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'source'/'bad'),
                  '--b5-run', str(tmp_path/'source'), '--execute'])
    assert not (tmp_path/'source').exists()


def test_synthetic_capability_gate_rejects_an_unpinned_run(tmp_path):
    atomic(tmp_path/'manifest.json', {})
    with pytest.raises(ValueError, match='QA synthetic manifest differs'):
        cli.synthetic_gate(tmp_path)


def test_powershell_command_quotes_spaces_and_apostrophes():
    command = cli.command('evaluate', Path("D:/a b/c'd"), 4, 'source', 'A'*64, 'synthetic',
                          'prepared', 'B'*64)
    assert command.startswith('& ') and '\n' not in command
    assert "c''d'" in command and "'--prepared-manifest-sha256'" in command
