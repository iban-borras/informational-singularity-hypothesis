from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_cross_scale_prediction as runner
from v2.predictive_growth import cross_scale as core
from v2.predictive_growth import cross_scale_source as adapter
from v2.predictive_growth import cross_scale_verify as independent
from v2.predictive_growth import cross_scale_readout as readout
from v2.predictive_growth import dependency_grammar_source as source
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth.runtime import atomic, canonical, digest, read, sha


def literal_pool(segments, lengths):
    result = []
    for k in lengths:
        counts = Counter()
        for a in segments:
            counts.update(tuple(int(v) for v in a[i-k:i+1]) for i in range(k, len(a)))
        contexts = sorted({w[:-1] for w in counts})
        for c in contexts:
            following = [[a, counts[c+(a,)]] for a in range(72) if counts[c+(a,)]]
            if sum(n for _, n in following) >= 4:
                result.append(dict(word=list(c), mass=sum(n for _, n in following), following=following))
    return result


def test_segmented_counts_literal_no_seams_and_threshold_after_pool():
    segments = [np.array([0, 1, 0, 1, 0, 1], np.uint8)]*2+[np.array([], np.uint8), np.array([71], np.uint8)]
    state, pool, bases = core.segmented_counts(segments, (2, 3))
    assert [{k: c[k] for k in ('word', 'mass', 'following')} for c in pool] == literal_pool(segments, (2, 3))
    context = next(c for c in pool if c['word'] == [0, 1])
    assert context['mass'] == 4 and context['segment_mass'] == [2, 2, 0, 0]
    assert state['transitions'][1][71] == 0
    assert sum(sum(row) for row in state['transitions']) == 10
    assert sum(state['unigram']) == 13


@pytest.mark.parametrize('name', memory.MODELS)
def test_single_segment_fit_is_unchanged_b6b(name):
    a = np.tile([0, 1, 1, 0, 0, 1], 40)
    base, pool, _ = core.segmented_counts([a])
    reference = memory.candidates(a)
    for budget in (65536, 262144):
        state, ledger = core.fit(base, pool, name, budget)
        previous, old_ledger = memory.fit(a, reference, name, budget)
        assert canonical(state) == canonical(previous)
        assert ledger == old_ledger and len(canonical(state)) <= budget


def test_boundary_map_and_same_support_different_scale_label():
    ell = 64
    lengths = [15, 16, 31, 32, 63, 64, 127, 128, 255, 256]
    a = np.zeros((len(lengths), 9), np.int64)
    a[:, 3], a[:, 4] = lengths, 1
    assert (source.event_tokens(a, ell)//2).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    a[:, 4] = 32
    assert np.all(source.event_tokens(a, ell) >= 60)
    assert source.event_tokens(a[:1], ell)[0] != source.event_tokens(a[:1], ell//4)[0]


def fixture_model():
    train = np.tile([0, 1, 1, 0, 0, 1], 50)
    base, pool, _ = core.segmented_counts([train[:150], train[150:]])
    return core.fit(base, pool, 'S32', 65536)[0], train


def test_all_channels_match_independent_reverse_suffix_and_causality():
    state, a = fixture_model()
    actual, used = core.trace(core.compile_state(state), a)
    expected, expected_used = independent.trace(state, a)
    assert np.max(np.abs(actual-expected)) < 1e-11
    assert np.array_equal(used, expected_used)
    literal, literal_used = memory.literal_trace(state, a.tolist())
    assert np.max(np.abs(actual[:, 0]-literal)) < 1e-11
    assert np.array_equal(used, literal_used)
    changed = a.copy()
    changed[200:] ^= 1
    later, _ = core.trace(core.compile_state(state), changed)
    assert np.array_equal(actual[:200], later[:200])
    before = digest(state)
    core.trace(core.compile_state(state), changed)
    assert digest(state) == before


def test_qa_mass_is_source_specific_and_normalized():
    state, _ = fixture_model()
    compiled, qa, _ = core.compile_state(state)
    table = np.asarray(state['transitions'])
    for i, c in enumerate(state['contexts']):
        mass, last = sum(c['counts']), c['word'][-1]
        expected = (mass*table[last]/sum(table[last])+8*compiled[1][last])/(mass+8)
        assert np.allclose(qa[i], expected, rtol=0, atol=1e-15)
        assert abs(sum(qa[i])-1) < 1e-12 and np.min(qa[i]) > 0


def test_exact_copy_includes_history_answer_coordinates_types_and_scale_tokens():
    tokens = np.tile([0, 1], 80)
    a = adapter.synthetic_support(tokens)
    ancestry = np.column_stack((np.ones(len(a), np.int64), a[:, :4]))
    used = np.full(len(a), 4, np.int16)
    region, part, hits = core.copy_diagnostics([(a, tokens)], a, tokens, ancestry, used)
    assert np.all(part[128:] == 2) and np.all(hits[128:] == 1)
    expected = independent.copy_partition([(a, tokens)], a, tokens, ancestry, used)
    assert all(np.array_equal(x, y) for x, y in zip((region, part, hits), expected))
    relabelled = tokens+2
    _, unmatched, _ = core.copy_diagnostics([(a, relabelled)], a, tokens, ancestry, used)
    assert np.all(unmatched[128:] == 1)
    ancestry[130, 0] = 0
    _, unknown, _ = core.copy_diagnostics([(a, tokens)], a, tokens, ancestry, used)
    assert np.all(unknown[130:135] == 0)
    assert unknown[135] == 2


@pytest.mark.parametrize('n', [0, 100, 160, 1500])
def test_complete_reductions_copy_conservation_and_empty_support(n):
    state, _ = fixture_model()
    tokens = np.resize(np.array([0, 0, 1, 1], np.uint8), n)
    supports = adapter.synthetic_support(tokens)
    ancestry = np.column_stack((np.ones(n, np.int64), supports[:, :4]))
    common = dict(source_scale=20, target_scale=26, instrument='matrix', model='S32',
                  budget_bytes=65536, horizon=16, phase_quarters=0, ownership='left')
    rows = adapter.score_configuration(state, core.compile_state(state), state, tokens,
        supports, ancestry, [(supports, tokens)], common)
    assert independent.check_rows(rows, state, state, tokens, supports, ancestry, [(supports, tokens)])[0] == 4
    for row in rows:
        assert row['E'] == (0 if row['n'] else None)
        assert row['sparse_support'] == (row['n'] < 1024)
        assert row['n'] == sum(p['n'] for p in row['diagnostics']['copy'])
        if row['n']:
            local_gain = (row['local_f1_sum']-row['local_family_sum'])/row['n']
            assert abs(row['E']-(-row['G']+row['D']+local_gain)) < 1e-12
        else:
            assert row['loss_mean'] is None


def test_resealed_wrong_loss_or_copy_is_rejected():
    state, tokens = fixture_model()
    supports = adapter.synthetic_support(tokens)
    ancestry = np.column_stack((np.ones(len(tokens), np.int64), supports[:, :4]))
    rows = adapter.score_configuration(state, core.compile_state(state), state, tokens,
        supports, ancestry, [(supports, tokens)], {})
    rows[0]['prediction_sum'] += 1
    with pytest.raises(ValueError, match='loss sum differs'):
        independent.check_rows(rows, state, state, tokens, supports, ancestry, [(supports, tokens)])
    rows[0]['prediction_sum'] -= 1
    rows[0]['diagnostics']['copy'][5]['n'] += 1
    with pytest.raises(ValueError, match='Diagnostic count differs'):
        independent.check_rows(rows, state, state, tokens, supports, ancestry, [(supports, tokens)])


def test_fitted_segment_ledger_is_independently_replayed(tmp_path):
    segments = [np.tile([0, 1, 1, 0, 1], 30), np.array([], np.uint8), np.tile([0, 0, 1], 25)]
    adapter.fit_bundle(tmp_path, segments, (20, 22, 24))
    assert independent.verify_fit(tmp_path) == 225
    path = tmp_path/'F2-65536-contributions.json'
    wrong = read(path)
    wrong[0]['segment_mass'][0] += 1
    atomic(path, wrong)
    with pytest.raises(ValueError, match='contribution ledger differs'):
        independent.verify_fit(tmp_path)


def test_synthetic_namespaces_and_directional_activity_without_hsi():
    train = {e: core.synthetic('shared', 1, e, 'training', 4096) for e in (20, 22, 24)}
    assert not np.array_equal(train[20], train[22])
    assert not np.array_equal(train[20], core.synthetic('shared', 1, 20, 'evaluation', 4096))
    base, pool, _ = core.segmented_counts(list(train.values()), lengths=(4,))
    state, _ = core.fit(base, pool, 'F4', 65536)
    target = core.synthetic('shared', 1, 26, 'evaluation', 4096)
    losses, _ = core.trace(core.compile_state(state), target)
    assert np.mean(losses[128:, 2]-losses[128:, 0]) >= .05
    target = core.synthetic('specific', 1, 26, 'evaluation', 4096)
    lower = [core.synthetic('specific', 1, e, 'training', 4096) for e in (20, 22, 24)]
    base, pool, _ = core.segmented_counts(lower, lengths=(4,))
    state, _ = core.fit(base, pool, 'F4', 65536)
    local = core.synthetic('specific', 1, 26, 'training', 4096)
    lb, lp, _ = core.segmented_counts([local], lengths=(4,))
    local_state, _ = core.fit(lb, lp, 'F4', 65536)
    transferred, _ = core.trace(core.compile_state(state), target)
    diagonal, _ = core.trace(core.compile_state(local_state), target)
    assert np.mean(transferred[128:, 0]-diagonal[128:, 0]) >= .05
    assert np.array_equal(core.synthetic('copy', 1, 20, 'training'), core.synthetic('copy', 1, 26, 'evaluation'))


def test_synthetic_identity_has_no_hsi_reads(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('HSI input read')
    monkeypatch.setattr(runner, 'inventory', forbidden)
    monkeypatch.setattr(source, 'parent', forbidden)
    ident = runner.identity_for(Namespace(stage='synthetic'))
    assert len(ident['keys']) == 32 and ident['snapshot_reads'] == 0


def test_full_task_direction_and_row_domain():
    slots = core.slots()
    matrix = len(slots)*9*9*9*2*4
    shared = len(slots)*8*2*9*4
    assert matrix == 93312 and shared == 9216
    assert core.panel(slots[0], 20) == 'e20-p0-left-h16'
    assert core.panel(slots[0], 26) != core.panel(slots[0], 20)


def fit_in_process(folder):
    adapter.fit_bundle(folder, [np.tile([0, 1, 0, 0, 1, 1], 20)], (20,))
    return True


def test_worker_equivalence_and_recursive_resume(tmp_path):
    first, second = tmp_path/'one', tmp_path/'two'
    fit_in_process(first)
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert pool.submit(fit_in_process, second).result(timeout=180)
    assert {p.name: sha(p) for p in first.iterdir()} == {p.name: sha(p) for p in second.iterdir()}
    # Receipt includes nested files; telemetry is not a model.
    nested = first/'child'
    nested.mkdir()
    atomic(nested/'test.json', dict(ok=True))
    files = [p for p in first.rglob('*') if p.is_file()]
    payload = dict(rows=0)
    atomic(first/'checkpoint.json', dict(identity_sha256='A'*64, key='fixture', stage='prepare',
        payload=payload, payload_sha256=digest(payload), artifacts={p.relative_to(first).as_posix(): sha(p) for p in files}))
    before = (first/'checkpoint.json').read_bytes()
    assert adapter.checkpoint(first, 'A'*64, 'fixture', 'prepare')['payload'] == payload
    assert (first/'checkpoint.json').read_bytes() == before
    atomic(nested/'test.json', dict(ok=False))
    with pytest.raises(ValueError, match='member differs'):
        adapter.checkpoint(first, 'A'*64, 'fixture', 'prepare')


def test_dual_aggregation_keeps_h_budget_q_and_family_separate():
    template = dict(instrument='matrix', source_scale=20, target_scale=26, model='F4', budget_bytes=65536,
        horizon=16, phase_quarters=0, ownership='left', q=1, sparse_support=False, sparse_training=False,
        numerical_mean_tolerance=1e-12, context_answers=100, n=100,
        loss_mean=1., A=1., G=1., K=1., E=1., D=1.)
    template.update({m+'_tolerance': 1e-12 for m in ('loss_mean', 'A', 'G', 'K', 'E', 'D')})
    other = dict(template, ownership='right', n=1000, context_answers=500,
                 loss_mean=-.2, A=-.2, G=-.2, K=-.2, E=-.2, D=-.2)
    aggregates, macros = readout.aggregate([template, other])
    whole = next(r for r in aggregates if r['population'] == 'all')
    assert whole['G_equal_panel'] > 0 and whole['G_answer_weighted'] < 0
    assert len(macros) == 4


def test_evaluation_does_not_call_any_fit(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('fit called in score')
    state, a = fixture_model()
    monkeypatch.setattr(core, 'fit', forbidden)
    monkeypatch.setattr(memory, 'fit', forbidden)
    supports = adapter.synthetic_support(a)
    ancestry = np.column_stack((np.ones(len(a), np.int64), supports[:, :4]))
    rows = adapter.score_configuration(state, core.compile_state(state), state, a, supports, ancestry, [(supports, a)], {})
    assert len(rows) == 4


def saved_event_fixture(root):
    slot, binding_rows = core.slots()[0], []
    identity = dict(source_run=str(root/'B5'), parent_identity='F'*64,
        b6_prepared_run=str(root/'B6'), b6b_prepared_run=str(root/'B6b_train'),
        b6b_evaluated_run=str(root/'B6b_test'), prepared_run=str(root/'new_prepare'))
    for exponent in core.SCALES:
        key = core.panel(slot, exponent)
        n = 159 if exponent == 36 else 165
        tokens = np.resize(np.array([0, 1, 1, 0, 0, 1], np.uint8), n)
        events = adapter.synthetic_support(tokens)
        binding = dict(key=key, panel=dict(slot, ell=1 << exponent))
        for depth in (23, 24):
            folder = root/'B5'/f'B{depth}-{key}'
            folder.mkdir(parents=True)
            source.save_array(folder/'events.npy', events)
            ancestry = np.column_stack((np.ones(n, np.int64), events[:, :4]))
            source.save_array(folder/'event_lineage.npy', ancestry)
            payload = dict(depth=depth, key=f'B{depth}-{key}', **binding['panel'],
                events=n, source_chars=n, source_bits=n, event_fields=source.EVENT_FIELDS,
                lineage_fields=source.LINEAGE_FIELDS)
            atomic(folder/'receipt.json', dict(identity=identity['parent_identity'], payload=payload,
                payload_sha256=digest(payload), artifacts={name: sha(folder/name) for name in ('events.npy', 'event_lineage.npy')}))
            binding['B'+str(depth)] = {name: dict(path=(folder/file).relative_to(root/'B5').as_posix(), sha256=sha(folder/file))
                for name, file in (('events', 'events.npy'), ('lineage', 'event_lineage.npy'), ('receipt', 'receipt.json'))}
        binding_rows.append(binding)
        source.save_array(root/'B6b_train/panels'/key/'train.npy', tokens)
        source.save_array(root/'B6b_test/panels'/key/'target.npy', tokens)
        atomic(root/'B6/panels'/key/'checkpoint.json', dict(payload=dict(source_chars=n, source_bits=n)))
        base, pool, _ = core.segmented_counts([tokens])
        for budget in (65536, 262144):
            losses = []
            for name in core.STATES:
                state, _ = core.fit(base, pool, 'S32' if name == 'MG' else name, budget)
                atomic(root/'B6b_train/panels'/key/f'{name}-{budget}.json', state)
                trace, _ = core.trace(core.compile_state(state), tokens)
                if name == 'MG':
                    source.save_array(root/'B6b_test/panels'/key/f'baselines-{budget}.npy', trace[:, [1, 2, 0, 3]])
                else:
                    losses.append(trace[:, 0])
            source.save_array(root/'B6b_test/panels'/key/f'losses-{budget}.npy', np.column_stack(losses))
    identity['bindings'] = binding_rows
    return identity, slot


def test_saved_event_prepare_matrix_shared_diagonal_and_resume(tmp_path, monkeypatch):
    identity, slot = saved_event_fixture(tmp_path)
    prepared = tmp_path/'new_prepare/panels'/core.slot_key(slot)
    prepared.mkdir(parents=True)
    # This fixture traverses the real adapters; only its source is tiny and synthetic.
    payload = adapter.prepare_slot(prepared, dict(inputs=identity, slot=slot), lambda: None)
    assert payload['target_payload_reads'] == 0
    assert independent.verify_fit(prepared) == 3*165
    assert read(prepared/'overlap.json')['multiplicity_counts'] == {'1': 0, '2': 0, '3': 165}
    monkeypatch.setattr(core, 'slots', lambda: [slot])
    costs = readout.portfolios(identity)
    assert len(costs) == 32
    for record in costs:
        scales = core.SCALES if record['domain'] == 'all-nine' else core.SCALES[3:]
        assert record['independent_state_count'] == len(scales)
        assert record['shared_predictive_bytes'] == len(canonical(read(prepared/f'{record["model"]}-{record["budget_bytes"]}.json')))
        expected = sum(len(canonical(read(adapter.model_path(identity['b6b_prepared_run'],
            core.panel(slot, e), record['model'], record['budget_bytes'])))) for e in scales)
        assert record['independent_predictive_bytes'] == expected
    for origin, expected_count in ((20, 648), ('shared', 576)):
        folder = tmp_path/('matrix' if origin == 20 else 'shared')
        task = dict(inputs=identity, slot=slot, origin=origin, stage='evaluate',
                    key=str(origin), folder=str(folder), seconds=600, identity='A'*64)
        assert adapter.worker(task) == str(origin)
        rows = list(adapter.lines(folder/'rows.jsonl'))
        assert len(rows) == expected_count
        for start in range(0, len(rows), 4):
            subset = rows[start:start+4]
            row = subset[0]
            f, name, budget = row['target_scale'], row['model'], row['budget_bytes']
            state_path = prepared if origin == 'shared' else Path(identity['b6b_prepared_run'])/'panels'/core.panel(slot, origin)
            local_path = Path(identity['b6b_prepared_run'])/'panels'/core.panel(slot, f)
            state, local = read(state_path/f'{name}-{budget}.json'), read(local_path/f'{name}-{budget}.json')
            target, ancestry = independent.load_events(identity, core.panel(slot, f), 24)
            tokens = np.load(Path(identity['b6b_evaluated_run'])/'panels'/core.panel(slot, f)/'target.npy')
            training = []
            for e in core.FIT_SCALES if origin == 'shared' else (origin,):
                a, _ = independent.load_events(identity, core.panel(slot, e), 23)
                x = np.load(Path(identity['b6b_prepared_run'])/'panels'/core.panel(slot, e)/'train.npy')
                training.append((a, x))
            assert independent.check_rows(subset, state, local, tokens, target, ancestry, training)[0] == 4
        receipt = (folder/'checkpoint.json').read_bytes()
        assert adapter.worker(task) == str(origin)
        assert (folder/'checkpoint.json').read_bytes() == receipt
    # A real diagonal defect stops; it is not repaired by changing a model.
    corrupted = Path(identity['b6b_evaluated_run'])/'panels'/core.panel(slot, 20)/'losses-65536.npy'
    a = np.load(corrupted)
    a[130, 0] += 1
    source.save_array(corrupted, a)
    other = dict(task, origin=20, key='bad-diagonal', folder=str(tmp_path/'bad'))
    with pytest.raises(AssertionError, match='diagonal replay differs'):
        adapter.worker(other)


@pytest.mark.parametrize('family', ['shared', 'specific', 'drift', 'copy'])
def test_independent_synthetic_construction(family):
    for e in (20, 22, 24, 26):
        for split in ('training', 'evaluation'):
            assert np.array_equal(core.synthetic(family, 2, e, split, 256),
                independent.synthetic_reference(family, 2, e, split, 256))


def test_separate_scored_positions_and_per_contrast_rounding_bounds():
    totals = [1000., 1100., 1300., 1600., 1200., 1700., 1800.]
    r = core.contrasts(totals, 100)
    assert r['E_tolerance'] != r['K_tolerance']
    assert r['numerical_mean_tolerance'] == r['E_tolerance']
    assert r['E'] == -r['G']+r['D']+(totals[5]-totals[6])/100
