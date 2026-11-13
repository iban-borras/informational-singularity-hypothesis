from copy import deepcopy
import csv
import io
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_dependency_word_cartography as cli
import hsi_v2_b_dependency_grammar_source as b6
from v2.predictive_growth import dependency_word_cartography as cart
from v2.predictive_growth.runtime import atomic, canonical, check_manifest, digest, read, sha


def events(n=6):
    a = np.zeros((n, 9), dtype=np.int64)
    for i in range(n):
        a[i, :7] = i*10, i*10+6, i*8, i*8+4, 1, i % 2, 1
        a[i, 7:] = (0, 0) if i == 0 else (4, 4)
    return a


def lineage(a, kind=1, shift=None):
    b = np.column_stack((np.full(len(a), kind, np.int64), a[:, :4])).copy()
    if shift is not None:
        b[:, 1:] -= np.array(shift)
    if kind == 0:
        b[:, 1:] = -1
    return b


def literal_matches(train, target, ancestry, begin, end):
    coord, typed, hits = 0, 0, []
    for start in range(len(train)-(end-begin)+1):
        a = train[start:start+end-begin]
        if np.array_equal(a[:, :4], ancestry[begin:end, 1:]):
            coord += 1
            if np.array_equal(a[:, 4:6], target[begin:end, 4:6]):
                typed += 1
                hits.append(start)
    return coord, typed, hits[0] if len(hits) == 1 else -1


def test_compiled_matches_agree_with_literal_and_keep_ambiguity():
    train = events()
    target, parent = train.copy(), lineage(train)
    for start in range(4):
        for end in range(start+1, 7):
            actual = cart._matches(train, train[:, 0].copy(), parent, target, start, end)
            assert actual == literal_matches(train, target, parent, start, end)
    duplicate = np.repeat(train[:1], 2, axis=0)
    assert cart._matches(duplicate, duplicate[:, 0], parent, target, 0, 1) == (2, 2, -1)
    duplicate[1, 5] ^= 1
    assert cart._matches(duplicate, duplicate[:, 0], parent, target, 0, 1) == (2, 1, 0)


def test_exact_word_requires_order_coordinates_rank_and_value():
    train = events()
    target, parent = train.copy(), lineage(train)
    for column in (4, 5):
        altered = target.copy()
        altered[2, column] += 1
        assert cart._matches(train, train[:, 0], parent, altered, 1, 4) == (1, 0, -1)
    parent[[2, 3], 1:] = parent[[3, 2], 1:]
    assert cart._matches(train, train[:, 0], parent, target, 1, 4) == (0, 0, -1)


def test_diagnostics_distinguish_copy_region_grid_match_mixed_and_fallback():
    train = events(140)
    target, ancestry = train.copy(), lineage(train)
    ids, lengths = np.zeros(140, np.int64), np.array([2], np.int64)
    result = cart._diagnostics(train, target, ancestry, ids, lengths)
    assert result.shape == (12, len(cart.DIAGNOSTICS))
    assert np.all(result[:, cart.COL['partition']] == 2)
    assert np.all(result[:, cart.COL['word_typed_candidates']] == 1)
    assert result[0, cart.COL['unique_training_word_start']] == 126
    # A certified translation can miss this panel's extraction grid entirely.
    ancestry[:, 1:] += 1
    result = cart._diagnostics(train, target, ancestry, ids, lengths)
    assert np.all(result[:, cart.COL['region']] == 1)
    assert np.all(result[:, cart.COL['partition']] == 1)
    assert np.all(result[:, cart.COL['word_typed_candidates']] == 0)
    ancestry = lineage(train)
    ancestry[127, 0] = 2
    result = cart._diagnostics(train, target, ancestry, ids, lengths)
    assert result[0, cart.COL['partition']] == 0
    assert result[0, cart.COL['word_typed_candidates']] == -1
    result = cart._diagnostics(train, target, lineage(train), np.full(140, -1, np.int64), np.array([], np.int64))
    assert np.all(result[:, cart.COL['context_tokens']] == 0)
    assert np.all(result[:, cart.COL['word_typed_candidates']] == -1)
    assert np.all(result[:, cart.COL['partition']] == 1)


def test_first_frame_translation_and_unknown_are_not_fabricated():
    train = events(140)
    target = train.copy()
    shifts = np.array([2002, 2002, 1801, 1801])
    target[:, :4] += shifts
    parent = lineage(target, 2, shifts)
    result = cart._diagnostics(train, target, parent, np.zeros(140, np.int64), np.array([2], np.int64))
    assert np.all(result[:, 3] == 2) and np.all(result[:, 8] == 2)
    result = cart._diagnostics(train, target, lineage(target, 0), np.zeros(140, np.int64), np.array([2], np.int64))
    assert np.all(result[:, 3] == 0) and np.all(result[:, 4:8] == -1)


def test_support_union_hull_gap_oracle_and_disjoint_compiled_path():
    assert cart.coverage([(0, 8), (2, 4), (6, 10), (12, 15)]) == (13, 15, 2)
    assert cart.coverage([]) == (0, 0, 0)
    with pytest.raises(ValueError):
        cart.coverage([(2, 1)])
    a = events(140)
    d = cart._diagnostics(a, a, lineage(a), np.zeros(140, np.int64), np.array([3], np.int64))
    for r in d:
        i = r[0]
        assert tuple(r[10:13]) == cart.coverage(a[i-3:i+1, :2])
        assert tuple(r[13:16]) == cart.coverage(a[i-3:i+1, 2:4])


def test_saved_context_is_verified_before_answer_and_tamper_stops():
    core, source = cart.source.core, cart.source
    sequence = core.tokens([0, 0, 1, 1]*40)
    model = core.fit(sequence)
    goto, _, _, best = core.dense_recognizer(model['recognizer'])
    ids = source.context_ids(sequence, goto, best)
    a = events(len(sequence))
    kinds = np.ones(len(sequence), np.int64)
    lengths = np.array([len(c['word']) for c in model['contexts']], np.int64)
    groups = np.column_stack((ids, source.conditioning_groups(ids, lengths, kinds)))
    cart.diagnostics(a, a, lineage(a), sequence, model, groups)
    bad = groups.copy()
    bad[130, 0] = -1 if ids[130] >= 0 else 0
    with pytest.raises(ValueError, match='pre-answer'):
        cart.diagnostics(a, a, lineage(a), sequence, model, bad)
    bad = groups.copy()
    bad[130, 1] = 0
    with pytest.raises(ValueError, match='conditioning region'):
        cart.diagnostics(a, a, lineage(a), sequence, model, bad)
    prefix = sequence[:131].tolist()
    matches = [(len(c['word']), j) for j, c in enumerate(model['contexts'])
               if prefix[:-1][-len(c['word']):] == c['word']]
    assert ids[130] == (max(matches)[1] if matches else -1)


def test_group_conservation_signs_and_empty_rows():
    core = cart.source.core
    sequence = core.tokens([0, 0, 1, 1]*40)
    model = core.fit(sequence)
    goto, _, _, best = core.dense_recognizer(model['recognizer'])
    ids = cart.source.context_ids(sequence, goto, best)
    lengths = np.array([len(c['word']) for c in model['contexts']], np.int64)
    kinds = np.ones(len(sequence), np.int64)
    groups = np.column_stack((ids, cart.source.conditioning_groups(ids, lengths, kinds)))
    a = events(len(sequence))
    diag = cart.diagnostics(a, a, lineage(a), sequence, model, groups)
    losses = np.tile([2., 1., 1., 1.], (len(sequence), 1))
    losses[128::3, 3] = .5
    losses[129::3, 3] = 1.5
    rows = [dict(q=q, original=cart.source.reduce_losses(losses, cart.positions(len(sequence), q)))
            for q in (1, 4, 16, 64)]
    tables = cart.ledgers(model, losses, groups, diag, rows, dict(key='fixture'))
    row = tables['rows'][0]
    assert row['gain_positive'] + row['gain_negative'] + row['gain_zero'] == row['n']
    assert all(row[name] > 0 for name in ('gain_positive', 'gain_negative', 'gain_zero'))
    assert tables['rows'][-1]['n'] == 0 and tables['rows'][-1]['context_gain'] is None
    assert sum(r['n'] for r in tables['words'] if r['q'] == 1) == row['n']
    broken = deepcopy(row)
    broken['n'] += 1
    with pytest.raises(ValueError, match='answers'):
        cart.conservation([broken], row)
    broken = deepcopy(row)
    broken['loss_sum_MG'] += 1
    with pytest.raises(ValueError, match='losses'):
        cart.conservation([broken], row)


def test_empty_diagnostics_and_loss_means_remain_null():
    a = events(0)
    d = cart._diagnostics(a, a, lineage(a), np.array([], np.int64), np.array([], np.int64))
    assert d.shape == (0, 17)
    r = cart.totals(np.empty((0, 4)), np.array([], np.int64), d)
    assert r['n'] == 0 and r['context_gain'] is None and r['context_gain_sum'] == 0


def seal(root, stage, identity):
    atomic(root/'identity.json', identity)
    atomic(root/'manifest.json', dict(stage=stage, identity_sha256=digest(identity),
        artifacts={p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*')
                   if p.is_file() and p != root/'manifest.json'}))
    return sha(root/'manifest.json')


@pytest.fixture
def closed_runs(tmp_path, monkeypatch):
    from tests.test_dependency_grammar_source import source_fixture, PANELS
    root, pre, eva, red = [tmp_path/n for n in ('source', 'prepared', 'evaluated', 'readout')]
    parent, bindings = source_fixture(root, panels=PANELS, n=160)
    source_sha = sha(root/'manifest.json')
    pi = dict(stage='prepare', bindings=bindings, parent_identity=parent,
              source_manifest_sha256=source_sha, code={})
    for b in bindings:
        b6.worker(dict(root=str(root), folder=str(pre/'panels'/b['key']), binding=b,
            parent_identity=parent, stage='prepare', identity=digest(pi), seconds=120))
    pre_sha = seal(pre, 'prepare', pi)
    ei = dict(pi, stage='evaluate', prepared_manifest_sha256=pre_sha, prepared_identity_sha256=digest(pi))
    for b in bindings:
        b6.worker(dict(root=str(root), folder=str(eva/'panels'/b['key']), binding=b,
            parent_identity=parent, stage='evaluate', identity=digest(ei), seconds=120,
            prepared=str(pre/'panels'/b['key']), prepared_identity=digest(pi),
            prepared_checkpoint_sha256=sha(pre/'panels'/b['key']/'checkpoint.json')))
    eva_sha = seal(eva, 'evaluate', ei)
    stats = dict(all=dict(rows=16, scored=12),
        equal_budget_loss_and_context_panels=2, left_right_pairs=0,
        left_right_training_token_twins=0, left_right_target_token_twins=0,
        distinct_training_target_token_pairs=2, predictive_states_distinct=2)
    atomic(red/'statistics.json', stats)
    atomic(red/'model_states.json', [])
    atomic(red/'token_twins.json', [])
    atomic(red/'manifest.json', dict(prepared_manifest_sha256=pre_sha, evaluated_manifest_sha256=eva_sha,
        readout_code_sha256=sha(cli.REPO/'v2/predictive_growth/dependency_grammar_readout.py'),
        artifacts={name: sha(red/name) for name in ('statistics.json', 'model_states.json', 'token_twins.json')}))
    expected = dict(source=source_sha, prepared=pre_sha, evaluated=eva_sha, readout=sha(red/'manifest.json'))
    monkeypatch.setattr(cli, 'EXPECTED', expected)
    monkeypatch.setattr(cart.source, 'registry', lambda: PANELS)
    return dict(source=root, prepared=pre, evaluated=eva, readout=red)


def test_complete_synthetic_cli_workers_resume_and_input_immutability(tmp_path, closed_runs, capsys):
    common = ['--execute']
    for k, v in closed_runs.items():
        common += ['--'+k+'-run', str(v)]
    inputs_before = {str(p): sha(p) for root in closed_runs.values() for p in root.rglob('*') if p.is_file()}
    for workers in (1, 2):
        output = tmp_path/f'output{workers}'
        cli.main(['--run-dir', str(output), '--workers', str(workers), *common])
        assert check_manifest(output)['outcome'] == cart.OUTCOME
        assert read(output/'summary.json')['rows'] == 16
        assert read(output/'progress.json')['status'] == 'completed'
        digest_before = sha(output/'manifest.json')
        cli.main(['--run-dir', str(output), '--workers', str(workers), *common])
        assert sha(output/'manifest.json') == digest_before
    for name in ('words.csv', 'lengths.csv', 'ancestry.csv', 'rows.csv', 'redundancy.json',
                 'model_states.json', 'token_twins.json'):
        assert sha(tmp_path/'output1'/name) == sha(tmp_path/'output2'/name)
    for name in ('model_states.json', 'token_twins.json'):
        assert sha(tmp_path/'output1'/name) == sha(closed_runs['readout']/name)
    assert inputs_before == {str(p): sha(p) for root in closed_runs.values() for p in root.rglob('*') if p.is_file()}
    assert 'No panels repeated' in capsys.readouterr().out


def test_worker_interruption_resume_and_tamper(tmp_path, closed_runs):
    identity = cli.input_identity(closed_runs)
    b = identity['bindings'][0]
    suffix = 'panels/'+b['key']+'/checkpoint.json'
    folder = tmp_path/'panel'
    work = dict(identity=digest(identity), binding=b, folder=str(folder),
        source=str(closed_runs['source']), prepared=str(closed_runs['prepared']),
        evaluated=str(closed_runs['evaluated']), parent_identity=identity['parent_identity'],
        prepared_checkpoint=identity['prepared_artifacts'][suffix],
        evaluated_checkpoint=identity['evaluated_artifacts'][suffix], seconds=120)
    atomic(folder/'words.csv', b'interrupted data')
    atomic(folder/'old.partial', b'incomplete atomic write, retained')
    cart.panel(work)
    before = sha(folder/'checkpoint.json')
    cart.panel(work)
    assert sha(folder/'checkpoint.json') == before
    atomic(folder/'words.csv', b'tampered')
    with pytest.raises(ValueError, match='digest'):
        cart.checkpoint(folder, work['identity'], b)


def test_input_chain_tamper_and_confinement_stop(tmp_path, closed_runs):
    atomic(closed_runs['evaluated']/'identity.json', {})
    with pytest.raises(ValueError):
        cli.input_identity(closed_runs)
    with pytest.raises(ValueError, match='non-nested'):
        cli.main(['--run-dir', str(closed_runs['source']/'bad'),
                  '--source-run', str(closed_runs['source']), '--execute'])
    assert not (closed_runs['source']/'bad').exists()


@pytest.mark.parametrize('extra', [[], ['--execute', '--workers', '5']])
def test_cli_requires_explicit_execute_and_bounded_workers(tmp_path, extra):
    with pytest.raises(SystemExit):
        cli.main(['--run-dir', str(tmp_path/'no-output'), *extra])
    assert not (tmp_path/'no-output').exists()


def test_command_is_one_powershell_line_with_safe_quotes(tmp_path):
    import argparse
    args = argparse.Namespace(run_dir=tmp_path/"a b'c", workers=4,
        **{k+'_run': tmp_path/k for k in cli.EXPECTED})
    line = cli.command(args)
    assert line.startswith('& ') and '\n' not in line and "a b''c'" in line


def test_new_production_code_has_no_fit_score_or_source_constructor_calls():
    import ast
    forbidden = {'fit', 'learn_rules', 'train_panel', 'evaluate_panel', 'score',
                 'loss_trace', 'reference', 'arrange', 'SymbolicSource', 'build_source'}
    for module in (cart, cli):
        tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        calls = {n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
                 for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, (ast.Attribute, ast.Name))}
        assert not calls & forbidden
