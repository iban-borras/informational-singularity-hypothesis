import ast
from itertools import product
import inspect
import json
import time

import numpy as np
import pytest

import hsi_v2_b_dependency_grammar as cli
from v2.predictive_growth import dependency_grammar as core
from v2.predictive_growth import dependency_grammar_bench as bench
from v2.predictive_growth import dependency_grammar_oracle as oracle
from v2.predictive_growth.runtime import atomic, check_manifest, digest, schedule, sha


@pytest.mark.parametrize('word', [[0]*33, [0, 1]*40, [0, 0, 1]*30, list(range(16))*8, []])
def test_pair_rule_ties_and_overlap_against_literal(word):
    assert core.learn_rules(word)[0] == oracle.learn_rules(word)


def test_context_counts_against_independent_slice_counter():
    word = [0, 2, 2, 2, 4, 1, 2, 2, 2, 5]*40
    model = core.fit(word)
    assert model['contexts']
    for c in model['contexts']:
        assert c['counts'] == oracle.continuation_counts(word, c['word'])
    assert len(core.canonical(model)) <= 65536


def test_planted_long_context_adds_information_beyond_the_neighbor():
    case = dict(family='long-context', seed=1, length=2048, resources=False)
    model = core.compile_model(core.fit(bench.sequence(case, 'training')))
    target = bench.sequence(case, 'target')
    assert core.score(target, model, 1)['gain'] >= .04
    assert core.score(target, model, 4)['gain'] >= .02


def test_short_exhaustive_suffixes_and_every_token_probabilities():
    model = core.fit([0, 1, 1, 0, 1, 0]*40)
    native = core.compile_model(model)
    qa = core.compile_ablation(model)
    for n in range(8):
        for word in product(range(2), repeat=n):
            actual = core.loss_trace(word, native, qa)
            expected = np.array(oracle.losses(model, word, ablation=True)).reshape(-1, 4)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    for prefix in ([0, 1], [0]*9, [3, 7, 71], []):
        for probabilities in oracle.probabilities(model, prefix, ablation=True):
            assert min(probabilities) > 0
            assert sum(probabilities) == pytest.approx(1., abs=1e-12)


def test_future_replacement_and_current_answer_do_not_construct_context():
    model = core.fit([0]+[2]*7+[4]+([1]+[2]*7+[5]+[0]+[2]*7+[4])*30)
    compiled = core.compile_model(model)
    qa = core.compile_ablation(model)
    prefix = [0]+[2]*7
    state_before = core.canonical(model)
    for answer in range(8):
        losses = core.loss_trace(prefix+[answer]+[71]*20, compiled, qa)
        expected = oracle.probabilities(model, prefix, ablation=True)
        np.testing.assert_allclose(losses[len(prefix)], [-np.log2(q[answer]) for q in expected], atol=1e-12)
    assert core.canonical(model) == state_before
    a = core.loss_trace(prefix+[3]*64, compiled, qa)
    b = core.loss_trace(prefix+[7]*64, compiled, qa)
    np.testing.assert_array_equal(a[:len(prefix)], b[:len(prefix)])


@pytest.mark.parametrize('q', core.QS)
def test_stratum_inventory_tail_and_boundary_scoring(q):
    sequence = list(range(32))*600+[1, 3, 7]
    model = core.compile_model(core.fit(sequence[:1024]))
    before = core.score(sequence, model, q)
    assert before['n'] == len([i for i in range(q, len(sequence)//q*q, q) if i >= 128])
    for seed in (1, 2, 31):
        changed = core.arrange(sequence, q, 'inventory', seed)
        oracle.check_inventory(sequence, changed, q)
        assert core.score(changed, model, q)['n'] == before['n']


def test_empty_and_immobile_are_not_a_positive_result():
    compiled = core.compile_model(core.fit([]))
    assert core.score([], compiled, 1)['gain'] is None
    assert core.score([0]*128, compiled, 64)['n'] == 0
    row = core.reference([0]*1024, compiled, 64, 'constant', (1, 2))
    assert not row['movable'] and row['distinct_arrangements'] == 1


def test_model_replay_budget_corruption_and_invalid_tokens():
    model = core.fit([0, 1, 2, 3]*100)
    replay = json.loads(core.canonical(model))
    np.testing.assert_array_equal(core.loss_trace([0, 1]*100, core.compile_model(model)),
                                  core.loss_trace([0, 1]*100, core.compile_model(replay)))
    replay['recognizer'][0]['best'] = 0
    with pytest.raises(ValueError, match='Recognizer'):
        core.compile_model(replay)
    for bad in ([72], [-1], [1.5], [[0, 1]]):
        with pytest.raises(ValueError):
            core.fit(bad)
    with pytest.raises(ValueError, match='budget'):
        core.fit([0, 1], 4096)


def test_oracle_imports_no_executor_or_scientific_packages():
    tree = ast.parse(inspect.getsource(oracle))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in ('collections', 'math')
        assert not isinstance(node, ast.Import)


def test_registry_and_no_hsi_cli(tmp_path):
    assert len(bench.registry()) == 26
    assert len([c for c in bench.registry() if c['resources']]) == 3
    for args in (['--stage', 'source'], ['--stage', 'synthetic']):
        with pytest.raises(SystemExit):
            cli.main([*args, '--run-dir', str(tmp_path/'not-created')])
    assert not (tmp_path/'not-created').exists()


@pytest.mark.parametrize('family', bench.FAMILIES)
def test_training_and_target_fixture_streams_are_distinct(family):
    case = dict(family=family, seed=1, length=8192, resources=False)
    assert bench.sequence(case, 'training') != bench.sequence(case, 'target')


def test_atomic_case_resume_and_corruption(tmp_path):
    task = dict(path=str(tmp_path/'case.json'), identity='test-only', seconds=60,
                case=dict(family='constant', seed=1, length=256, resources=False))
    row = cli.worker(task)
    assert cli.worker(task) == row
    row['payload']['hsi_payload_reads'] = 1
    atomic(tmp_path/'case.json', row)
    with pytest.raises(ValueError, match='corrupt'):
        cli.worker(task)


def test_worker_counts_do_not_change_scientific_payload(tmp_path):
    hashes = []
    for workers in (1, 2):
        run = tmp_path/str(workers)
        run.mkdir()
        tasks = [dict(path=str(run/f'{i}.json'), identity='equivalence', seconds=90,
                      case=dict(family='constant', seed=1, length=256+i, resources=False)) for i in range(2)]
        rows = schedule(cli.worker, tasks, workers, cli.SyntheticBudget(run, seconds=120), 'equivalence')
        hashes.append(sorted(digest(r['payload']) for r in rows))
    assert hashes[0] == hashes[1]


def test_resource_stop_and_human_progress(tmp_path, capsys):
    clock = cli.SyntheticBudget(tmp_path, rss_limit=1)
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        clock.sample()
    clock = cli.SyntheticBudget(tmp_path)
    clock.show('synthetic', 0, 26, 2, time.monotonic(), True)
    assert 'heterogeneous' in capsys.readouterr().out
    assert json.loads((tmp_path/'progress.json').read_text())['eta_seconds'] is None


def test_capability_failure_is_explicit_not_an_exception():
    result = bench.capability_matrix([])
    assert not result['passed'] and len(result['checks']) == 12
    assert result['no_hsi_execution_authorized']


def test_final_inventory_progress_and_completed_resume(tmp_path, monkeypatch):
    case = dict(family='constant', seed=1, length=256, resources=False)
    monkeypatch.setattr(bench, 'registry', lambda: [case])
    cli.execute(tmp_path, 1)
    manifest = check_manifest(tmp_path)
    assert manifest['outcome'] == 'synthetic-dependency-grammar-capability-not-established'
    assert json.loads((tmp_path/'progress.json').read_text())['status'] == 'completed'
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    cli.execute(tmp_path, 1)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_qa_normalization_algebra_unseen_transitions_and_retained_bytes():
    model = core.fit([0, 1, 1, 0, 1, 0]*40)
    frozen = core.canonical(model)
    compiled, qa = core.compile_model(model), core.compile_ablation(model)
    assert len(qa) > 0 and core.canonical(model) == frozen
    assert np.all(qa > 0)
    np.testing.assert_allclose(qa.sum(axis=1), 1., atol=1e-12, rtol=0)
    for i, context in enumerate(model['contexts']):
        counts = np.array(context['counts'])
        row = np.array(model['transitions'][context['word'][-1]])
        expected = (counts-counts.sum()*row/row.sum())/(counts.sum()+8)
        np.testing.assert_allclose(compiled[2][i]-qa[i], expected, atol=1e-15, rtol=0)
        np.testing.assert_allclose(compiled[2][i][row == 0], qa[i][row == 0], atol=1e-15, rtol=0)
    assert qa.nbytes == len(model['contexts'])*72*8


def test_constant_qa_equals_grammar_and_does_not_invent_context_gain():
    model = core.fit([0]*512)
    compiled, qa = core.compile_model(model), core.compile_ablation(model)
    np.testing.assert_allclose(qa, compiled[2], atol=1e-15, rtol=0)
    for q in core.QS:
        result = core.score([0]*512, compiled, q, qa)
        assert abs(result['context_gain']) < 1e-12
        assert result['smoothing_gain'] == pytest.approx(result['gain'], abs=1e-12)


def test_qa_start_no_match_empty_and_invalid_continuation_counts():
    model = core.fit([0, 1]*100)
    compiled, qa = core.compile_model(model), core.compile_ablation(model)
    trace = core.loss_trace([71, 71], compiled, qa)
    assert trace[0, 3] == trace[0, 1]
    assert trace[1, 3] == trace[1, 1]
    empty = core.score([], compiled, 1, qa)
    assert empty['losses'] is None and empty['context_gain'] is None and empty['smoothing_gain'] is None
    assert core.loss_trace([], compiled, qa).shape == (0, 4)
    model['contexts'][0]['counts'] = [0]*72
    with pytest.raises(ValueError, match='Context counts'):
        core.compile_ablation(model)


@pytest.mark.parametrize('q', core.QS)
def test_qa_preserves_original_channels_and_accounts_for_all_arrangements(q):
    case = dict(family='long-context', seed=2, length=1024, resources=False)
    model = core.fit(bench.sequence(case, 'training'))
    compiled, qa = core.compile_model(model), core.compile_ablation(model)
    target = bench.sequence(case, 'target')
    np.testing.assert_allclose(core.loss_trace(target, compiled, qa)[:, :3],
                               core.loss_trace(target, compiled), atol=1e-12, rtol=0)
    result = core.reference(target, compiled, q, 'qa-test', (1, 2, 31), qa)
    for row in [result['original'], *result['arrangements']]:
        assert row['gain'] == pytest.approx(row['smoothing_gain']+row['context_gain'], abs=1e-12)
        assert row['smoothing_gain'] == row['losses'][1]-row['losses'][3]
        assert row['context_gain'] == row['losses'][3]-row['losses'][2]
        np.testing.assert_allclose(np.array(row['loss_sums'])/row['n'], row['losses'], atol=1e-12)
    for name in ('smoothing_gain', 'context_gain'):
        values = [r[name] for r in result['arrangements']]
        assert result[f'reference_{name}_min'] == min(values)
        assert result[f'reference_{name}_median'] == np.median(values)
        assert result[f'reference_{name}_max'] == max(values)


def test_qa_legacy_reconciliation_rejects_changed_results():
    case = dict(family='constant', seed=1, length=256, resources=False)
    previous = bench.execute_case(case)
    current = bench.execute_case(case, ablation=True)
    assert bench.compare_legacy(current, previous)['maximum_per_token_error'] < 1e-11
    current['rows'][0]['original']['gain'] += .1
    with pytest.raises(AssertionError, match='Legacy per-token'):
        bench.compare_legacy(current, previous)


def test_qa_cli_baseline_reconciliation_and_new_output_columns(tmp_path, monkeypatch):
    case = dict(family='constant', seed=1, length=256, resources=False)
    monkeypatch.setattr(bench, 'registry', lambda: [case])
    baseline, run = tmp_path/'old', tmp_path/'new'
    baseline.mkdir()
    atomic(baseline/'identity.json', dict(stage='synthetic', cases=[case]))
    payload = bench.execute_case(case)
    atomic(baseline/'jobs/000.json', dict(payload=payload))
    atomic(baseline/'manifest.json', dict(stage='synthetic', artifacts={
        p.relative_to(baseline).as_posix(): sha(p) for p in baseline.rglob('*') if p.is_file()}))
    original = {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob('*') if p.is_file()}
    run.mkdir()
    cli.execute(run, 1, baseline, sha(baseline/'manifest.json'))
    summary = json.loads((run/'summary.json').read_text())
    assert summary['legacy_reconciled'] and summary['legacy_maximum_per_token_error'] < 1e-11
    assert summary['predictors'] == ['M0', 'M1', 'MG', 'QA']
    assert 'reference_context_gain_median' in (run/'matrix.csv').read_text().splitlines()[0]
    assert original == {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob('*') if p.is_file()}
    with pytest.raises(ValueError, match='manifest differs'):
        cli.execute(run, 1, baseline, '0'*64)


def test_cli_requires_both_baseline_arguments(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(['--stage', 'synthetic', '--run-dir', str(tmp_path/'not-created'),
                  '--baseline-run', str(tmp_path), '--execute'])
    assert not (tmp_path/'not-created').exists()
