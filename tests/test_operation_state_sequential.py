import argparse
import builtins
from dataclasses import asdict
import re
import subprocess
import sys

import pytest

import hsi_v2_b_operation_state_sequential_cost as cli
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth import operation_state_cost as cost
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import operation_state_sequential as seq
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, schedule, sha


def expand(g):
    assert g.summaries[g.root].chars < 10000
    words = {}
    for i in g.order():
        tag, data = g.nodes[i]
        words[i] = ('' if tag == graph.EMPTY else '(' if tag == graph.OPEN else
                    ')' if tag == graph.CLOSE else str(int(data[1] > 0))*data[0]
                    if tag == graph.RUN else words[data[0]]+words[data[1]])
    return words[g.root]


def exact(text):
    source = Rope()
    return cost.exact_graph(source, source.text(text))


def direct(text, operator, geometry):
    return (re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)
            if operator == 'P' else ''.join(x[0] for x in hybrid(
                labelled_source(text, 'independent-string'), *geometry)))


def seeds_at(folder, text, geometry):
    source = exact(text)
    payload = source.encode(65536)
    atomic(folder/'initial.bin', payload)
    seeds = dict(initial=dict(path=str(folder/'initial.bin'), sha256=sha(folder/'initial.bin')), first={})
    for operator in ('P', 'H'):
        result, reason, _ = cost.advance_probe(payload, 65536, operator, geometry)
        assert result is not None, reason
        atomic(folder/f'{operator}.bin', result)
        decoded = graph.decode(result, 65536)
        seeds['first'][operator] = dict(path=str(folder/f'{operator}.bin'),
            sha256=sha(folder/f'{operator}.bin'), summary=asdict(decoded.summaries[decoded.root]))
    return seeds


def task_at(run, operator, seeds, text, geometry=(31, 13, 2), identity='fixture'):
    return dict(run=str(run), operator=operator, initial=seeds['initial'],
        first=seeds['first'][operator], identity=identity, geometry=list(geometry),
        source_counts=[sum(c in '01' for c in text), text.count('1')],
        ceiling=65536, seconds=120, rss=2**30)


@pytest.mark.parametrize('operator', ['P', 'H'])
@pytest.mark.parametrize('text', ['((01)11)'*8, ')(000)(111)((10))('*7, '01'*90, ''])
def test_four_passes_match_independent_words_and_costs(tmp_path, operator, text):
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    run = tmp_path/'run'
    rows = seq.path_worker(task_at(run, operator, seeds, text))
    expected, previous, peak = text, None, 0
    table = seq.cost_rows(rows)
    assert len(rows) == len(table) == 5
    for row, measured in zip(rows, table):
        if row['step']:
            expected = direct(expected, operator, (31, 13, 2))
        payload = (run/row['state_file']).read_bytes()
        g = graph.decode(payload, 65536)
        assert expand(g) == expected
        assert row['inventory']['representation'] == 'lossless-by-construction'
        assert row['actual_bytes'] == cost.code_size(g) == len(payload)
        peak = max(peak, len(payload))
        assert measured['peak_retained_bytes'] == peak
        assert measured['delta_bytes'] == (len(payload)-previous if previous is not None else None)
        assert measured['observable_bits'] == sum(c in '01' for c in expected)
        if not measured['observable_bits']:
            assert measured['bytes_per_observable_bit'] is None
        previous = len(payload)
    assert read(run/operator/'progress.json')['status'] == 'completed'


def test_interruption_preserves_and_reuses_finished_steps(tmp_path, monkeypatch):
    text = '((01)11)'*10
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    task = task_at(tmp_path/'run', 'P', seeds, text)
    original = cost.advance_probe
    calls = []
    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('synthetic interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(cost, 'advance_probe', interrupted)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        seq.path_worker(task)
    checkpoint = tmp_path/'run/P/step_2.json'
    before = checkpoint.read_bytes()
    monkeypatch.setattr(cost, 'advance_probe', original)
    seq.path_worker(task)
    assert checkpoint.read_bytes() == before


def test_corrupt_state_and_forged_accounting_stop(tmp_path):
    text = '((01)11)'*6
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    task = task_at(tmp_path/'run', 'P', seeds, text)
    rows = seq.path_worker(task)
    path = tmp_path/'run/P/step_2.json'
    saved = read(path)
    saved['payload']['actual_bytes'] += 1
    saved['digest'] = digest(saved['payload'])
    atomic(path, saved)
    with pytest.raises(ValueError, match='accounting'):
        seq.path_worker(task)
    atomic(tmp_path/'run'/rows[1]['state_file'], b'corrupt')
    with pytest.raises(ValueError, match='state changed'):
        seq.path_worker(task)


def test_codec_stop_skips_remaining_steps_without_expansion(tmp_path, monkeypatch):
    text = '(01)'*5
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    monkeypatch.setattr(cost, 'advance_probe', lambda *a, **k: (
        None, 'output-codec-limit-exceeded', dict(required_bytes=65537)))
    rows = seq.path_worker(task_at(tmp_path/'run', 'H', seeds, text))
    assert [r['status'] for r in rows] == ['exact-state-update']*2+[
        'codec-limit-exceeded', 'not-attempted-after-stop', 'not-attempted-after-stop']
    assert seq.cost_rows(rows)[2]['required_bytes'] == 65537
    assert not (tmp_path/'run/H/state_2.bin').exists()


def test_exact_input_information_failure_is_a_defect(tmp_path, monkeypatch):
    text = '(01)'*5
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    monkeypatch.setattr(cost, 'advance_probe', lambda *a, **k: (
        None, 'opaque-interior-pruning-not-determined', {}))
    with pytest.raises(ValueError, match='Unexpected information stop'):
        seq.path_worker(task_at(tmp_path/'run', 'P', seeds, text))


def test_lossy_state_is_rejected_and_big_coordinates_remain_integers():
    g = graph.Graph()
    g.root = g.add(graph.RUN, (2**35, 2**34))
    with pytest.raises(ValueError, match='lossless'):
        seq.measure(g.encode(65536), 65536)
    g = graph.Graph()
    g.root = g.add(graph.RUN, (2**35, 2**35))
    measured = seq.measure(g.encode(65536), 65536)
    assert measured['actual_bytes'] == 41 and measured['summary']['bits'] == 2**35


def test_disconnected_paths_do_not_import_source(tmp_path, monkeypatch):
    text = '((01)11)'*6
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if 'historical' in name or name == 'hsi_v2_b_organisation_prediction':
            raise AssertionError('Source import in advancing path')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert len(seq.path_worker(task_at(tmp_path/'run', 'H', seeds, text))) == 5


def setup_cli(tmp_path, monkeypatch):
    text, geometry = '((01)11)'*8, (31, 13, 2)
    seeds = seeds_at(tmp_path/'inputs', text, geometry)
    rope = Rope()
    root = rope.text(text)
    monkeypatch.setattr(cli, 'inherited_inputs', lambda: seeds)
    monkeypatch.setattr(cli, 'SOURCE_COUNTS', (rope.nodes[root].bits, rope.nodes[root].ones))
    monkeypatch.setattr(adapter, 'GEOMETRY', geometry)
    monkeypatch.setattr(cli, 'schedule', lambda fn, tasks, *args: [fn(t) for t in tasks])
    import hsi_v2_b_organisation_prediction as prediction
    monkeypatch.setattr(prediction, 'source_b23', lambda: (rope, root))
    return seeds


def args(stage, run, prepared=None):
    return argparse.Namespace(stage=stage, run_dir=run, workers=4, execute=True,
        prepared_run=prepared,
        prepared_manifest_sha256=sha(prepared/'manifest.json') if prepared else None)


def test_cli_separate_stages_reuse_and_fixed_outcomes(tmp_path, monkeypatch):
    setup_cli(tmp_path, monkeypatch)
    import hsi_v2_b_organisation_prediction as prediction
    reference = prediction.source_b23
    def forbidden():
        raise AssertionError('Reference opened during preparation')
    monkeypatch.setattr(prediction, 'source_b23', forbidden)
    prepared, evaluated = tmp_path/'prepare', tmp_path/'evaluate'
    assert cli.run_stage(args('prepare', prepared)) == 'sequential-description-cost-states-frozen'
    before = sha(prepared/'manifest.json')
    assert cli.run_stage(args('prepare', prepared)) == 'sequential-description-cost-states-frozen'
    assert sha(prepared/'manifest.json') == before
    assert len(read(prepared/'operator_paths.json')) == 10
    monkeypatch.setattr(prediction, 'source_b23', reference)
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'descriptive-sequential-description-cost-completed'
    result = read(evaluated/'summary.json')
    assert result['valid'] and result['comparisons'] == 8 and not result['reduced_law_demonstrated']
    assert read(evaluated/'progress.json')['status'] == 'completed'
    check_manifest(prepared)
    check_manifest(evaluated)


def test_reference_failure_and_mismatch_are_not_success(tmp_path, monkeypatch):
    setup_cli(tmp_path, monkeypatch)
    prepared = tmp_path/'prepare'
    cli.run_stage(args('prepare', prepared))
    original = adapter.reference_worker
    def unavailable(task):
        raise RuntimeError('synthetic reference unavailable')
    monkeypatch.setattr(adapter, 'reference_worker', unavailable)
    evaluated = tmp_path/'evaluate'
    with pytest.raises(RuntimeError, match='reference unavailable'):
        cli.run_stage(args('evaluate', evaluated, prepared))
    assert not (evaluated/'manifest.json').exists()
    def wrong(task):
        value = original(task)
        value['rows'][0]['summary']['ones'] += 1
        path = evaluated/'reference'/f'{value["rows"][0]["operator"]}_1.json'
        row = value['rows'][0]
        atomic(path, dict(identity=task['identity'], digest=digest(row), payload=row))
        return value
    monkeypatch.setattr(adapter, 'reference_worker', wrong)
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'implementation-invalid'
    assert not read(evaluated/'summary.json')['valid']


def test_codec_limited_trajectory_is_complete_but_not_all_passes(tmp_path, monkeypatch):
    setup_cli(tmp_path, monkeypatch)
    original = cli.synthetic_checks
    fixtures = original()
    monkeypatch.setattr(cli, 'synthetic_checks', lambda: fixtures)
    monkeypatch.setattr(cost, 'advance_probe', lambda *a, **k: (
        None, 'output-codec-limit-exceeded', dict(required_bytes=cli.CEILING+1)))
    prepared, evaluated = tmp_path/'prepare', tmp_path/'evaluate'
    cli.run_stage(args('prepare', prepared))
    rows = read(prepared/'operator_paths.json')
    assert sum(r['status'] == 'exact-state-update' for r in rows) == 4
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'sequential-description-cost-codec-limited'
    assert read(evaluated/'summary.json')['comparisons'] == 2
    stop = next(r for r in rows if r['status'] == 'codec-limit-exceeded')
    stop['actual_bytes'] = 999
    with pytest.raises(ValueError, match='Invalid sequential stop'):
        seq.validate_paths(prepared, rows, read(prepared/'inputs.json'), cli.CEILING)


def test_changed_configuration_and_nested_directories_stop(tmp_path, monkeypatch):
    setup_cli(tmp_path, monkeypatch)
    prepared = tmp_path/'prepare'
    cli.run_stage(args('prepare', prepared))
    with pytest.raises(ValueError, match='non-nested'):
        cli.run_stage(args('evaluate', prepared/'nested', prepared))
    monkeypatch.setattr(cli, 'CEILING', cli.CEILING//2)
    with pytest.raises(ValueError, match='configuration differs'):
        cli.run_stage(args('evaluate', tmp_path/'evaluate', prepared))
    with pytest.raises(ValueError, match='Code/configuration changed'):
        cli.run_stage(args('prepare', prepared))


def test_missing_execution_and_changed_design_stop_before_work(tmp_path, monkeypatch):
    a = args('prepare', tmp_path/'run')
    a.execute = False
    with pytest.raises(ValueError, match='--execute'):
        cli.run_stage(a)
    with pytest.raises(ValueError, match='--prepared-run'):
        cli.run_stage(args('evaluate', tmp_path/'evaluate'))
    monkeypatch.setattr(cli, 'SPEC_SHA', 'changed')
    with pytest.raises(ValueError, match='specification changed'):
        cli.run_stage(args('fixtures', tmp_path/'fixtures'))
    assert not (tmp_path/'fixtures').exists()


def test_real_workers_have_identical_state_bytes(tmp_path):
    text = '((01)11)'*6
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    answers = []
    for workers in (1, 4):
        run = tmp_path/f'workers_{workers}'
        run.mkdir()
        tasks = [task_at(run, op, seeds, text) for op in ('P', 'H')]
        rows = [r for path in schedule(seq.path_worker, tasks, workers,
            adapter.ActiveBudget(run, seconds=120), 'synthetic-paths') for r in path]
        seq.validate_paths(run, rows, seeds, 65536)
        answers.append(sorted((r['operator'], r['step'], r['state_sha256'], r['summary'])
                              for r in rows))
    assert answers[0] == answers[1]


def test_duplicate_and_chain_corruption_are_rejected(tmp_path):
    text = '(01)'*8
    seeds = seeds_at(tmp_path/'inputs', text, (31, 13, 2))
    run = tmp_path/'run'
    rows = [r for op in ('P', 'H') for r in seq.path_worker(task_at(run, op, seeds, text))]
    with pytest.raises(ValueError, match='duplicate'):
        seq.validate_paths(run, [*rows[:-1], rows[0]], seeds, 65536)
    rows[2]['input_sha256'] = 'wrong-parent'
    with pytest.raises(ValueError, match='chain'):
        seq.validate_paths(run, rows, seeds, 65536)


def test_synthetic_cli_outside_current_working_directory(tmp_path):
    run = tmp_path/'fixtures'
    result = subprocess.run([sys.executable, str(cli.REPO/'hsi_v2_b_operation_state_sequential_cost.py'),
        '--stage', 'fixtures', '--run-dir', str(run), '--execute'],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'synthetic-sequential-cost-checks-passed' in result.stdout
    assert check_manifest(run)['outcome'] == 'synthetic-sequential-cost-checks-passed'
