import argparse
import builtins
import itertools
import re

import pytest

import hsi_v2_b_operation_state_cost_diagnostic as cli
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth import operation_state_cost as cost
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, sha, schedule


def expand(g, root=None):
    root = g.root if root is None else root
    assert g.summaries[root].chars <= 10000
    tag, data = g.nodes[root]
    if tag == graph.EMPTY:
        return ''
    if tag in (graph.OPEN, graph.CLOSE):
        return '(' if tag == graph.OPEN else ')'
    if tag == graph.RUN:
        assert data[1] in (0, data[0])
        return str(int(data[1] > 0))*data[0]
    assert tag == graph.CONCAT
    return expand(g, data[0])+expand(g, data[1])


def exact(text):
    rope = Rope()
    root = rope.text(text)
    return cost.exact_graph(rope, root)


def test_exhaustive_exact_encoder_order_sharing_counts_and_P():
    for n in range(5):
        for letters in itertools.product('01()', repeat=n):
            text = ''.join(letters)
            g = exact(text)
            size = cost.code_size(g)
            payload = g.encode(size)
            g = graph.decode(payload, size)
            assert expand(g) == text
            assert graph.inventory(g, size)['representation'] == 'lossless-by-construction'
            bits = ''.join(c for c in text if c in '01')
            counter = cost.ExactCounts(g)
            for a in range(len(bits)+1):
                for b in range(a, len(bits)+1):
                    assert counter.count(a, b) == g.count([(a, b, 1)]) == (bits[a:b].count('1'),)*2
            out, reason, detail = cost.advance_probe(payload, 4096, 'P', adapter.GEOMETRY)
            old, old_reason = graph.advance(payload, 4096, 'P', adapter.GEOMETRY)
            assert (out, reason) == (old, old_reason)
            expected = re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)
            assert expand(graph.decode(out, 4096)) == expected
            assert detail['required_bytes'] == len(out)


def test_nonmonotone_frontier_witness_is_not_a_word_collision():
    rope = Rope()
    root = rope.text('(0)')
    exact_code = cost.exact_graph(rope, root)
    payload, trace = adapter.allocate(rope, root, 107)
    assert len(exact_code.encode(107)) == 61
    assert len(payload) == 107
    assert trace[0] == dict(source_node=root, accepted=False, proposed_bytes=117)
    assert cli.synthetic_checks()['passed']
    # A different witness establishes actual ambiguity, not merely a lossy label.
    for text in ('01', '10'):
        r = Rope()
        encoded, _ = adapter.allocate(r, r.text(text), 41)
        assert graph.decode(encoded, 41).count([(0, 1, 1)]) == (0, 1)
    a, b = Rope(), Rope()
    assert adapter.allocate(a, a.text('01'), 41)[0] == adapter.allocate(b, b.text('10'), 41)[0]


@pytest.mark.parametrize('geometry', [(11, 5, 2), (31, 13, 2), (251, 53, 7)])
def test_H_instrumentation_matches_independent_string_oracle(geometry):
    from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
    for text in ['((01)11)'*40, ')(000)(111)((10))('*20, '01'*100, '(1)'*83, '']:
        g = exact(text)
        payload = g.encode(100000)
        out, reason, _ = cost.advance_probe(payload, 100000, 'H', geometry)
        old, old_reason = graph.advance(payload, 100000, 'H', geometry)
        assert (out, reason) == (old, old_reason)
        expected = ''.join(r[0] for r in hybrid(labelled_source(text, 'synthetic'), *geometry))
        assert expand(graph.decode(out, 100000)) == expected


def test_deepest_failure_context_and_byte_limit_are_separate():
    g = graph.Graph()
    rope = Rope()
    opaque = g.add(graph.OPAQUE, adapter.node_summary(rope.nodes[rope.text('((01)11)')]))
    prefix = g.add(graph.RUN, (3, 3))
    g.root = g.cat(prefix, opaque)
    payload = g.encode(1000)
    out, reason, context = cost.advance_probe(payload, 1000, 'P', (5, 3, 1))
    assert out is None and reason == 'opaque-interior-pruning-not-determined'
    assert context['record_kind'] == 'opaque' and context['method'] == 'prune'
    assert context['record_id'] != graph.decode(payload, 1000).root
    assert context['missing_information'] == 'ordered interior structure'
    assert context['input_record_index'] == context['record_id']-1
    mixed = graph.Graph()
    mixed.root = mixed.add(graph.RUN, (100, 50))
    out, reason, context = cost.advance_probe(mixed.encode(41), 41, 'H', (50, 10, 2))
    assert out is None and context['arguments'] == [0, 50]
    assert context['coordinates'] == 'local-structural-characters'
    # H splitting a compact homogeneous run can need a larger output allowance.
    pure = graph.Graph()
    pure.root = pure.add(graph.RUN, (100, 100))
    out, reason, context = cost.advance_probe(pure.encode(41), 41, 'H', (50, 10, 2))
    assert out is None and reason == 'output-byte-budget-exceeded'
    assert context['required_bytes'] > 41


def test_instrumentation_preserves_count_only_failure_reasons():
    for text in ('((01)11)', '(01)', '01', '((00)(11))', '0'*100):
        rope = Rope()
        root = rope.text(text)
        for budget in (107, 200, 512):
            payload, _ = adapter.allocate(rope, root, budget)
            for op in ('P', 'H'):
                current = cost.advance_probe(payload, budget, op, (11, 5, 2))
                assert current[:2] == graph.advance(payload, budget, op, (11, 5, 2))


def test_exact_large_coordinates_and_shared_dag_do_not_expand():
    rope = Rope()
    root = rope.text('(01)')
    for _ in range(36):
        root = rope.cat(root, root)
    g = cost.exact_graph(rope, root)
    assert cost.code_size(g) < 1000
    assert len(g.order()) < 50
    assert graph.inventory(g, 1000)['shared_references'] > 2**32
    counter = cost.ExactCounts(g)
    start, stop = 2**33+1, 2**33+40
    assert counter.count(start, stop) == g.count([(start, stop, 1)]) == (20, 20)
    for args in ((-1, 0), (0, 2**40), (0.0, 2), (3, 2)):
        with pytest.raises(ValueError):
            counter.count(*args)
    mixed = graph.Graph()
    mixed.root = mixed.add(graph.RUN, (10, 5))
    with pytest.raises(ValueError, match='lossless'):
        cost.ExactCounts(mixed)


def test_disconnected_decoders_need_no_source_import_or_callback(monkeypatch):
    g = exact('((01)11)'*8)
    payload = g.encode(65536)
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if any(part in name for part in ('historical', 'organisation_prediction', 'operation_state_adapter')):
            raise AssertionError('Decoder attempted source import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    parsed = graph.decode(payload, 65536)
    assert cost.ExactCounts(parsed).count(2, 8) == parsed.count([(2, 8, 1)])
    for operator in ('P', 'H'):
        assert cost.advance_probe(payload, 65536, operator, (31, 13, 2))[0] is not None


def setup_fake(tmp_path, monkeypatch):
    old, truth = tmp_path/'b2', tmp_path/'truth'
    old.mkdir()
    truth.mkdir()
    text = '((01)11)'*8
    rope = Rope()
    root = rope.text(text)
    n, u = rope.nodes[root].bits, rope.nodes[root].ones
    monkeypatch.setattr(cli, 'B2', old)
    monkeypatch.setattr(cli, 'SOURCE_COUNTS', (n, u))
    monkeypatch.setattr(cli, 'SUPPORT_COUNT', 1)
    inventory, rows = [], []
    for budget in adapter.BUDGETS:
        payload, _ = adapter.allocate(rope, root, budget)
        name = f'states/G_{budget}.bin'
        atomic(old/name, payload)
        inventory.append(dict(graph.inventory(graph.decode(payload, budget), budget),
                              model='G', sha256=sha(old/name)))
        lo, hi = graph.decode(payload, budget).count([(0, n, 1)])
        rows.append(dict(model='G', budget_bytes=budget, source_cell=0, start_bit=0, stop_bit=n,
                         lower_ones=lo, upper_ones=hi))
    atomic(old/'supports.json', [[0, 0, n]])
    atomic(old/'state_inventory.json', inventory)
    cli.b2.write_csv(old/'source_queries.csv', rows)
    artifacts = {p.relative_to(old).as_posix(): sha(p) for p in old.rglob('*') if p.is_file()}
    manifest = dict(artifacts=artifacts)
    atomic(old/'manifest.json', manifest)
    monkeypatch.setattr(cli, 'B2_SHA', sha(old/'manifest.json'))
    monkeypatch.setattr(cli, 'inherited_inputs', lambda: manifest)
    atomic(truth/'source_means.json', dict(payload=dict(records=[dict(cell=0, start=0, stop=n, ones=u)]),
        payload_sha256=digest(dict(records=[dict(cell=0, start=0, stop=n, ones=u)]))))
    atomic(truth/'manifest.json', dict(artifacts={'source_means.json': sha(truth/'source_means.json')}))
    monkeypatch.setattr(cli.b2, 'TRUTH', truth)
    monkeypatch.setattr(cli.b2, 'TRUTH_SHA', sha(truth/'manifest.json'))
    import hsi_v2_b_organisation_prediction as prediction
    monkeypatch.setattr(prediction, 'source_b23', lambda: (rope, root))
    monkeypatch.setattr(cli, 'schedule', lambda function, tasks, *args: [function(t) for t in tasks])
    return rope, root, truth


def args(stage, run, prepared=None):
    return argparse.Namespace(stage=stage, run_dir=run, workers=2, execute=True,
        prepared_run=prepared, prepared_manifest_sha256=sha(prepared/'manifest.json') if prepared else None)


def test_end_to_end_frozen_separate_stages_aliases_and_immutable_resume(tmp_path, monkeypatch):
    _, _, truth = setup_fake(tmp_path, monkeypatch)
    prepared, evaluated = tmp_path/'prepare', tmp_path/'evaluate'
    monkeypatch.setattr(cli.b2, 'TRUTH', tmp_path/'unavailable-truth')
    assert cli.run_stage(args('prepare', prepared)) == 'source-cost-resolution-predictions-frozen'
    manifest_sha = sha(prepared/'manifest.json')
    assert len(read(prepared/'state_inventory.json')) == 9
    assert len(cli.b2.csv_rows(prepared/'source_queries.csv')) == 9
    assert len(read(prepared/'operator_paths.json')) == 18
    assert read(prepared/'query_reuse.json')['aliases']
    assert cli.run_stage(args('prepare', prepared)) == 'source-cost-resolution-predictions-frozen'
    assert sha(prepared/'manifest.json') == manifest_sha
    monkeypatch.setattr(cli.b2, 'TRUTH', truth)
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'descriptive-size-resolution-diagnostic-completed'
    result = read(evaluated/'summary.json')
    assert result['valid'] and result['no_B24_prediction'] and result['reference_comparisons'] > 0
    assert result['query_statistics'][-1]['identified'] == 1
    check_manifest(prepared)
    check_manifest(evaluated)
    atomic(prepared/'supports.json', [[0, 0, 1]])
    with pytest.raises(ValueError, match='integrity'):
        cli.run_stage(args('prepare', prepared))


def test_encoding_interruption_reuses_completed_source_states(tmp_path, monkeypatch):
    setup_fake(tmp_path, monkeypatch)
    original = cost.operator_worker
    calls = []
    def interrupted(task):
        result = original(task)
        calls.append(result)
        if len(calls) == 2:
            raise RuntimeError('synthetic interruption')
        return result
    monkeypatch.setattr(cost, 'operator_worker', interrupted)
    run = tmp_path/'prepare'
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        cli.run_stage(args('prepare', run))
    before = sha(run/'states/G_exact.bin')
    import hsi_v2_b_organisation_prediction as prediction
    def forbidden():
        raise AssertionError('Completed source encoder repeated')
    monkeypatch.setattr(prediction, 'source_b23', forbidden)
    monkeypatch.setattr(cost, 'operator_worker', original)
    assert cli.run_stage(args('prepare', run)) == 'source-cost-resolution-predictions-frozen'
    assert sha(run/'states/G_exact.bin') == before
    assert read(run/'progress.json')['status'] == 'completed'


def test_changed_code_and_state_checkpoints_stop(tmp_path, monkeypatch):
    setup_fake(tmp_path, monkeypatch)
    run = tmp_path/'prepare'
    cli.run_stage(args('prepare', run))
    record = read(run/'identity.json')
    record['code']['unknown-code.py'] = 'altered'
    atomic(run/'identity.json', record)
    with pytest.raises(ValueError, match='Code/configuration changed'):
        cli.run_stage(args('prepare', run))
    task = dict(run=str(tmp_path), identity='x', seconds=60, rss=2**30,
        model='G', budget=65536, operator='P', geometry=adapter.GEOMETRY,
        state=str(run/'states/G_exact.bin'), state_sha256='bad')
    with pytest.raises(ValueError, match='input state changed'):
        cost.operator_worker(task)


def test_explicit_execution_and_separate_evaluation_required(tmp_path):
    arguments = args('prepare', tmp_path/'p')
    arguments.execute = False
    with pytest.raises(ValueError, match='--execute'):
        cli.run_stage(arguments)
    with pytest.raises(ValueError, match='--prepared-run'):
        cli.run_stage(args('evaluate', tmp_path/'e'))


def test_changed_design_stops_before_creating_run(tmp_path, monkeypatch):
    spec = tmp_path/'changed.md'
    spec.write_text('changed design', encoding='ascii')
    monkeypatch.setattr(cli, 'SPEC', spec)
    with pytest.raises(ValueError, match='specification changed'):
        cli.run_stage(args('prepare', tmp_path/'p'))
    assert not (tmp_path/'p').exists()


def test_coverage_violation_is_invalid_not_silently_repaired(tmp_path, monkeypatch):
    _, _, truth = setup_fake(tmp_path, monkeypatch)
    prepared = tmp_path/'p'
    cli.run_stage(args('prepare', prepared))
    saved = read(truth/'source_means.json')
    saved['payload']['records'][0]['ones'] -= 1
    saved['payload_sha256'] = digest(saved['payload'])
    atomic(truth/'source_means.json', saved)
    atomic(truth/'manifest.json', dict(artifacts={'source_means.json': sha(truth/'source_means.json')}))
    monkeypatch.setattr(cli.b2, 'TRUTH_SHA', sha(truth/'manifest.json'))
    assert cli.run_stage(args('evaluate', tmp_path/'e', prepared)) == 'implementation-invalid'


def test_reference_failure_leaves_run_incomplete(tmp_path, monkeypatch):
    setup_fake(tmp_path, monkeypatch)
    prepared, evaluated = tmp_path/'p', tmp_path/'e'
    cli.run_stage(args('prepare', prepared))
    def unavailable(task):
        raise RuntimeError('synthetic reference unavailable')
    monkeypatch.setattr(adapter, 'reference_worker', unavailable)
    with pytest.raises(RuntimeError, match='reference unavailable'):
        cli.run_stage(args('evaluate', evaluated, prepared))
    assert not (evaluated/'manifest.json').exists()
    assert read(evaluated/'progress.json')['status'] == 'stopped'


def test_real_workers_equivalent_and_completed_queries_resume(tmp_path):
    state = tmp_path/'state.bin'
    atomic(state, exact('((01)11)'*20).encode(65536))
    def tasks(run):
        run.mkdir()
        return [dict(run=str(run), identity='synthetic', seconds=60, rss=2**30,
            model=f'G_{i}', budget=65536, state=str(state), state_sha256=sha(state),
            lossless=True, supports=[(j, j, j+8) for j in range(32)]) for i in range(3)]
    one, four = tmp_path/'one', tmp_path/'four'
    a, b = tasks(one), tasks(four)
    key = lambda row: row['model']
    first = sorted(schedule(cost.query_worker, a, 1, adapter.ActiveBudget(one, seconds=60), 'one-worker'), key=key)
    second = sorted(schedule(cost.query_worker, b, 4, adapter.ActiveBudget(four, seconds=60), 'four-workers'), key=key)
    assert first == second
    path = four/'queries/G_1_00000.json'
    before = path.read_bytes()
    path.unlink()  # Only an isolated synthetic checkpoint is removed.
    third = sorted(schedule(cost.query_worker, b, 2, adapter.ActiveBudget(four, seconds=60), 'resume'), key=key)
    assert first == third and path.read_bytes() == before


def test_codec_limit_is_reported_not_expanded(tmp_path, monkeypatch):
    setup_fake(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, 'synthetic_checks', lambda: dict(passed=True))
    monkeypatch.setattr(cost, 'CODEC_LIMIT', 40)
    run = tmp_path/'p'
    assert cli.run_stage(args('prepare', run)) == 'source-cost-resolution-predictions-frozen'
    info = next(r for r in read(run/'state_inventory.json') if r['model'] == 'G_exact')
    assert not info['available'] and info['reason'] == 'input-codec-limit-exceeded'
    assert not (run/'states/G_exact.bin').exists()


def test_lossless_shortcut_uses_only_serialized_state(tmp_path, monkeypatch):
    state = tmp_path/'state.bin'
    atomic(state, exact('(01)'*100).encode(10000))
    def forbidden(*args):
        raise AssertionError('Slow whole-DAG count path reached')
    monkeypatch.setattr(graph.Graph, 'count', forbidden)
    row = cost.query_worker(dict(run=str(tmp_path), identity='s', seconds=60, rss=2**30,
        state=str(state), state_sha256=sha(state), model='G_exact', budget=10000,
        lossless=True, supports=[(0, 3, 100)]))['rows'][0]
    assert row['lower_ones'] == row['upper_ones'] == 49
