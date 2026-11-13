import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import hsi_v2_interval_provenance as synthetic
import hsi_v2_source_provenance as runner
import hsi_v2_source_provenance_verify as independent
from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import source_provenance as core
from v2.predictive_growth import source_provenance_verify as oracle
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.runtime import atomic, canonical, sha


@pytest.mark.parametrize('case', registry(), ids=lambda c: c['name'])
def test_compressed_verifier_on_entire_literal_and_eager_bank(case):
    p, start, root = synthetic.build(case)
    payload = p.encode([start, root])
    reader = oracle.Reader(payload)
    # The old literal/eager checks remain independent, with their original domain.
    from v2.predictive_growth.interval_provenance_oracle import Reader as Literal
    literal = Literal(payload)
    a, b = case.get('query', [0, p.size(root)])
    for lo, hi in ((a, b), (a, (a+b)//2), ((a+b)//2, b), (b, b)):
        cert = core.closure(p, root, lo, hi)
        reader.query(cert)
        assert core.frontier(p, root, lo, hi) == reader.frontier(root, lo, hi)
        assert len(literal.replay(root, lo, hi)) == hi-lo
        assert cert['query_bits'][1]-cert['query_bits'][0] == sum(
            atom['symbol'] in '01' for atom in literal.replay(root, lo, hi))


def word(g, text):
    return g.join(g.add(1 if c == '(' else 2) if c in '()' else g.add(3, (1, int(c))) for c in text)


def check_equality(left, right, records):
    p = interval.Demand(left)
    v = p.source(left.root, 'synthetic/S')
    r = oracle.Reader(p.encode([v]))
    target = r.a.records(right.nodes)
    oracle.check_proofs(r, right.nodes, target, json.loads(canonical(records)))
    return r, target


def test_different_tree_shapes_and_runs_need_exact_coverage_not_counts():
    a, b = graph.Graph(), graph.Graph()
    a.root = a.cat(word(a, '(101'), word(a, '01)'))
    b.root = b.cat(word(b, '('), word(b, '10101)'))
    e = core.Equality(a, b)
    proof = e.prove((0, a.root, 0, 7), (1, b.root, 0, 7))
    r, target = check_equality(a, b, e.records)
    oracle.binding(r, b.nodes, target, json.loads(canonical(e.records)), proof,
                   [0, a.root, 0, 7], [1, b.root, 0, 7])
    c = graph.Graph(); c.root = word(c, '(11001)')
    assert a.summaries[a.root] == c.summaries[c.root]
    with pytest.raises(ValueError, match='content differs'):
        core.Equality(a, c).prove((0, a.root, 0, 7), (1, c.root, 0, 7))


@pytest.mark.parametrize('damage', ['order', 'cycle', 'coverage', 'kind'])
def test_equality_witness_tampering_stops(damage):
    a, b = graph.Graph(), graph.Graph()
    a.root = a.cat(word(a, '(101'), word(a, '01)'))
    b.root = b.cat(word(b, '('), word(b, '10101)'))
    e = core.Equality(a, b)
    e.prove((0, a.root, 0, 7), (1, b.root, 0, 7))
    rows = json.loads(canonical(e.records))
    target = next(r for r in reversed(rows) if r['kind'] == 'split')
    if damage == 'order':
        target['children'].reverse()
    elif damage == 'cycle':
        target['children'][0] = len(rows)-1
    elif damage == 'coverage':
        target['left'][3] -= 1
    else:
        target['kind'], target['children'] = 'structure', []
    with pytest.raises(ValueError, match='Independent'):
        check_equality(a, b, rows)


def test_large_periodic_closure_is_complete_without_materializing_billions_of_parents():
    p = interval.Demand()
    unit = word(p.g, '(11)')
    content = unit
    for _ in range(31):
        content = p.g.cat(content, content)
    source = p.source(content, 'synthetic/periodic', 11, 7)
    out = p.prune(source, 'P1')
    payload = p.encode([source, out])
    r = oracle.Reader(payload)
    n = 2**31
    cert = core.closure(p, out, 0, n)
    r.query(cert)
    assert len(payload) < 20_000 and len(p.templates) < 40
    assert cert['query_bits'] == [0, n]
    assert cert['leaf_materialization'] == 'not-requested'
    literal_tail = p.certificate(out, n-1, n)
    assert literal_tail['atoms'][0]['input_chars'] == [4*(n-1), 4*n]
    damaged = json.loads(payload)
    collapse = next(part for t in damaged['templates'] for part in t['parts'] if part[0] == 'collapse')
    collapse[-1] -= 1
    with pytest.raises(ValueError, match='mapping'):
        oracle.Reader(canonical(damaged))


@pytest.mark.parametrize('change', ['dispatch', 'template-child', 'query-unit', 'source-overflow'])
def test_independent_compressed_semantics_reject_tampering(change):
    p, s, root = synthetic.build(registry()[8])
    payload = json.loads(p.encode([s, root]))
    if change == 'dispatch':
        next(v for v in payload['views'] if v['kind'] == 'hybrid')['data'][4][0][1] += 1
    elif change == 'template-child':
        t = next(t for t in payload['templates'] if any(c[0] == 'child' for c in t['parts']))
        next(c for c in t['parts'] if c[0] == 'child')[1] = len(payload['templates'])
    elif change == 'source-overflow':
        next(v for v in payload['views'] if v['kind'] == 'source')['data'][1] = 2**63
    else:
        r = oracle.Reader(canonical(payload))
        cert = core.closure(p, root, 0, p.size(root))
        cert['query_bits'][1] += 1
        with pytest.raises(ValueError, match='units'):
            r.query(cert)
        return
    with pytest.raises(ValueError):
        oracle.Reader(canonical(payload))


def test_guard_is_periodic_without_disabling_deadline_or_node_checks():
    class Budget:
        elapsed, seconds = 0., 10.
        calls = 0
        def sample(self):
            self.calls += 1
            return 10
    b = Budget(); guard = core.PeriodicGuard(b)
    for _ in range(10_000):
        guard()
    assert b.calls == 1 and guard.calls == 10_000
    b.elapsed = 11.
    with pytest.raises(core.CapabilityLimit, match='active-time'):
        guard()
    p = interval.Demand(max_nodes=5, guard=core.PeriodicGuard(Budget()))
    with pytest.raises(core.CapabilityLimit, match='node-ceiling'):
        for _ in range(10):
            p.literal('1', 'distinct occurrence')


def test_guard_preserves_process_ceiling():
    class Budget:
        elapsed, seconds = 0., 10.
        def sample(self):
            return (4 << 30)+1
    with pytest.raises(core.CapabilityLimit, match='process-rss'):
        core.PeriodicGuard(Budget())()


def test_parent_supervision_also_enforces_worker_ceiling(tmp_path, monkeypatch):
    import psutil
    worker = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=(4 << 30)+1))
    parent = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100), children=lambda recursive: [worker])
    monkeypatch.setattr(psutil, 'Process', lambda: parent)
    b = runner.ParentBudget(tmp_path, seconds=10, rss_limit=20 << 30)
    with pytest.raises(core.CapabilityLimit, match='parent-sampled-worker'):
        b.sample()


def fixture(tmp_path, monkeypatch):
    g = graph.Graph(); g.root = word(g, '('*34+'1'+')'*34)
    payload = g.encode(1 << 20)
    # Use separately decoded arenas, as the real retained states do.
    source = graph.decode(payload, 1 << 20)
    p, s, base, f = core.start(source, 'synthetic')
    frames, rows, passes = [], [], []
    chars, bits = p.size(base), p.g.summaries[p.views[base].content].bits
    for j in range(36):
        before = p.g.summaries[p.views[f].content]
        frames.append(f)
        rows.append(dict(frame=j+1, generating_pass=j, start_char=chars, stop_char=chars+before.chars,
                         start_bit=bits, stop_bit=bits+before.bits, chars=before.chars, bits=before.bits,
                         ones=before.ones, claim='recipe-frame-partition-not-event-ancestry'))
        out = p.hybrid(f, core.GEOMETRY, f'fixture/H{j}')
        after = p.g.summaries[p.views[out].content]
        passes.append(dict(pass_number=j+1, input_chars=before.chars, output_chars=after.chars,
                           output_bits=after.bits, output_ones=after.ones, had_changes=before.chars != after.chars))
        chars += before.chars; bits += before.bits; f = out
    assert all(t['had_changes'] for t in passes[:-1]) and not passes[-1]['had_changes']
    root = p.join([base, *frames])
    target_payload = p.g.encode(1 << 20, p.views[root].content)
    b5 = tmp_path/'b5'
    atomic(b5/'sources/B23.bin', payload); atomic(b5/'sources/B24.bin', target_payload)
    for depth, summary, body, witnesses in ((23, g.summaries[g.root], payload, []),
            (24, p.g.summaries[p.views[root].content], target_payload, passes)):
        atomic(b5/f'sources/B{depth}.json', dict(summary=vars_summary(summary), passes=witnesses,
            state_sha256=sha(b5/f'sources/B{depth}.bin'), independent_snapshot_payload_equality_claim=False,
            snapshot_payload_reads=0, snapshot_payload_writes=0))
    atomic(b5/'manifest.json', dict(artifacts={f'sources/{name}': sha(b5/'sources'/name) for name in
           ('B23.bin', 'B23.json', 'B24.bin', 'B24.json')}))
    partition_path = tmp_path/'partition.csv'
    import csv
    with partition_path.open('w', newline='', encoding='utf-8') as stream:
        w = csv.DictWriter(stream, list(rows[0])); w.writeheader(); w.writerows(rows)
    monkeypatch.setattr(runner, 'B5_SHA', sha(b5/'manifest.json'))
    monkeypatch.setattr(runner, 'PARTITION', partition_path)
    monkeypatch.setattr(runner, 'PARTITION_SHA', sha(partition_path))
    return b5, rows


def vars_summary(s):
    return {name: getattr(s, name) for name in oracle.FIELDS}


def test_three_separate_stages_all_36_frames_and_288_queries(tmp_path, monkeypatch):
    b5, _ = fixture(tmp_path, monkeypatch)
    prep, analysis = tmp_path/'prepare', tmp_path/'analyse'
    prep.mkdir(); analysis.mkdir()
    runner.prepare(prep, b5)
    assert (prep/'manifest.json').exists() and not (analysis/'manifest.json').exists()
    before = sha(prep/'arena.json')
    runner.analyse(analysis, prep)
    result = independent.verify(analysis, sha(analysis/'manifest.json'), expected_b5=runner.B5_SHA)
    assert result['status'] == 'verified' and result['frames'] == 36 and result['queries'] == 288
    assert sha(prep/'arena.json') == before


def test_interruption_and_resume_keep_committed_frame_semantics(tmp_path, monkeypatch):
    b5, _ = fixture(tmp_path, monkeypatch)
    prep = tmp_path/'prepare'; prep.mkdir()
    original = interval.Demand.hybrid
    def fail(self, view, geometry, operation):
        if operation == 'B24/H-pass-04':
            raise RuntimeError('synthetic interruption')
        return original(self, view, geometry, operation)
    with monkeypatch.context() as m:
        m.setattr(interval.Demand, 'hybrid', fail)
        with pytest.raises(RuntimeError, match='synthetic interruption'):
            runner.prepare(prep, b5)
    saved = sha(prep/'checkpoint-03/commit.json')
    # Wall-clock timestamps are not used to charge offline time.
    clock_path = prep/'runtime/clock.json'
    old = json.loads(clock_path.read_bytes())['active_seconds']
    import os
    os.utime(clock_path, (1, 1))
    assert runner.timer(prep).previous == old
    runner.prepare(prep, b5)
    assert sha(prep/'checkpoint-03/commit.json') == saved
    analysis = tmp_path/'analysis'; analysis.mkdir(); runner.analyse(analysis, prep)
    assert independent.verify(analysis, sha(analysis/'manifest.json'), expected_b5=runner.B5_SHA)['status'] == 'verified'


def test_verifier_import_does_not_load_executor_or_graph_helpers():
    script = ('import sys; import hsi_v2_source_provenance_verify; '
              'assert not any(k.endswith(("operation_state_graph", "interval_provenance", "source_provenance")) '
              'for k in sys.modules)')
    subprocess.run([sys.executable, '-c', script], check=True)


def test_binary_parser_is_exact_and_rejects_opaque_or_trailing_bytes():
    g = graph.Graph(); g.root = word(g, '((101)0)')
    payload = g.encode(1 << 20)
    a = oracle.Arena()
    _, ids, root = oracle.binary(payload, a)
    assert dict(zip(oracle.FIELDS, a.sums[ids[root]])) == vars_summary(g.summaries[g.root])
    with pytest.raises(ValueError, match='trailing'):
        oracle.binary(payload+b'x', oracle.Arena())
    damaged = bytearray(payload); damaged[24] = 4
    with pytest.raises(ValueError, match='opaque'):
        oracle.binary(bytes(damaged), oracle.Arena())


def test_proof_and_interface_capacity_limits_are_failures_not_truncated_success():
    a, b = graph.Graph(), graph.Graph()
    a.root = word(a, '1'); b.root = word(b, '1')
    with pytest.raises(core.CapabilityLimit, match='record-ceiling'):
        core.Equality(a, b, limit=0).prove((0, a.root, 0, 1), (1, b.root, 0, 1))
    p = interval.Demand(a)
    source = p.source(a.root, 'S')
    payload = json.loads(p.encode([source]))
    payload['views'][source]['parents'] = [source]
    with pytest.raises(ValueError, match='closure'):
        oracle.Reader(canonical(payload))


def test_entrypoint_protects_inputs_and_emits_copyable_resume_and_next(tmp_path, monkeypatch, capsys):
    b5, _ = fixture(tmp_path, monkeypatch)
    # Fixture-only inputs are intentionally not accepted by a fresh production interpreter.
    def local_schedule(function, tasks, workers, budget, phase):
        assert workers == 1 and budget.rss_limit == 20 << 30
        return [function(t) for t in tasks]
    monkeypatch.setattr(runner, 'schedule', local_schedule)
    with pytest.raises(SystemExit):
        runner.main(['--stage', 'prepare', '--b5-run', str(b5), '--run-dir', str(b5), '--execute'])
    prep = tmp_path/'public prepare'
    assert runner.main(['--stage', 'prepare', '--b5-run', str(b5), '--run-dir', str(prep), '--execute']) == 0
    output = capsys.readouterr().out
    assert 'Resume: & "' in output and 'Next PowerShell command: & "' in output
    assert 'raw gzip' in output and 'ETA unavailable' in output
    manifest = json.loads((prep/'manifest.json').read_bytes())
    assert manifest['command_argv'] and manifest['completed_utc']
