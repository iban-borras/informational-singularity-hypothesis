from dataclasses import asdict
from itertools import product
import json
import random

import numpy as np
import pytest

import hsi_v2_b_ordered_composition_source as cli
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import ordered_composition as core
from v2.predictive_growth import ordered_composition_oracle as oracle
from v2.predictive_growth import ordered_composition_production as prod
from v2.predictive_growth import ordered_composition_source as source
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, sha


def exact_graph(text):
    g = graph.Graph()
    parts = [g.add(graph.RUN, (1, int(c))) if c in '01' else
             g.add(graph.OPEN if c == '(' else graph.CLOSE) for c in text]
    g.root = g.join(parts)
    return g


def expand_graph(g):
    values = {}
    for i in g.order():
        tag, data = g.nodes[i]
        values[i] = ('' if tag == graph.EMPTY else '(' if tag == graph.OPEN else
                     ')' if tag == graph.CLOSE else str(int(data[1] == data[0]))*data[0]
                     if tag == graph.RUN else values[data[0]]+values[data[1]])
    return values[g.root]


def literal_next(text, state, geometry):
    base = text+str(state)
    frame = '('+base+')1'
    parts, records = [base], []
    for number in range(1, 101):
        parts.append(frame)
        out = oracle.hybrid(frame, geometry)
        following = ''.join(u.symbol for _, u in out)
        changed = any(oracle.run(frame[a:b], 1) != oracle.labelled(frame[a:b])
                      for a, b, _ in oracle.dispatch(frame, *geometry))
        records.append(dict(pass_number=number, input_chars=len(frame), output_chars=len(following),
            output_bits=sum(c in '01' for c in following), output_ones=following.count('1'), had_changes=changed))
        if not changed or len(following) <= 1:
            return ''.join(parts), records
        frame = following
    raise AssertionError('Synthetic cycle did not finish')


@pytest.mark.parametrize('text', ['(01)(111)0', '((0))', '()1', ')001((1)', '(11)((11))'])
@pytest.mark.parametrize('geometry', [(1000, 500, 2), (30, 18, 2)])
def test_saved_predecessor_next_snapshot_is_literal_history(text, geometry):
    g, records = source.next_snapshot(exact_graph(text), 0, geometry)
    expected, target = literal_next(text, 0, geometry)
    assert expand_graph(g) == expected
    assert records == target


def test_trace_codec_all_horizons_and_occurrences():
    t = core.Trace()
    original = t.from_text('((01)(111))'*15+'()0'+')('*5)
    roots = [original, *(t.advance(original, h) for h in source.HORIZONS)]
    payload = source.encode_trace(t, roots)
    u, decoded = source.decode_trace(payload)
    assert source.encode_trace(u, decoded) == payload
    for a, b in zip(roots, decoded):
        assert t.units(a) == u.units(b)
    for damaged in (payload[:-1], payload+b'x', b'bad'+payload[3:]):
        with pytest.raises(ValueError):
            source.decode_trace(damaged)


def test_trace_preparation_resume_and_corruption(tmp_path):
    g = exact_graph('((01)(111))'*5)
    path = tmp_path/'source.bin'
    atomic(path, g.encode(source.CODEC_LIMIT))
    rows = source.prepare_trace(path, tmp_path/'trace', 'fixture')
    assert source.prepare_trace(path, tmp_path/'trace', 'fixture') == rows
    p = tmp_path/'trace/h04.bin'
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match='mismatch'):
        source.prepare_trace(path, tmp_path/'trace', 'fixture')


def test_interrupted_horizon_preparation_is_byte_identical(tmp_path, monkeypatch):
    g = exact_graph('('*12+'01'+')'*12+'((111))')
    path = tmp_path/'source.bin'
    atomic(path, g.encode(source.CODEC_LIMIT))
    baseline = source.prepare_trace(path, tmp_path/'baseline', 'fixture')
    method = core.Trace.prune
    def stop_at_three(self, root, step):
        if step == 3:
            raise RuntimeError('synthetic interruption')
        return method(self, root, step)
    monkeypatch.setattr(core.Trace, 'prune', stop_at_three)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        source.prepare_trace(path, tmp_path/'resume', 'fixture')
    monkeypatch.setattr(core.Trace, 'prune', method)
    resumed = source.prepare_trace(path, tmp_path/'resume', 'fixture')
    assert [r['sha256'] for r in resumed] == [r['sha256'] for r in baseline]


def test_compiled_queries_full_ownership_and_batch_seam():
    t = core.Trace()
    text = '((01)(111))0'*8+'()0'
    root = t.from_text(text)
    for h, ell, phase, ownership in product((1, 2, 4), (4, 8, 16), range(4), ('left', 'right')):
        out = t.advance(root, h)
        cuts, events = prod.query(prod.arrays(t), root, out, t.nodes[root].summary.bits, ell, phase, ownership)
        assert [tuple(map(int, r[:6])) for r in events] == oracle.events(text, h, cuts[:, 1])
        for e in events:
            assert e[6] == sum(e[0] < c < e[1] for c in cuts[:, 1])
    # One event crosses the native 8192-cut batch boundary; count only once.
    t = core.Trace()
    root = t.join([t.literal('('), t.literal('1', 100_000), t.literal(')')])
    out = t.prune(root, 1)
    cuts, events = prod.query(prod.arrays(t), root, out, 100_000, 4, 0, 'right')
    assert len(events) == 1 and events[0, 6] == len(cuts)


def test_compact_dictionary_and_indexed_references():
    rng = random.Random(5)
    events = [core.Event(j*20, j*20+10, j*16, j*16+8, rng.choice([1, 2, 4]), rng.randrange(2))
              for j in range(120)]
    data = np.array([(*e, 1, 0, 0) for e in events], dtype=np.int64)
    for q in (1, 4, 16, 64):
        p = prod.package_events(data, 16, q)
        slow = core.packages([core.token(e, 16) for e in events], q)
        assert p['labels'] == slow['labels']
        assert p['rare_words'] == slow['rare_words']
        strata = [j//5 for j in range(len(p['labels']))]
        for groups in (None, strata):
            result = prod.references(p, 'fixed-test', groups)
            expected = core.reference_report(slow, 'fixed-test', groups)
            for k in expected:
                assert result[k] == expected[k]


@pytest.mark.parametrize('geometry', [(30, 18, 2), (11, 7, 3), (50, 31, 5)])
def test_hybrid_compressed_ledger_matches_literal_full_output_and_support(geometry):
    for text in ('((01)(111))0'*4, ')00((01)1'*7, '('*15+'01'+')'*15, '()'*20):
        for cuts in ([], [1], list(range(2, len(text), 7))):
            t = core.Trace()
            root = t.from_text(text)
            report = prod.hybrid_rows(t, root, cuts, geometry)
            coupled, separated, ledger = core.hybrid(t, root, geometry, cuts)
            for row, slow in zip(report['chunks'], ledger):
                assert row['hc_dropped_original_chars'] == slow['coupled_dropped_original_chars']
                assert row['hb_dropped_original_chars'] == slow['separated_dropped_original_chars']
                assert row['hc_dropped_original_bits'] == slow['coupled_dropped_original_bits']
                assert row['hb_dropped_original_bits'] == slow['separated_dropped_original_bits']
                chunk = row['chunk']
                start = row['common_support_start']
                a = [u.symbol for c, u in coupled if c == chunk and u.start >= start]
                b = [u.symbol for c, u in separated if c == chunk and u.start >= start]
                assert row['common_complete_units_content_equal'] == (a == b)
                left = [u for c, u in coupled if c == chunk]
                right = [u for c, u in separated if c == chunk]
                # Compare the common original support after possibly unequal trims.
                bad = []
                for u in left:
                    for v in right:
                        x, y = max(u.start, v.start), min(u.stop, v.stop)
                        if x < y and u != v:
                            bad.append((x, y))
                assert row['common_support_partition_disagreement_chars'] == prod.union_size(bad)
            if not cuts:
                assert report['common_partition_union_chars'] == 0
                assert all(r['common_complete_units_content_equal'] for r in report['chunks'])


def tiny_binding(tmp_path):
    text = '(01)(111)0'
    g = exact_graph(text)
    folder = tmp_path/'retained'
    state = folder/'states/G_exact.bin'
    atomic(state, g.encode(source.CODEC_LIMIT))
    manifest = folder/'manifest.json'
    atomic(manifest, dict(artifacts={'states/G_exact.bin': sha(state)}))
    out, passes = literal_next(text, 0, source.GEOMETRY)
    history = folder/'history.json'
    def row(depth, word, records):
        return dict(depth=depth, structural=len(word), observable=sum(c in '01' for c in word),
                    ones=word.count('1'), terminal_preview='0', passes=records)
    atomic(history, [row(23, text, []), row(24, out, passes)])
    return dict(b23_manifest=str(manifest), b23_manifest_sha256=sha(manifest),
                b23_state=str(state), b23_state_sha256=sha(state),
                history=str(history), history_sha256=sha(history))


def test_source_binding_checks_identity_and_complete_passes(tmp_path):
    binding = tiny_binding(tmp_path)
    first = source.source_states(binding, tmp_path/'bound')
    assert source.source_states(binding, tmp_path/'bound') == first
    assert [r['depth'] for r in first] == [23, 24]
    assert [c['kind'] for c in first[1]['copy_maps']] == [1, 2]
    assert all(c['proof'] == 'same-predecessor-node-in-construction-arena' for c in first[1]['copy_maps'])
    assert not any(r['snapshot_payload_reads'] for r in first)
    bad = dict(binding, b23_state_sha256='0'*64)
    with pytest.raises(ValueError, match='mismatch'):
        source.source_states(bad, tmp_path/'other')


def test_copy_map_is_bounded_and_keeps_occurrence_coordinates():
    events = np.array([(2, 5, 1, 3, 1, 0, 1, 0, 0),
                       (12, 15, 7, 9, 1, 0, 1, 0, 0),
                       (8, 13, 5, 7, 2, 0, 1, 0, 0),
                       (30, 35, 15, 18, 2, 0, 1, 0, 0)], dtype=np.int64)
    mapped = prod.event_lineage(events, 24, dict(chars=10, bits=6))
    assert list(mapped[:, 0]) == [1, 2, 0, 0]
    assert list(mapped[1, 1:]) == [0, 3, 0, 2]
    assert not np.any(prod.event_lineage(events, 23)[:, 0])


def test_rank_keys_and_resource_stop_are_roundtrip_stable(tmp_path):
    payload = dict(rank_counts={str(k): 2 for k in (1, 2, 10, 16, 32)})
    atomic(tmp_path/'p.json', payload)
    assert digest(read(tmp_path/'p.json')) == digest(payload)
    clock = cli.RunBudget(tmp_path, seconds=-1)
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        clock.sample()


def test_worker_checkpoint_tamper_and_worker_equivalence(tmp_path):
    from v2.predictive_growth.runtime import schedule
    t = core.Trace()
    original = t.from_text('((01)(111))0'*16)
    out = t.advance(original, 4)
    trace = tmp_path/'trace.bin'
    atomic(trace, source.encode_trace(t, [original, out]))
    payloads = []
    for workers in (1, 4):
        base = tmp_path/f'w{workers}'
        base.mkdir()
        tasks = [dict(folder=str(base/f'row{i}'), identity='fixture', kind='order', key=f'fixture-{i}',
                      trace=str(trace), trace_sha256=sha(trace), ell=8, phase=i, ownership='right',
                      horizon=4, depth=23, seconds=120) for i in range(4)]
        clock = cli.RunBudget(base, seconds=120, rss_limit=cli.RSS_LIMIT)
        schedule(cli.worker, tasks, workers, clock, 'synthetic worker equivalence')
        receipts = [cli.checkpoint(task['folder'], 'fixture') for task in tasks]
        payloads.append([r['payload'] for r in receipts])
        if workers == 1:
            p = base/'row0/events.npy'
            p.write_bytes(p.read_bytes()+b'x')
            with pytest.raises(ValueError, match='Changed job artifact'):
                cli.checkpoint(base/'row0', 'fixture')
    assert payloads[0] == payloads[1]


def test_tiny_complete_pipeline_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'BINDING', tiny_binding(tmp_path))
    monkeypatch.setattr(prod, 'ELL', (8,))
    monkeypatch.setattr(prod, 'PHASES', (0, 1))
    monkeypatch.setattr(source, 'HORIZONS', (1, 2))
    run = tmp_path/'run'
    run.mkdir()
    cli.execute(run, 2, 'run')
    summary = read(run/'summary.json')
    assert len(summary['ordered_rows']) == 2*1*2*2*2*4
    assert len(summary['hybrid_rows']) == 2*1*2*2
    assert summary['outcome'] == cli.OUTCOME
    before = sha(run/'manifest.json')
    cli.execute(run, 1, 'run')
    assert sha(run/'manifest.json') == before
    check_manifest(run)


def test_real_defaults_and_no_implicit_execution():
    assert prod.ELL == tuple(1 << k for k in range(20, 37, 2))
    assert source.HORIZONS == (1, 2, 4, 8, 16, 32)
    assert cli.preflight()['compiled_fixture_match']
    with pytest.raises(SystemExit):
        cli.main(['--stage', 'run', '--run-dir', 'never-create-this-directory'])
