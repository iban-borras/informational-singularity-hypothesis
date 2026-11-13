import json
import random

import numpy as np
import pytest

from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import operation_state as op
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import transformed_order as literal_core
from v2.predictive_growth import transformed_order_cases as cases
from v2.predictive_growth import transformed_order_source as source
from v2.predictive_growth import transformed_order_verify as oracle
from v2.predictive_growth.ordered_provenance import CapabilityLimit
from v2.predictive_growth.runtime import canonical


def fixture(text='((11)(01))'):
    p = interval.Demand()
    s = p.source(cases.word(p.g, text), 'S', 2**32+7, 2**32+9)
    return p, s


def fold_text(text):
    result = op.Summary()
    for c in text:
        result = op.join(result, op.token_summary(c) if c in '()' else op.run_summary(1, int(c)))
    return result


@pytest.mark.parametrize('seed', range(5))
def test_packed_content_every_node_and_subinterval_against_literal_text(seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('()01') for _ in range(35))
    p, v = fixture(text)
    a = source.Arena(p.encode([v]))
    for i, summary in enumerate(p.g.summaries):
        assert a.g.summaries[i] == summary
    for lo in range(len(text)+1):
        for hi in range(lo, len(text)+1):
            row = a.fragment(v, lo, hi)
            expected = fold_text(text[lo:hi])
            nums = [getattr(expected, key) for key in op.Summary.__dataclass_fields__]
            nums[-2:] = [op.PARENS.index(x) for x in nums[-2:]]
            assert list(row[:12]) == nums
            assert bool(row[source.EMPTY_PAIR]) == ('()' in text[lo:hi])
    for i in range(len(text)+1):
        assert a.rank(v, i) == sum(c in '01' for c in text[:i])
    total = sum(c in '01' for c in text)
    for k in range(total+1):
        boundary = a.bit_boundary(v, k)
        expected = 0 if k == 0 else len(text) if k == total else [i+1 for i, c in enumerate(text) if c in '01'][k-1]
        assert boundary == expected


@pytest.mark.parametrize('text', ('((11)(01))', '(11)'*5, '0(1)(00)1', '(()1)', '()0'))
def test_fast_preimages_match_complete_literal_ancestry_for_every_query(text):
    p, s = fixture(text)
    x = p.prune(s, 'P1')
    y = p.prune(x, 'P2')
    h = p.hybrid(s, (15, 8, 2), 'H-active')
    h2 = p.hybrid(h, (14, 7, 2), 'H-again')
    target = p.concat(p.slice(y, 0, p.size(y)), p.literal('1', 'state'))
    unknown = p.unknown(s, 'unknown-test')
    payload = p.encode([s, x, y, h, h2, target, unknown])
    a, reader = source.Arena(payload), oracle.Reader(payload)
    slow, fast = literal_core.Queries(p), source.Queries(a)
    for v in a.roots:
        for lo in range(p.size(v)+1):
            for hi in range(lo, p.size(v)+1):
                c = fast.certificate(v, lo, hi)
                assert canonical(c) == canonical(slow.certificate(v, lo, hi))
                oracle.equal(oracle.certificate(reader, c['expression']), c)


def test_all_synthetic_case_arenas_and_saved_event_responses():
    for kind in cases.KINDS:
        payload, result = cases.build(kind, 1)
        a = source.Arena(payload)
        q = source.Queries(a)
        for piece in result['pieces']:
            c = piece['certificate']
            e = c['expression']
            assert canonical(q.certificate(e['view'], *e['query_chars'])) == canonical(c)
        response = result['response']
        assert source.certify_event(a, response['view'], response['event']) == response['result']


@pytest.mark.parametrize('damage', ('rank', 'value', 'bit', 'bounds'))
def test_response_tamper_rejected(damage):
    p, v = fixture()
    a = source.Arena(p.encode([v]))
    e = [0, 10, 0, 4, 2, 0]
    e[dict(rank=4, value=5, bit=2, bounds=1)[damage]] += 1
    with pytest.raises(ValueError):
        source.certify_event(a, v, e)


@pytest.mark.parametrize('text', ('(1)(1)', '(()1)', '(11', '11)', '()'))
def test_response_rejects_empty_nonprimitive_and_unbalanced(text):
    p, v = fixture(text)
    with pytest.raises(ValueError):
        source.certify_event(source.Arena(p.encode([v])), v,
                             [0, len(text), 0, sum(c in '01' for c in text), 2, 1])


def test_large_logical_source_full_preimage_does_not_enumerate_leaves():
    p = interval.Demand()
    node = cases.word(p.g, '(11)')
    for _ in range(32):
        node = p.g.cat(node, node)
    s = p.source(node, 'S')
    x = p.prune(s, 'large-P')
    a = source.Arena(p.encode([s, x]))
    q = source.Queries(a, limit=500)
    c = q.certificate(x, 0, a.size(x))
    assert c['physical_class'] == 'A' and c['flags'] == ('collapse',)
    assert c['ancestor_hulls'] == (('S', 0, 4*2**32),)
    assert c['chars'] == 2**32 and c['operations'] == ('large-P',)
    assert q.states < 100
    assert source.certify_event(a, s, [4*2**32-4, 4*2**32, 2*2**32-2, 2*2**32, 1, 1])['bits'] == 2


def test_piece_partition_covers_all_chars_bits_and_keeps_orphans():
    p, v = fixture('((010)11)0))')
    a = source.Arena(p.encode([v]))
    rows = source.physical_pieces(a, v, 2)['pieces']
    assert [r['bits'] for r in rows] == [2, 2, 2]
    assert rows[0]['certificate']['expression']['query_chars'][0] == 0
    assert rows[-1]['certificate']['expression']['query_chars'][1] == a.size(v)
    assert sum(r['certificate']['chars'] for r in rows) == a.size(v)
    for left, right in zip(rows, rows[1:]):
        assert left['certificate']['expression']['query_chars'][1] == right['certificate']['expression']['query_chars'][0]
        assert left['bit_stop'] == right['bit_start']


def test_query_state_cap_stops_not_truncates():
    p, v = fixture()
    target = p.prune(v, 'P1')
    a = source.Arena(p.encode([v, target]))
    with pytest.raises(CapabilityLimit, match='query-state'):
        source.physical_pieces(a, target, 1, limit=1)


@pytest.mark.parametrize('damage', ('opaque', 'forward', 'mixed', 'overflow', 'negative'))
def test_invalid_numeric_content_is_not_accepted(damage):
    p, v = fixture()
    value = json.loads(p.encode([v]))
    if damage == 'opaque':
        value['graph'][1] = [4, [1, 0]]
    elif damage == 'forward':
        value['graph'][-1] = [5, [len(value['graph']), 0]]
    elif damage == 'mixed':
        value['graph'][1] = [3, [3, 1]]
    elif damage == 'negative':
        value['graph'][1] = [3, [-1, 0]]
    else:
        value['graph'] = [[0, None], [3, [2**62, 0]], [5, [1, 1]]]
    with pytest.raises(ValueError):
        source.Arena(canonical(value))


def test_no_score_or_fit_entry_point_and_core_source_unchanged():
    assert not hasattr(source, 'score') and not hasattr(source, 'fit')
    assert source.Queries.__bases__ == (literal_core.Queries,)


def event_row(text, lo, hi, rank, value, previous=None):
    ba, bb = (sum(c in '01' for c in text[:x]) for x in (lo, hi))
    return [lo, hi, ba, bb, rank, value, 1,
            lo-(previous[1] if previous else 0), ba-(previous[3] if previous else 0)]


def test_exact_operational_counterparts_and_phase_censoring_are_separate():
    p, s = fixture('(11)(00)')
    target = p.concat(s, s)
    a = source.Arena(p.encode([s, target]))
    src = np.array([event_row('(11)(00)', 0, 4, 1, 1),
                    event_row('(11)(00)', 4, 8, 1, 0, [0, 4, 0, 2])], np.int64)
    rows, previous = [], None
    text = '(11)(00)'*2
    for j in range(4):
        row = event_row(text, 4*j, 4*j+4, 1, int(j % 2 == 0), previous)
        rows.append(row)
        previous = row
    tgt = np.array(rows, np.int64)
    bound = source.bind_events(a, target, tgt, s)
    assert bound['classes'].tolist() == [0]*4
    assert bound['response_rows_verified'] == 4
    ledger = source.counterparts(src, tgt, bound)
    assert ledger['indices'].tolist() == [0, 1, 0, 1]
    assert ledger['status'].tolist() == [0]*4
    censored = source.counterparts(src[:1], tgt, bound)
    assert censored['indices'].tolist() == [0, -1, 0, -1]
    assert censored['status'].tolist() == [0, 3, 0, 3]
    assert np.array_equal(tgt, rows)


def test_complete_transformed_event_never_gets_a_representative_copy_match():
    p, s = fixture('((11)(11))')
    target = p.prune(s, 'P1')
    a = source.Arena(p.encode([s, target]))
    source_events = np.array([event_row('((11)(11))', 0, 10, 2, 1)], np.int64)
    target_events = np.array([event_row('(11)', 0, 4, 1, 1)], np.int64)
    bound = source.bind_events(a, target, target_events, s)
    assert bound['classes'].tolist() == [1]
    assert bound['flags'].tolist() == [1]
    assert bound['counterpart_keys'].tolist() == [[-1]*6]
    result = source.counterparts(source_events, target_events, bound)
    assert result['indices'].tolist() == [-1] and result['status'].tolist() == [1]


def test_unknown_events_have_response_proof_but_no_closed_copy_counterpart():
    p, s = fixture('(11)')
    unknown = p.unknown(s, 'missing-lineage')
    a = source.Arena(p.encode([s, unknown]))
    events = np.array([event_row('(11)', 0, 4, 1, 1)], np.int64)
    bound = source.bind_events(a, unknown, events, s)
    assert bound['classes'].tolist() == [2] and bound['flags'].tolist() == [4]
    assert source.counterparts(events, events, bound)['status'].tolist() == [2]


@pytest.mark.parametrize('damage', ('gap', 'order', 'rank', 'dtype', 'shape'))
def test_event_binding_does_not_accept_tamper_or_silently_drop_rows(damage):
    p, s = fixture('(11)(11)')
    a = source.Arena(p.encode([s]))
    events = np.array([event_row('(11)(11)', 0, 4, 1, 1),
                       event_row('(11)(11)', 4, 8, 1, 1, [0, 4, 0, 2])], np.int64)
    if damage == 'gap':
        events[1, 7] += 1
    elif damage == 'order':
        events = events[::-1]
    elif damage == 'rank':
        events[1, 4] += 1
    elif damage == 'dtype':
        events = events.astype(np.int32)
    else:
        events = events[:, :6]
    with pytest.raises(ValueError):
        source.bind_events(a, s, events, s)
