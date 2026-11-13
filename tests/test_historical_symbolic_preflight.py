from dataclasses import asdict
import itertools

import pytest

from v2.predictive_growth import operation_state_graph as old
from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.historical_symbolic_preflight import preflight


def source(text):
    g = old.Graph()
    parts = [g.add(old.RUN, (1, int(c))) if c in '01' else
             g.add(old.OPEN if c == '(' else old.CLOSE) for c in text]
    g.root = g.join(parts)
    return packed(g)


def packed(g):
    data = g.encode(16 << 20)
    return data, dict(state_bytes=len(data), state_sha256=sym.digest(data),
                      summary=asdict(g.summaries[g.root]))


def literal(g, i):
    tag, data = g.nodes[i]
    if tag == sym.CONCAT:
        return literal(g, data[0])+literal(g, data[1])
    if tag == sym.RUN:
        return str(data[0])*data[1]
    return {sym.EMPTY:'', sym.OPEN:'(', sym.CLOSE:')'}[tag]


def test_exhaustive_tiny_complete_word_semantics():
    for n in range(5):
        for chars in itertools.product('01()', repeat=n):
            word = ''.join(chars)
            report, data = preflight(*source(word))
            assert report['accepted_state'] and report['conversion_complete']
            g = sym.decode(data)
            assert literal(g, g.root) == word
            assert report['candidate_bytes'] == len(data)


def test_sharing_and_long_runs_preserved_without_expansion():
    g = old.Graph()
    seed = g.join([g.add(old.OPEN), g.add(old.RUN, (10**12, 10**12)), g.add(old.CLOSE)])
    g.root = g.cat(seed, seed)
    report, data = preflight(*packed(g))
    out = sym.decode(data)
    assert out.nodes[out.root][1][0] == out.nodes[out.root][1][1]
    assert report['symbolic_summary']['chars'] == 2*(10**12+2)
    assert report['candidate_bytes'] < 200


@pytest.mark.parametrize('tag,data', [(old.RUN, (3, 1)),
    (old.OPAQUE, old.op.join(old.op.token_summary('('), old.op.run_summary(3, 1)))])
def test_lossy_source_rejected(tag, data):
    g = old.Graph()
    g.root = g.add(tag, data)
    with pytest.raises(ValueError, match='source is not exact'):
        preflight(*packed(g))


def test_byte_cap_is_measured_not_bypassed(monkeypatch):
    monkeypatch.setattr(sym, 'MAX_BYTES', 40)
    report, data = preflight(*source('(0101)'))
    assert data is None and report['conversion_complete']
    assert report['candidate_bytes'] > 40 and not report['accepted_state']
    assert report['obstruction'] == 'B6y: state byte ceiling'


def test_node_cap_reports_partial_conversion(monkeypatch):
    monkeypatch.setattr(sym, 'MAX_NODES', 5)
    report, data = preflight(*source('(0101)'))
    assert data is None and not report['conversion_complete']
    assert report['converted_source_nodes'] < report['source_reachable_nodes']
    assert report['temporary_nodes'] == 5 and 'candidate_bytes' not in report
    assert report['obstruction'] == 'B6y: temporary node ceiling'


def test_height_cap_not_misreported_as_admission(monkeypatch):
    monkeypatch.setattr(sym, 'MAX_HEIGHT', 2)
    report, data = preflight(*source('(0101)'))
    assert data is None and not report['conversion_complete']
    assert report['obstruction'] == 'B6y: structural size/height ceiling'


@pytest.mark.parametrize('mode', ['hash', 'bytes', 'summary', 'payload'])
def test_corruption_or_false_receipt_stops(mode):
    payload, receipt = source('(01)')
    if mode == 'hash':
        receipt['state_sha256'] = '0'*64
    elif mode == 'bytes':
        receipt['state_bytes'] += 1
    elif mode == 'summary':
        receipt['summary']['bits'] += 1
    else:
        payload = payload[:-1]+bytes([payload[-1]^1])
    with pytest.raises(ValueError, match='receipt'):
        preflight(payload, receipt)


def test_guard_failure_is_not_scientific_negative():
    def guard():
        raise TimeoutError('budget')
    with pytest.raises(TimeoutError):
        preflight(*source('(01)'), guard=guard)
