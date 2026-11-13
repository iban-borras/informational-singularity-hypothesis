import copy
from dataclasses import asdict
import itertools
import json

import pytest

from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth import exact_context_compaction as cc
from v2.predictive_growth.operation_state_quotient import normalize
from v2.predictive_growth.historical_symbolic_preflight import preflight
from v2.predictive_growth.symbolic_context_evaluation import literal_h


def exact(text):
    g = graph.Graph()
    atoms = {c:g.add(graph.RUN, (1, int(c))) if c in '01' else
             g.add(graph.OPEN if c == '(' else graph.CLOSE) for c in '01()'}
    g.root = g.join([atoms[c] for c in text])
    return g


def expand(g):
    words = {}
    for i in g.order():
        tag, data = g.nodes[i]
        words[i] = (words[data[0]]+words[data[1]] if tag == graph.CONCAT else
                    str(int(data[1] > 0))*data[0] if tag == graph.RUN else
                    {graph.EMPTY:'', graph.OPEN:'(', graph.CLOSE:')'}[tag])
    return words[g.root]


def admitted(g):
    payload = g.encode(cc.BYTE_LIMIT)
    rec = dict(state_bytes=len(payload), state_sha256=sym.digest(payload),
               summary=asdict(g.summaries[g.root]))
    row, result = preflight(payload, rec)
    assert row['accepted_state']
    return result


def witness(direction):
    g = graph.Graph()
    x, y, z = g.add(graph.RUN, (1, 0)), g.add(graph.RUN, (1, 1)), g.add(graph.OPEN)
    left = g.cat(g.cat(x, y), z)
    right = g.cat(x, g.cat(y, z))
    a, b = (right, left) if direction == 'left' else (left, right)
    g.root = g.join([a, g.add(graph.CLOSE), b])
    return g


def test_exhaustive_word_equivalence_and_encoder_cost():
    for n in range(5):
        for letters in itertools.product('01()', repeat=n):
            text = ''.join(letters)
            source = exact(text)
            e = normalize(source, 'E')
            assert cc.verify_e(source, e)['status'] == 'verified'
            out, proof = cc.compact(e)
            encoded = out.encode(cc.BYTE_LIMIT)
            # Serialized proof is checked, not just the producer's objects.
            cc.verify_local(e, json.loads(sym.wire(proof)), encoded)
            assert expand(out) == text
            payload = admitted(out)
            metric = cc.costs(out, compare_payload=payload)
            assert metric['hypothetical_symbolic_bytes'] == len(payload)
            assert not metric['violations']


@pytest.mark.parametrize('direction', ['left', 'right'])
def test_both_reassociation_rules_reuse_existing_roots(direction):
    source = witness(direction)
    out, proof = cc.compact(source)
    result = cc.verify_local(source, proof, out.encode(cc.BYTE_LIMIT))
    assert result['rules'][direction] > 0
    assert len(out.order()) < len(source.order())
    assert expand(out) == expand(source)


@pytest.mark.parametrize('geometry', [(5, 3, 1), (13, 5, 2), (8, 5, 4)])
def test_compaction_preserves_input_dispatch_and_literal_h(geometry):
    texts = [''.join(t) for n in range(5) for t in itertools.product('01()', repeat=n)]
    texts += ['(0000)1(1111)0(01)', ')01(()001111)01', '((01)1)0(10101)(11)']
    for text in texts:
        source = exact(text)
        out, _ = cc.compact(normalize(source, 'E'))
        assert cc.input_cuts(source, geometry) == cc.input_cuts(out, geometry)
        root = out.hybrid(out.root, *geometry)
        out.root = root
        assert expand(out) == literal_h(text, geometry)[0]


def test_e_collapses_homogeneous_subtrees_without_mixing_words():
    source = exact('0'*16+'1'*16+'(01)(10)')
    e = normalize(source, 'E')
    cc.verify_e(source, e)
    assert expand(e) == expand(source)
    assert len(e.order()) < len(source.order())
    assert all(not (t == graph.RUN and 0 < d[1] < d[0]) for t,d in e.nodes)


def test_equal_counts_do_not_prove_equal_words():
    a, b = exact('(01)'), exact('(10)')
    assert a.summaries[a.root] == b.summaries[b.root]
    with pytest.raises(ValueError, match='E summary mismatch'):
        cc.verify_e(a, b)


@pytest.mark.parametrize('damage', ['rule', 'root', 'coverage', 'order', 'image', 'forward', 'payload'])
def test_tampered_local_proof_rejected(damage):
    source = witness('left')
    out, proof = cc.compact(source)
    proof = copy.deepcopy(proof)
    encoded = out.encode(cc.BYTE_LIMIT)
    if damage == 'rule':
        next(r for r in proof['images'] if r[2] == 'left')[2] = 'join'
    elif damage == 'root':
        proof['root'] = 0
    elif damage == 'coverage':
        proof['images'].pop()
    elif damage == 'order':
        proof['images'][0], proof['images'][1] = proof['images'][1], proof['images'][0]
    elif damage == 'image':
        proof['images'][-1][1] = 0
    elif damage == 'forward':
        proof['nodes'][-1] = graph.CONCAT, (len(proof['nodes']), 0)
    else:
        encoded = encoded[:-1]+bytes([encoded[-1]^1])
    with pytest.raises(ValueError):
        cc.verify_local(source, proof, encoded)


def test_cost_counter_reports_rejected_sizes_without_admitting(monkeypatch):
    g = witness('left')
    monkeypatch.setattr(sym, 'MAX_BYTES', 20)
    monkeypatch.setattr(sym, 'MAX_NODES', 3)
    metric = cc.costs(g)
    assert set(metric['violations']) == {'bytes', 'nodes'}
    assert metric['cost_only'] and not metric['predictive_state_admitted']


def test_long_homogeneous_word_is_never_expanded():
    g = graph.Graph()
    g.root = g.add(graph.RUN, (10**12, 0))
    out, proof = cc.compact(g)
    cc.verify_local(g, proof, out.encode(cc.BYTE_LIMIT))
    assert cc.costs(out)['hypothetical_symbolic_bytes'] < 100


@pytest.mark.parametrize('operation', ['compact', 'costs', 'input_cuts'])
def test_guards_are_errors_not_scientific_negatives(operation):
    def stop():
        raise TimeoutError('test budget')
    g = exact('(01)')
    with pytest.raises(TimeoutError):
        if operation == 'input_cuts':
            cc.input_cuts(g, (5,3,1), stop)
        else:
            getattr(cc, operation)(g, stop)
