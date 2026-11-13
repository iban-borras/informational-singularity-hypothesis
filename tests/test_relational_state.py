from copy import deepcopy
from itertools import product
import json

import pytest

from v2.predictive_growth import relational_state as rel
from v2.predictive_growth import cut_response_state as old
from v2.predictive_growth import cut_response_oracle as literal
from v2.predictive_growth.boundary_memory import initial_state


def trace(text, halo, geometry, steps):
    state = rel.from_interval(initial_state(text, halo))
    rows, events, schedule = [], [], []
    for h in range(steps+1):
        state = rel.decode(rel.encode(state))
        rows.append(dict(state=state, bits=rel.bit_values(state), events=events,
                         brackets=rel.brackets(state), schedule=schedule))
        if h < steps:
            state, events, schedule = rel.hybrid(state, geometry)
    return rows


@pytest.mark.parametrize('template', ['xxxx', '(xx)xx', '((x)xx)', '(x(x)xx)', 'x(xx)x'])
@pytest.mark.parametrize('geometry', [(64, 5, 1), (7, 5, 2), (64, 4, 3), (64, 64, 1)])
def test_complete_literal_classes_at_every_horizon(template, geometry):
    for halo in (0, 1):
        classes = {}
        for assignment in product('01', repeat=template.count('x')):
            values = iter(assignment)
            text = ''.join(next(values) if c == 'x' else c for c in template)
            packed = rel.encode(rel.from_interval(initial_state(text, halo)))
            classes.setdefault(packed, []).append(text)
        for members in classes.values():
            predicted = trace(members[0], halo, geometry, 4)
            truths = [literal.trace(text, geometry, 4) for text in members]
            for text in members[1:]:
                assert trace(text, halo, geometry, 4) == predicted
            for h, row in enumerate(predicted):
                for truth in truths:
                    assert rel.size(row['state']) == len(truth[h]['word'])
                    assert row['brackets'] == truth[h]['brackets']
                    assert row['schedule'] == truth[h]['schedule']
                bits = [[p, sorted({int(t[h]['word'][p]) for t in truths})]
                        for p,c in enumerate(truths[0][h]['word']) if c in '01']
                assert row['bits'] == bits
                for i, event in enumerate(row['events']):
                    assert event['values'] == sorted({t[h]['events'][i]['values'][0] for t in truths})
                    assert {k:v for k,v in event.items() if k != 'values'} == {
                        k:v for k,v in truths[0][h]['events'][i].items() if k != 'values'}


@pytest.mark.parametrize('radius', [0, 1, 4, 16, 64])
def test_recovers_E_without_revealing_initial_order(radius):
    words = ['(('+'1'*(radius+1)+')'+'1'*radius+q+'1'*radius+')' for q in ('01','10')]
    geometry = (3*radius+8, 2*radius+5, 1)
    a,b = [trace(w, radius, geometry, 4) for w in words]
    assert a == b
    assert a[2]['events'][0]['values'] == [0]
    state = initial_state(words[0], radius)
    for _ in range(2):
        state, events, _ = old.hybrid(state, geometry)
    assert events[0]['values'] == [0,1]


def test_copy_identity_is_not_independent_cardinality():
    def response(second):
        state = dict(blocks=[[2,1]], word=[['p','(',0], ['s',0,0,1],
                    ['s',0,second,second+1], ['p',')',3]])
        return rel.hybrid(state, (64,64,1))[1][0]['values']
    assert response(0) == [0,1]
    assert response(1) == [0]
    assert rel.union([[0,0,3],[0,2,4],[0,0,1],[1,0,1]]) == [[0,0,4],[1,0,1]]


def test_multiple_blocks_and_expression_recombination():
    blocks = [[4,1],[3,1]]
    a = rel.conjunction([[0,0,2],[0,1,3],[1,0,1]], blocks)
    assert a[0] == 'a'
    assert rel.conjunction(a[1]+[[0,3,4]], blocks) == ['k',0,1]
    state = dict(blocks=blocks, word=[['p','(',0],a,['a',[[0,3,4]]],['p',')',9]])
    assert rel.hybrid(state,(64,64,1))[1][0]['values'] == [0]


@pytest.mark.parametrize('text', ['', '()', ')(', '(0)'*3, '((01))', '0)1(('])
def test_lossless_and_unbalanced_words(text):
    rows = trace(text,-1,(5,4,2),4)
    truth = literal.trace(text,(5,4,2),4)
    for row,actual in zip(rows,truth):
        assert row['bits'] == [[p,[int(c)]] for p,c in enumerate(actual['word']) if c in '01']
        assert row['events'] == actual['events']


def test_codec_and_input_rejection():
    state = rel.from_interval(initial_state('((1)01)',0))
    packed = rel.encode(state)
    assert rel.encode(rel.decode(packed)) == packed
    for bad in (packed[:-1], packed+b' ', b'wrong', rel.MAGIC+json.dumps(state).encode()):
        with pytest.raises((ValueError, json.JSONDecodeError)):
            rel.decode(bad)
    for mutate in (lambda s:s['blocks'].__setitem__(0,[2,3]),
                   lambda s:s['word'].append(['s',0,0,3]),
                   lambda s:s['word'].append(['k',True,1]),
                   lambda s:s.update(extra=1)):
        bad=deepcopy(state); mutate(bad)
        with pytest.raises(ValueError): rel.encode(bad)
    with pytest.raises(ValueError): rel.from_interval([['r',2,0,1]])
    with pytest.raises(rel.ResourceLimit): rel.encode(dict(blocks=[],word=[['k',1,4097]]))
    with pytest.raises(ValueError): rel.hybrid(state,(0,4,1))
    with pytest.raises(ValueError): rel.hybrid(state,(8,4,4))
    def stop(): raise RuntimeError('guard')
    with pytest.raises(RuntimeError,match='guard'): rel.hybrid(state,(8,4,1),stop)
