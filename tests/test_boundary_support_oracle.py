from copy import deepcopy
from itertools import product

import pytest

from v2.predictive_growth import boundary_support_oracle as oracle
from v2.predictive_growth import cut_response_oracle as literal
from v2.predictive_growth import cut_response_state as predictor


def _signature(text, halo):
    if halo == -1:
        return text
    result, pos = [], 0
    while pos < len(text):
        if text[pos] in '()':
            result.append(text[pos])
            pos += 1
            continue
        end = pos
        while end < len(text) and text[end] in '01':
            end += 1
        bits = text[pos:end]
        if len(bits) <= 2*halo:
            result.append(bits)
        else:
            result.append((bits[:halo], bits[len(bits)-halo:] if halo else '',
                           len(bits), bits[halo:len(bits)-halo if halo else len(bits)].count('0')))
        pos = end
    return tuple(result)


@pytest.mark.parametrize('template', ['xxxxxx', '(xxx)xxx', 'x(xx)x(xx)'])
@pytest.mark.parametrize('halo', [-1, 0, 1, 2, 3])
def test_marginal_formula_against_complete_literal_classes(template, halo):
    positions = [i for i, c in enumerate(template) if c == 'x']
    classes = {}
    for assignment in product('01', repeat=len(positions)):
        text = list(template)
        for pos, value in zip(positions, assignment):
            text[pos] = value
        text = ''.join(text)
        classes.setdefault(_signature(text, halo), []).append(text)
    for members in classes.values():
        initial = oracle.initial_class(members[0], halo)
        for selected in range(1, 1 << len(positions)):
            support = sum(1 << pos for j, pos in enumerate(positions) if selected & (1 << j))
            expected = sorted({int(all(word[pos] == '1' for j, pos in enumerate(positions)
                                       if selected & (1 << j))) for word in members})
            assert oracle.class_values(support, initial) == expected


@pytest.mark.parametrize('geometry', [(64, 5, 1), (5, 8, 1), (64, 4, 3), (64, 6, 3)])
def test_trace_against_independent_literal_oracle(geometry):
    for size in range(5):
        for chars in product('01()', repeat=size):
            text = ''.join(chars)
            result = oracle.trace(text, geometry, 4)
            expected = literal.trace(text, geometry, 4)
            for row, reference in zip(result, expected):
                plain = {k: v for k, v in row.items() if k != 'bit_supports'}
                plain['events'] = [{k: v for k, v in e.items() if k != 'support'}
                                   for e in row['events']]
                assert plain == reference
                for pos, support in row['bit_supports']:
                    assert support
                    assert row['word'][pos] == str(int(all(
                        text[i] == '1' for i in range(len(text)) if support & (1 << i))))


def test_copied_positions_are_one_variable_and_joint_events_are_not_independent():
    initial = oracle.initial_class('01', 0)
    assert oracle.class_values((1 << 0) | (1 << 0), initial) == [0, 1]
    assert oracle.class_values((1 << 0) | (1 << 1), initial) == [0]
    # Both singletons allow 1 marginally, but the class cannot make both 1.
    assert oracle.class_values(1 << 1, initial) == [0, 1]


def test_interval_excess_is_not_initial_class_ambiguity():
    geometry = (8, 5, 1)
    inputs = ('((1)01)', '((1)10)')
    assert predictor.encode(predictor.from_text(inputs[0], 0)) == predictor.encode(
        predictor.from_text(inputs[1], 0))
    for text in inputs:
        state = predictor.from_text(text, 0)
        for _ in range(2):
            state, events, _ = predictor.hybrid(state, geometry)
        actual = oracle.trace(text, geometry, 2)[2]['events'][0]
        assert actual['values'] == [0]
        assert oracle.class_values(actual['support'], oracle.initial_class(text, 0)) == [0]
        assert events[0]['values'] == [0, 1]


def test_real_ambiguity_at_horizon_three():
    geometry = (128, 8, 5)
    left, right = '(11((11))0011)', '(11((11))0101)'
    assert oracle.initial_class(left, 1) == oracle.initial_class(right, 1)
    values = []
    for text in (left, right):
        events = oracle.trace(text, geometry, 3)[3]['events']
        event = next(e for e in events if e['kept'] and e['chunk'] == 3)
        assert oracle.class_values(event['support'], oracle.initial_class(text, 1)) == [0, 1]
        values.append(event['values'][0])
    assert values == [1, 0]


@pytest.mark.parametrize('radius', [0, 1, 2, 3, 8, 16, 64])
def test_excess_family_target_covers_the_complete_unknown_middle(radius):
    words = ['(('+'1'*(radius+1)+')'+'1'*radius+middle+'1'*radius+')'
             for middle in ('01', '10')]
    initial = oracle.initial_class(words[0], radius)
    assert initial == oracle.initial_class(words[1], radius)
    geometry = (3*radius+8, 2*radius+5, 1)
    for text in words:
        rows = oracle.trace(text, geometry, 2)
        assert len(rows[1]['word']) == geometry[1]
        event, = rows[2]['events']
        assert event['kept'] and event['values'] == [0]
        assert event['support'] == initial['bits']
        assert oracle.class_values(event['support'], initial) == [0]


@pytest.mark.parametrize('text,geometry,horizons', [
    ('', (64, 5, 1), 0), (')(', (2, 4, 1), 6),
    ('(0)'*3, (64, 4, 3), 2), ('('*8+'01'+')'*8, (128, 128, 1), 9),
])
def test_directed_deep_and_unbalanced_supports(text, geometry, horizons):
    rows = oracle.trace(text, geometry, horizons)
    for row in rows:
        for event in row['events']:
            selected = [text[i] for i in range(len(text)) if event['support'] & (1 << i)]
            assert selected and set(selected) <= {'0', '1'}
            assert event['values'] == [int('0' not in selected)]


def test_geometry_and_class_validation():
    for geometry in ((0, 2, 1), (1, 2, 2), (True, 2, 1), [1, 2], '123'):
        with pytest.raises(ValueError):
            oracle.trace('01', geometry, 1)
    initial = oracle.initial_class('(01)', 0)
    for support in (0, 1, -1, True):
        with pytest.raises(ValueError):
            oracle.class_values(support, initial)
    invalid = deepcopy(initial)
    invalid['blocks'].append(invalid['blocks'][0])
    with pytest.raises(ValueError):
        oracle.class_values(2, invalid)
    invalid = deepcopy(initial)
    invalid['blocks'] = []
    with pytest.raises(ValueError):
        oracle.class_values(2, invalid)
    invalid = deepcopy(initial)
    invalid['blocks'][0][1] = 3
    with pytest.raises(ValueError):
        oracle.class_values(2, invalid)


def test_caps_and_guard():
    with pytest.raises(oracle.ResourceLimit):
        oracle.initial_class('1'*4097, 0)
    with pytest.raises(oracle.ResourceLimit):
        oracle.initial_class('01', 129)
    with pytest.raises(oracle.ResourceLimit):
        oracle.trace('01', (64, 5, 1), 17)
    calls = []
    oracle.trace('((1)01)', (8, 5, 1), 2, guard=lambda: calls.append(1))
    assert len(calls) == 3
    def stop():
        raise RuntimeError('guard-stop')
    with pytest.raises(RuntimeError, match='guard-stop'):
        oracle.trace('(01)', (8, 5, 1), 1, guard=stop)
