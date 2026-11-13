"""Bounded diagnostic fixtures and supplied-record corruption checks."""
from copy import deepcopy

import pytest

from v2.predictive_growth import boundary_memory as bank
from v2.predictive_growth import boundary_memory_evaluation as evaluation
from v2.predictive_growth import boundary_support_oracle as oracle
from v2.predictive_growth import cut_response_state as core


def case(text, halo=0, geometry=(128, 8, 5), horizons=3, panel='unit'):
    return dict(name='fixture', panel=panel, text=text, halo=halo,
                geometry=list(geometry), horizons=horizons, family_r=0, depth=0, assignment=0)


def records(c):
    state = bank.initial_state(c['text'], c['halo'])
    states, rows, events, schedule = [], [], [], []
    for h in range(c['horizons'] + 1):
        raw = core.encode(state)
        state = core.decode(raw)
        states.append(raw.hex())
        rows.append(dict(h=h, length_chars=core.size(state), brackets=core.bracket_trace(state),
                         events=events, schedule=schedule, zeros=list(core.zero_bounds(state)),
                         bytes=len(raw), tokens=len(state)))
        if h < c['horizons']:
            state, events, schedule = core.hybrid(state, c['geometry'])
    return dict(index=0, states=states, rows=rows), oracle.trace(c['text'], c['geometry'], c['horizons'])


def replace_state(prediction, h, state):
    raw = core.encode(state)
    prediction['states'][h] = raw.hex()
    prediction['rows'][h].update(length_chars=core.size(state), brackets=core.bracket_trace(state),
        zeros=list(core.zero_bounds(state)), bytes=len(raw), tokens=len(state))


def test_u_true_ambiguity_and_informative_late_horizon():
    pair = bank.collision_pair(2, 4)
    results = []
    for word in (pair['x'], pair['y']):
        c = case(word, 2, pair['geometry'], pair['horizons'], 'U')
        prediction, truth = records(c)
        result = evaluation.evaluate_case(c, prediction, truth)
        event = next(e for e in result['per_h'][-1]['events'] if e['open'] == 0 and e['kept'])
        assert event['classification'] == 'irreducibly_ambiguous'
        assert event['predicted_values'] == event['exact_class_values'] == [0, 1]
        assert result['initial_semantic_loss'] and result['informative_kept_events']
        assert result['checked_horizons'] == 7
        assert event['support_popcount'] == int(event['support_hex'], 16).bit_count()
        results.append((prediction['states'][0], event['literal_values']))
    assert results[0][0] == results[1][0]
    assert results[0][1] == [1] and results[1][1] == [0]


def test_e_excess_is_not_initial_class_ambiguity():
    c = case('((11)1011)', 1, (11, 7, 1), 2, 'E')
    prediction, truth = records(c)
    result = evaluation.evaluate_case(c, prediction, truth)
    events = [e for row in result['per_h'] for e in row['events'] if e['kept']]
    assert any(e['classification'] == 'excess_abstract_ambiguity'
               and e['exact_class_values'] == [0] and e['predicted_values'] == [0, 1]
               for e in events)
    assert result['counts']['kept']['irreducibly_ambiguous'] == 0


def test_directed_h3_uses_same_event_and_complete_two_member_class():
    results = []
    for word in ('(11((11))0011)', '(11((11))0101)'):
        c = case(word, 1, panel='D')
        prediction, truth = records(c)
        result = evaluation.evaluate_case(c, prediction, truth)
        event = result['per_h'][3]['events'][0]
        assert event['kept'] and event['classification'] == 'irreducibly_ambiguous'
        assert (event['open'], event['close']) == (3, 13)
        results.append(event['literal_values'])
    assert results == [[1], [0]]


@pytest.mark.parametrize('text', ['', '01', ')('])
def test_empty_targets_remain_noninformative(text):
    c = case(text)
    result = evaluation.evaluate_case(c, *records(c))
    assert not result['informative_kept_events']
    assert result['counts']['all']['events'] == result['counts']['kept']['events'] == 0
    assert 'empty targets are not informative' in result['validation']


def test_lossless_control_point_identifies_every_event():
    c = case('(11((11))0011)', -1)
    result = evaluation.evaluate_case(c, *records(c))
    assert not result['initial_semantic_loss']
    assert result['counts']['all']['events'] == result['counts']['all']['point_identified']
    assert all(row['zero_width'] == 0 for row in result['per_h'])


@pytest.mark.parametrize('field,value,match', [
    ('bytes', 0, 'byte/token metadata'), ('tokens', 0, 'byte/token metadata'),
    ('zeros', [0, 0], 'zero-bound metadata'), ('length_chars', 99, 'length metadata'),
    ('brackets', [], 'bracket/origin trace'), ('schedule', [[0] * 8], 'dispatch schedule'),
    ('h', True, 'horizon binding'),
])
def test_metadata_corruption_rejected(field, value, match):
    c = case('(0)')
    prediction, truth = records(c)
    prediction['rows'][0][field] = value
    with pytest.raises(ValueError, match=match):
        evaluation.evaluate_case(c, prediction, truth)


def test_per_run_coverage_cannot_be_replaced_by_global_sum():
    c = case('01')
    prediction, truth = records(c)
    replace_state(prediction, 1, [['r', 1, 0, 0], ['r', 1, 1, 1]])
    assert prediction['rows'][1]['zeros'] == [1, 1]
    with pytest.raises(ValueError, match='run 0 excludes literal zero count'):
        evaluation.evaluate_case(c, prediction, truth)


def test_initial_encoder_binding_rejects_silent_enrichment():
    c = case('01')
    prediction, truth = records(c)
    replace_state(prediction, 0, core.from_text('01', -1))
    with pytest.raises(ValueError, match='initial state differs from the declared encoder'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('field,value,match', [
    ('values', [1], 'prediction excludes exact class values'),
    ('values', [False], 'canonical nonempty bit set'),
    ('kept', False, 'support/identity/kept'), ('start', 1, 'support/identity/kept'),
])
def test_event_corruption_rejected(field, value, match):
    c = case('(0)')
    prediction, truth = records(c)
    prediction['rows'][1]['events'][0][field] = value
    with pytest.raises(ValueError, match=match):
        evaluation.evaluate_case(c, prediction, truth)


def test_one_literal_is_insufficient_to_validate_a_predicted_singleton():
    c = case('(11((11))0011)', 1)
    prediction, truth = records(c)
    prediction['rows'][3]['events'][0]['values'] = [1]
    assert truth[3]['events'][0]['values'] == [1]
    with pytest.raises(ValueError, match='prediction excludes exact class values'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('change,match', [
    (lambda t: t[1]['events'][0].update(support=0), 'nonempty initial-bit subset'),
    (lambda t: t[1]['events'][0].update(support=1), 'nonempty initial-bit subset'),
    (lambda t: t[1]['events'][0].update(support=2), 'support differs from input-bit union'),
    (lambda t: t[1]['events'][0].update(values=[0, 1]), 'literal event value is not singleton'),
    (lambda t: t[1]['bit_supports'].__setitem__(0, [0, 0]), 'initial-bit subset'),
    (lambda t: t[0]['bit_supports'].reverse(), 'bit-support positions differ'),
])
def test_oracle_record_corruption_rejected(change, match):
    c = case('(01)')
    prediction, truth = records(c)
    change(truth)
    with pytest.raises(ValueError, match=match):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('mutation,match', [
    (lambda p: p['states'].__setitem__(1, 'not-hex'), 'invalid encoded state'),
    (lambda p: p['states'].__setitem__(1, ' ' + p['states'][1]), 'noncanonical hexadecimal'),
    (lambda p: p['states'].__setitem__(1, p['states'][1][:-2]), 'invalid encoded state'),
    (lambda p: p['states'].pop(), 'expected horizons'),
    (lambda p: p.__setitem__('index', True), 'schema/index'),
])
def test_codec_and_prediction_schema_corruption(mutation, match):
    c = case('(0)')
    prediction, truth = records(c)
    mutation(prediction)
    with pytest.raises(ValueError, match=match):
        evaluation.evaluate_case(c, prediction, truth)


def test_lossless_state_and_event_cannot_be_widened():
    c = case('01', -1)
    prediction, truth = records(c)
    replace_state(prediction, 1, [['r', 2, 1, 1]])
    with pytest.raises(ValueError, match='lossless control contains an unknown or mixed run'):
        evaluation.evaluate_case(c, prediction, truth)
    c = case('(0)', -1)
    prediction, truth = records(c)
    prediction['rows'][1]['events'][0]['values'] = [0, 1]
    with pytest.raises(ValueError, match='lossless event is not exact singleton'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('module,method', [(core, 'decode'), (oracle, 'initial_class'),
                                        (oracle, 'class_values')])
def test_resource_limits_propagate_without_becoming_validation_failures(monkeypatch, module, method):
    c = case('(0)')
    prediction, truth = records(c)
    def exhausted(*_args):
        raise module.ResourceLimit('synthetic budget stop')
    monkeypatch.setattr(module, method, exhausted)
    with pytest.raises(module.ResourceLimit, match='synthetic budget stop'):
        evaluation.evaluate_case(c, prediction, truth)


def test_input_records_remain_unchanged():
    c = case('(11((11))0011)', 1)
    prediction, truth = records(c)
    original = deepcopy((c, prediction, truth))
    evaluation.evaluate_case(c, prediction, truth)
    assert (c, prediction, truth) == original
