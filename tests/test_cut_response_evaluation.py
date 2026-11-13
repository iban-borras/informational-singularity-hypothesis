"""Synthetic supplied-record validation; no production bank or source inputs."""
from copy import deepcopy
from itertools import product

import pytest

from v2.predictive_growth import cut_response_evaluation as evaluation
from v2.predictive_growth import cut_response_oracle as oracle
from v2.predictive_growth import cut_response_state as core


def case(text, halo=0, geometry=(20, 8, 4), name='synthetic', panel='synthetic'):
    return dict(name=name, panel=panel, text=text, geometry=geometry, halo=halo)


def records(c, index=0):
    state = core.from_text(c['text'], c['halo'])
    states, rows, events, schedule = [], [], [], []
    for h in range(5):
        raw = core.encode(state)
        state = core.decode(raw)
        states.append(raw.hex())
        rows.append(dict(h=h, length_chars=core.size(state), brackets=core.bracket_trace(state),
            events=events, schedule=schedule, zeros=list(core.zero_bounds(state)), bytes=len(raw), tokens=len(state)))
        if h < 4:
            state, events, schedule = core.hybrid(state, c['geometry'])
    return dict(index=index, states=states, rows=rows), oracle.trace(c['text'], c['geometry'], 4)


def replace_state(prediction, h, state):
    raw = core.encode(state)
    state = core.decode(raw)
    prediction['states'][h] = raw.hex()
    prediction['rows'][h].update(length_chars=core.size(state), brackets=core.bracket_trace(state),
        zeros=list(core.zero_bounds(state)), bytes=len(raw), tokens=len(state))


@pytest.mark.parametrize('text', ['', '01', ')('])
def test_empty_event_denominator_is_not_scientific_success(text):
    c = case(text)
    prediction, truth = records(c)
    result = evaluation.evaluate_case(c, prediction, truth)
    assert result['checked_horizons'] == 5
    assert result['counts'] == dict(all=0, kept=0, determined_all=0, unknown_all=0,
                                    determined_kept=0, unknown_kept=0)
    assert not result['informative_kept_events']
    assert 'no scientific-success inference from empty events' in result['validation']


def test_semantic_loss_and_lossless_control():
    for halo in (0, -1):
        c = case('(111(11)0011)', halo)
        prediction, truth = records(c)
        result = evaluation.evaluate_case(c, prediction, truth)
        assert result['initial_semantic_loss'] == (halo == 0)
        assert result['initial_bytes'] == len(bytes.fromhex(prediction['states'][0]))
        assert result['initial_tokens'] == len(core.decode(bytes.fromhex(prediction['states'][0])))
        assert result['counts']['kept'] > 0
        assert result['counts']['all'] == result['counts']['determined_all'] + result['counts']['unknown_all']
        assert result['counts']['kept'] == result['counts']['determined_kept'] + result['counts']['unknown_kept']
        if halo == -1:
            assert result['counts']['unknown_all'] == 0
            assert all(h['zeros_width'] == 0 for h in result['per_h'])


def test_per_run_containment_cannot_be_replaced_by_global_zero_count():
    c = case('01')
    prediction, truth = records(c)
    replace_state(prediction, 1, [['r', 1, 0, 0], ['r', 1, 1, 1]])
    assert prediction['rows'][1]['zeros'] == [1, 1]
    with pytest.raises(ValueError, match='h=1: run 0 excludes literal zero count'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('field,value,pattern', [
    ('bytes', 0, 'byte/token metadata'), ('tokens', 0, 'byte/token metadata'),
    ('zeros', [0, 0], 'zero-bound metadata'), ('length_chars', 1, 'length metadata'),
    ('brackets', [], 'bracket/origin trace'), ('schedule', [[0]*8], 'dispatch schedule'),
    ('h', True, 'horizon binding'),
])
def test_metadata_tampering_fails(field, value, pattern):
    c = case('(0)')
    prediction, truth = records(c)
    prediction['rows'][0][field] = value
    with pytest.raises(ValueError, match=pattern):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('field,value,pattern', [
    ('values', [1], 'excludes literal value'), ('kept', False, 'support/identity/kept'),
    ('start', 1, 'support/identity/kept'), ('values', [False], 'canonical nonempty bit set'),
])
def test_event_tampering_fails(field, value, pattern):
    c = case('(0)')
    prediction, truth = records(c)
    prediction['rows'][1]['events'][0][field] = value
    with pytest.raises(ValueError, match=pattern):
        evaluation.evaluate_case(c, prediction, truth)


def test_literal_events_must_be_singleton_and_event_count_exact():
    c = case('(0)')
    prediction, truth = records(c)
    truth[1]['events'][0]['values'] = [0, 1]
    with pytest.raises(ValueError, match='literal event value is not singleton'):
        evaluation.evaluate_case(c, prediction, truth)
    prediction, truth = records(c)
    prediction['rows'][1]['events'] = []
    with pytest.raises(ValueError, match='local event count differs'):
        evaluation.evaluate_case(c, prediction, truth)


def test_lossless_control_requires_homogeneous_runs_and_singleton_events():
    c = case('0101', -1)
    prediction, truth = records(c)
    replace_state(prediction, 1, [['r', 4, 2, 2]])
    with pytest.raises(ValueError, match='lossless control contains an unknown or mixed run'):
        evaluation.evaluate_case(c, prediction, truth)
    c = case('(0)', -1)
    prediction, truth = records(c)
    prediction['rows'][1]['events'][0]['values'] = [0, 1]
    with pytest.raises(ValueError, match='lossless event 0 is not singleton'):
        evaluation.evaluate_case(c, prediction, truth)


def test_initial_binding_prevents_silently_enriching_declared_encoder():
    c = case('01', 0)
    prediction, truth = records(c)
    replace_state(prediction, 0, core.from_text('01', -1))
    with pytest.raises(ValueError, match='initial state differs from the declared encoder/halo'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.mark.parametrize('mutation,pattern', [
    (lambda p: p['states'].__setitem__(1, 'not hex'), 'invalid encoded state'),
    (lambda p: p['states'].__setitem__(1, p['states'][1][:-2]), 'invalid encoded state'),
    (lambda p: p['states'].pop(), 'expected horizons'),
    (lambda p: p.__setitem__('index', True), 'schema/index differs'),
])
def test_prediction_schema_and_codec_errors(mutation, pattern):
    c = case('01')
    prediction, truth = records(c)
    mutation(prediction)
    with pytest.raises(ValueError, match=pattern):
        evaluation.evaluate_case(c, prediction, truth)


def test_decode_resource_limit_keeps_its_exception_class(monkeypatch):
    c = case('01')
    prediction, truth = records(c)
    def exhausted(_raw):
        raise core.ResourceLimit('synthetic codec cap')
    monkeypatch.setattr(core, 'decode', exhausted)
    with pytest.raises(core.ResourceLimit, match='synthetic codec cap'):
        evaluation.evaluate_case(c, prediction, truth)


@pytest.fixture(scope='module')
def response_items():
    # Exhaustive response panel only: 128 tiny cases, never the 6,996-case bank.
    items = []
    for bits in product('01', repeat=4):
        tail = ''.join(bits)
        for label, suffix in (('single', ''), ('followed', '(0)')):
            for halo in (-1, 0, 1, 2):
                c = case(f'(111(11){tail})'+suffix, halo, name=f'{label}-{tail}-h{halo}', panel='response')
                prediction, truth = records(c, len(items))
                items.append(dict(case=c, prediction=prediction, truth=truth))
    return items


def test_response_has_actual_finite_class_coverage_and_weighted_denominators(response_items):
    result = evaluation.response_classes(response_items)
    assert result['case_count'] == 128
    assert result['tail_assignments_per_template'] == 16 and result['templates'] == 2
    assert 'fixed response panel' in result['scope']
    assert {h: s['classes'] for h, s in result['summary_by_halo'].items()} == {'-1':32, '0':10, '1':24, '2':32}
    assert {s['cases'] for s in result['summary_by_halo'].values()} == {32}
    assert sorted(n for g in result['groups'] for n in g['members']) == sorted(i['case']['name'] for i in response_items)
    for halo, summary in result['summary_by_halo'].items():
        groups = [g for g in result['groups'] if str(g['halo']) == halo]
        assert summary['classes_with_kept_events'] + summary['classes_without_kept_events'] == len(groups)
        for channel in ('all', 'kept'):
            for weight in ('class_weighted', 'case_weighted'):
                bucket = summary[weight][channel]
                assert bucket['events'] == sum(bucket[c] for c in evaluation.CATEGORIES)
                for key in bucket:
                    assert bucket[key] == sum(g['class_weighted'][channel][key] *
                        (g['compatible_assignments'] if weight == 'case_weighted' else 1) for g in groups)
    assert result['summary_by_halo']['0']['class_weighted']['kept']['irreducibly_ambiguous'] > 0
    lossless = result['summary_by_halo']['-1']['class_weighted']['all']
    assert lossless['events'] == lossless['point_identified']


def test_known_order_witness_is_irreducible_inside_its_initial_state_class(response_items):
    result = evaluation.response_classes(response_items)
    group = next(g for g in result['groups'] if 'single-0011-h0' in g['members'])
    assert 'single-0110-h0' in group['members']
    outer = [s for s in group['tracesets'][2]['slots'] if s['event']['open'] == 0]
    assert outer and all(s['literal_values'] == [0, 1] and s['classification'] == 'irreducibly_ambiguous' for s in outer)


def test_response_requires_complete_unique_assignments(response_items):
    with pytest.raises(ValueError, match='exactly 128'):
        evaluation.response_classes(response_items[:-1])
    bad = deepcopy(response_items)
    bad[-1] = deepcopy(bad[0])
    with pytest.raises(ValueError, match='Duplicate response'):
        evaluation.response_classes(bad)


def test_response_same_initial_state_requires_identical_complete_predictions(response_items):
    bad = deepcopy(response_items)
    item = next(i for i in bad if i['case']['name'] == 'single-0011-h0')
    state = core.decode(bytes.fromhex(item['prediction']['states'][1]))
    run = next(t for t in state if t[0] == 'r' and (t[2], t[3]) != (0, t[1]))
    run[2:4] = [0, run[1]]
    replace_state(item['prediction'], 1, state)
    # This conservative widening still contains this literal; autonomy is a separate check.
    evaluation.evaluate_case(item['case'], item['prediction'], item['truth'])
    with pytest.raises(ValueError, match='different predictions within halo 0 initial-state class'):
        evaluation.response_classes(bad)


def test_excess_abstract_ambiguity_is_separate_from_true_class_ambiguity(response_items):
    bad = deepcopy(response_items)
    target = next(i for i in bad if i['case']['name'] == 'single-0000-h0')
    initial = target['prediction']['states'][0]
    members = [i for i in bad if i['case']['halo'] == 0 and i['prediction']['states'][0] == initial]
    assert len(members) == 1
    event = members[0]['prediction']['rows'][1]['events'][0]
    assert len(event['values']) == 1 and event['kept']
    event['values'] = [0, 1]
    result = evaluation.response_classes(bad)
    group = next(g for g in result['groups'] if target['case']['name'] in g['members'])
    slot = group['tracesets'][1]['slots'][0]
    assert slot['classification'] == 'excess_abstract_ambiguity'
    assert len(slot['literal_values']) == 1 and slot['predicted_values'] == [0, 1]
