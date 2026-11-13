import inspect

import pytest

from v2.predictive_growth import core_response_bank as bank
from v2.predictive_growth import core_response_oracle as oracle
from v2.predictive_growth import ordered_provenance_oracle as reference


def test_fixed_bank_cardinality_and_exact_cartesian_design():
    cases = bank.build_cases()
    assert len(cases) == len({case['name'] for case in cases}) == 2055
    assert len(bank.SINGLE_TEMPLATES) == 2 and len(bank.PAIR_TEMPLATES) == 9
    expected = {(n, j) for n in range(5) for j in range(n+1)}
    for template in bank.SINGLE_TEMPLATES:
        rows = [case for case in cases if case['template'] == template]
        assert {tuple(case['types']['A']) for case in rows} == expected
        assert len(rows) == 15
    for template in bank.PAIR_TEMPLATES:
        rows = [case for case in cases if case['template'] == template]
        assert {(tuple(case['types']['A']), tuple(case['types']['B'])) for case in rows} == {
            (a, b) for a in expected for b in expected}
        assert len(rows) == 225
    for case in cases:
        assert set(case) == {'name', 'template', 'types', 'cores', 'heights'}
        assert case['heights'] == {name: n-j+1 for name, (n, j) in case['types'].items()}


def test_context_labels_exclude_cores_and_keep_simultaneity():
    rows = oracle.trace('(A)((B))', {'A': '(0)', 'B': '((0)10100)'}, 4, include_words=True)
    assert rows[0]['alive'] == [0, 1, 2]
    assert [row['events'] for row in rows] == [[], [], [dict(id=0, value=0)],
                                              [dict(id=2, value=0)], [dict(id=1, value=0)]]
    assert rows[3]['word'] == '0(0)' and rows[4]['word'] == '00'


def test_directed_checks_include_active_control_and_h_failure():
    result = bank.directed_checks()
    assert result['passed']
    assert result['active']['active-order']['alive_h3'] == [1]
    assert result['active']['active-swap']['alive_h3'] == []
    assert result['historical']['traces'][0][-1] == '0'
    assert result['historical']['traces'][1][-1] == '((0010100))'


@pytest.mark.parametrize('template,cores', [
    ('()', {}), ('(())', {}), ('(A())', {'A': '(0)'}), ('(A', {'A': '(0)'}),
    ('A)', {'A': '(0)'}), ('B', {'A': '(0)'}), ('1', {'A': '(0)'}),
    ('A', {'A': '()'}), ('A', {'A': '(())'}), ('A', {'A': '(0)(1)'}),
    ('A', {'A': '0'}), ('A', {'A': '(x)'}),
])
def test_oracle_rejects_invalid_domain(template, cores):
    with pytest.raises(ValueError):
        oracle.trace(template, cores, 2)


def test_empty_forest_and_bit_only_controls():
    for template in ('', '11001'):
        assert oracle.trace(template, {}, 2) == [dict(h=h, alive=[], events=[]) for h in range(3)]
    with pytest.raises(ValueError):
        oracle.trace('', {}, True)


def test_same_hole_name_has_distinct_context_occurrence_labels():
    rows = oracle.trace('(A)(A)', {'A': '(0)'}, 2)
    assert rows[0]['alive'] == [0, 1]
    assert rows[2]['events'] == [dict(id=0, value=0), dict(id=1, value=0)]


@pytest.mark.parametrize('template,cores', [
    ('(1A11B1)', {'A': '(0)', 'B': '(0010100)'}),
    ('((111)0)(1(1))', {}), ('(A)((B))', {'A': '(0)', 'B': '((0)10100)'}),
])
def test_literal_words_agree_with_separate_existing_regex_oracle(template, cores):
    tokens = reference.source(oracle.render(template, cores), 'test')
    for row in oracle.trace(template, cores, 6, include_words=True):
        assert row['word'] == ''.join(token['symbol'] for token in tokens)
        tokens = reference.prune(tokens, f"P{row['h']+1}")


@pytest.mark.parametrize('template,cores,bits,nodes', [
    ('', {}, 65, 0), ('0', {}, 71, 1), ('111', {}, 75, 1),
    ('(1)', {}, 77, 2), ('A', {'A': '(0)'}, 76, 2), ('(A)', {'A': '(0)'}, 82, 3),
])
def test_literal_cost_accounts_for_payload_syntax_and_context_ids(template, cores, bits, nodes):
    assert oracle.literal_cost(template, cores) == dict(logical_bits=bits, bytes=(bits+7)//8, nodes=nodes)


def test_oracle_has_no_predictor_import_or_height_input():
    assert 'core_response_state' not in inspect.getsource(oracle)
    assert set(inspect.signature(oracle.trace).parameters) == {
        'template', 'cores', 'horizons', 'include_words'}
