from copy import deepcopy
from fractions import Fraction
import pytest

from v2.predictive_growth.equal_pass import CASES, CONTROLS, analyse, fraction, rational


def observation(depth, n, outputs, start_chars):
    sizes = [max(start_chars-10*(j+1), b+2) for j, b in enumerate(outputs)]
    curve = [dict(pass_number=j+1, input_chars=start_chars if j == 0 else sizes[j-1],
                  output_chars=sizes[j], output_bits=b, output_ones=0, had_changes=True)
             for j, b in enumerate(outputs)]
    curve.append(dict(pass_number=len(outputs)+1, input_chars=sizes[-1], output_chars=sizes[-1],
                      output_bits=7, output_ones=0, had_changes=False))
    mass = sum(outputs)
    return dict(depth=depth, bits=2*n+3+mass, chars=4*n+1000, passes=len(curve), pass_curve=curve,
                predecessor_bits=n, transformed_bits=mass, direct_inherited_bits=2*n, literal_bits=3,
                terminal_bits=7, terminal_ones=0)


def fixture(shift=False):
    cases = {}
    for name in CASES:
        outputs = [30, 20] if name.startswith('baseline') else [20, 20, 20]
        if shift and not name.startswith('baseline') and name.endswith('shifted'):
            outputs = [40, 30, 20]
        a = observation(23, 100, outputs, 1000)
        b = observation(24, a['bits'], outputs, a['chars']+4)
        cases[name] = dict(status='verified-observables', admissible=True, observations=[a, b])
    declared = []
    for c, k in CONTROLS:
        for d in (23, 24):
            row = dict(cohort=c, control=k, depth=d)
            for p in ('original', 'shifted'):
                a = cases[f'{c}_{k}_{p}']['observations'][d-23]
                b = cases[f'baseline_{p}']['observations'][d-23]
                row[p] = dict(gain_difference=rational(Fraction(a['transformed_bits'], a['predecessor_bits']) -
                                                     Fraction(b['transformed_bits'], b['predecessor_bits'])))
            declared.append(row)
    return cases, declared


def test_equal_pass_excludes_stop_and_uses_own_denominators():
    cases, declared = fixture()
    result = analyse(cases, declared)
    assert result['common_k'] == 2 and len(result['rows']) == 16
    first = result['rows'][0]['original']
    assert fraction(first['effect']) == Fraction(-1, 10)
    assert fraction(first['stopped_effect']) == Fraction(1, 10)
    second_depth = next(r for r in result['rows'] if r['depth'] == 24 and r['k'] == 2)
    assert fraction(second_depth['original']['effect']) == Fraction(40, 263)-Fraction(50, 253)
    for row in result['rows']:
        assert fraction(row['interaction']) == 0 and not row['opposite_nonzero_signs']
        for p in ('original', 'shifted'):
            r = row[p]
            assert fraction(r['effect']) + fraction(r['remaining_effect']) == fraction(r['stopped_effect'])


def test_zero_effect_is_neither_sign_and_no_case_is_dropped():
    cases, _ = fixture()
    for name in CASES:
        cases[name] = deepcopy(cases['baseline_original'])
    declared = [dict(cohort=c, control=k, depth=d, **{
        p: dict(gain_difference=rational(Fraction(0))) for p in ('original', 'shifted')})
        for c, k in CONTROLS for d in (23, 24)]
    result = analyse(cases, declared)
    assert len(result['coverage']) == 20
    assert all(r['original']['sign'] == r['shifted']['sign'] == 0 for r in result['rows'])


def test_cross_policy_sign_reversal_and_exact_interaction():
    result = analyse(*fixture(shift=True))
    row = result['rows'][0]
    assert row['opposite_nonzero_signs']
    assert fraction(row['interaction']) == Fraction(1, 5)


def test_input_corruption_stops_before_any_payload_access(tmp_path, monkeypatch):
    import hsi_v2_b_equal_pass_readout as reader
    path = tmp_path / 'source.json'
    path.write_text('{}')
    digest = reader.sha(path)
    path.write_text('{"changed": true}')
    monkeypatch.setattr(reader, 'INPUTS', {path: digest})
    with pytest.raises(ValueError, match='Input identity'):
        reader.load_sources()


@pytest.mark.parametrize('defect', ['missing_case', 'depth', 'pass_order', 'mass', 'zero_denominator', 'declared', 'early_stop'])
def test_rejects_missing_or_inconsistent_evidence(defect):
    cases, declared = fixture()
    obs = cases['A_rotate_original']['observations'][0]
    if defect == 'missing_case': del cases['B_reverse_shifted']
    if defect == 'depth': obs['depth'] = 22
    if defect == 'pass_order': obs['pass_curve'][0]['pass_number'] = 2
    if defect == 'mass': obs['transformed_bits'] += 7
    if defect == 'zero_denominator': obs['predecessor_bits'] = 0
    if defect == 'declared': declared[0]['original']['gain_difference'] = rational(Fraction(99))
    if defect == 'early_stop': obs['pass_curve'][0]['had_changes'] = False
    with pytest.raises(ValueError):
        analyse(cases, declared)
