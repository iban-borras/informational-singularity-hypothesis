"""Retrospective equal-prefix accounting; no generator or compressed payload imports."""
from fractions import Fraction


POLICIES = ('original', 'shifted')
CONTROLS = tuple((c, k) for c in ('A', 'B') for k in ('rotate', 'reverse'))
CASES = tuple('baseline_' + p for p in POLICIES) + tuple(
    f'{c}_{k}_{p}' for c, k in CONTROLS for p in POLICIES)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rational(value):
    return dict(numerator=value.numerator, denominator=value.denominator,
                decimal=float(value))


def fraction(value):
    return Fraction(value['numerator'], value['denominator'])


def sign(value):
    return (value > 0) - (value < 0)


def validate_case(case):
    require(case['status'] == 'verified-observables' and case['admissible'], 'Unverified case')
    observations = case['observations']
    require([o['depth'] for o in observations] == [23, 24], 'Two complete depths required')
    for i, o in enumerate(observations):
        curve = o['pass_curve']
        require(1 < len(curve) <= 100 and len(curve) == o['passes'], 'Pass coverage')
        require([r['pass_number'] for r in curve] == list(range(1, len(curve) + 1)), 'Pass order')
        require(all(a['output_chars'] == b['input_chars'] for a, b in zip(curve, curve[1:])), 'Pass chain')
        require(all(r['had_changes'] and r['output_chars'] > 1 for r in curve[:-1])
                and (not curve[-1]['had_changes'] or curve[-1]['output_chars'] <= 1), 'Stopping rule')
        require(all(isinstance(r['output_bits'], int) and
                    0 <= r['output_ones'] <= r['output_bits'] <= r['output_chars'] for r in curve), 'Output counts')
        n = o['predecessor_bits']
        require(isinstance(n, int) and n > 0, 'Positive predecessor required')
        mass = sum(r['output_bits'] for r in curve[:-1])
        require(o['transformed_bits'] == mass and o['direct_inherited_bits'] == 2*n
                and o['literal_bits'] == 3 and o['bits'] == 2*n + 3 + mass, 'Bit accounting')
        require(o['terminal_bits'] == curve[-1]['output_bits']
                and o['terminal_ones'] == curve[-1]['output_ones'], 'Terminal output')
        if i:
            require(n == observations[i-1]['bits'] and
                    curve[0]['input_chars'] == observations[i-1]['chars'] + 4, 'Predecessor chain')


def analyse(cases, declared):
    require(set(cases) == set(CASES), 'Complete case set required')
    for case in cases.values():
        validate_case(case)
    require(len({c['observations'][0]['predecessor_bits'] for c in cases.values()}) == 1,
            'Same B22 bit inventory required')
    expected = {(c, k, d) for c, k in CONTROLS for d in (23, 24)}
    require(len(declared) == 8 and {(r['cohort'], r['control'], r['depth']) for r in declared} == expected,
            'Complete declared effects required')
    indexed = {(r['cohort'], r['control'], r['depth']): r for r in declared}
    coverage = [dict(case=name, depth=o['depth'], included_passes=len(o['pass_curve'])-1)
                for name, case in cases.items() for o in case['observations']]
    common_k = min(r['included_passes'] for r in coverage)
    prefixes = {}
    for name, case in cases.items():
        for o in case['observations']:
            prefix = [0]
            for row in o['pass_curve'][:-1]:
                prefix.append(prefix[-1] + row['output_bits'])
            prefixes[name, o['depth']] = [Fraction(n, o['predecessor_bits']) for n in prefix]
    rows = []
    for cohort, control in CONTROLS:
        for depth in (23, 24):
            stopped = {}
            for policy in POLICIES:
                a = prefixes[f'{cohort}_{control}_{policy}', depth]
                b = prefixes['baseline_' + policy, depth]
                stopped[policy] = a[-1] - b[-1]
                require(stopped[policy] == fraction(indexed[cohort, control, depth][policy]['gain_difference']),
                        'Declared stopping effect mismatch')
            for k in range(1, common_k + 1):
                row = dict(cohort=cohort, control=control, depth=depth, k=k)
                effects = {}
                for policy in POLICIES:
                    a = prefixes[f'{cohort}_{control}_{policy}', depth][k]
                    b = prefixes['baseline_' + policy, depth][k]
                    delta = a - b
                    effects[policy] = delta
                    row[policy] = dict(control_gain=rational(a), baseline_gain=rational(b),
                                       effect=rational(delta), sign=sign(delta),
                                       stopped_effect=rational(stopped[policy]),
                                       remaining_effect=rational(stopped[policy] - delta))
                row['interaction'] = rational(effects['shifted'] - effects['original'])
                row['opposite_nonzero_signs'] = sign(effects['original']) * sign(effects['shifted']) == -1
                rows.append(row)
    return dict(schema='b6ai-equal-pass-v1', scientific_status='completed-retrospective-descriptive',
                common_k=common_k, display_k=sorted({k for k in (8, 16, common_k) if k <= common_k}),
                coverage=coverage, rows=rows, new_H_trajectories=0,
                limitation='B24 retains completed B23 predecessors; this controls only current-transition accumulation length')
