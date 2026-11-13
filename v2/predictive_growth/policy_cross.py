"""Finite inherited/current-policy contrasts for saved and crossed B24 cells."""
from fractions import Fraction
from .equal_pass import rational, require, sign, validate_case


SUBJECTS = ('baseline', 'A_rotate', 'A_reverse', 'B_rotate', 'B_reverse')
POLICIES = ('original', 'shifted')


def source_state(result, pending):
    validate_case(result)
    observation = result['observations'][0]
    require(pending['observation'] == observation, 'Source receipt differs from verified observation')
    last = observation['pass_curve'][-1]
    state = int(last['output_ones'] == last['output_bits'])
    require(pending['terminal_state'] == state, 'Source terminal state mismatch')
    return state


def images(intervals, previous_chars):
    return [dict(origin=r['origin'], chars=[x+shift for x in r['chars']])
            for shift in (0, previous_chars+2) for r in intervals]


def contrasts(d):
    oo, os, so, ss = (d[name] for name in ('OO', 'OS', 'SO', 'SS'))
    values = dict(current_O=os-oo, current_S=ss-so, inherited_O=so-oo,
                  inherited_S=ss-os, interaction=ss-so-os+oo, diagonal=ss-oo)
    require(values['diagonal'] == values['inherited_O']+values['current_S'] ==
            values['current_O']+values['inherited_S'] ==
            values['inherited_O']+values['current_O']+values['interaction'], 'Factorial identity')
    return {name: rational(value) for name, value in values.items()}


def analyse(cells):
    expected = {(s, h, p) for s in SUBJECTS for h in POLICIES for p in POLICIES}
    require(len(cells) == 20, 'Need twenty complete cells')
    indexed = {(c['subject'], c['inherited'], c['current']): c for c in cells}
    require(set(indexed) == expected, 'Factorial coverage')
    coverage = []
    for (subject, h, p), cell in indexed.items():
        require(cell['status'] == 'verified-observables' and cell['reused'] == (h == p), 'Cell verification/reuse')
        source, obs = cell['source_observation'], cell['observation']
        validate_case(dict(status='verified-observables', admissible=True, observations=[source, obs]))
        require(cell['source_terminal_state'] == int(source['terminal_ones'] == source['terminal_bits']), 'Starting state')
        require(cell['terminal_state'] == int(obs['terminal_ones'] == obs['terminal_bits']), 'Ending state')
        other = indexed[subject, h, POLICIES[1-POLICIES.index(p)]]
        require(all(cell[k] == other[k] for k in ('source_sha256', 'source_terminal_state', 'source_observation',
                                                'inherited_intervals')), 'Current policies must share identical input')
        require(cell['direct_lineages'] == images(cell['inherited_intervals'], source['chars']), 'Direct-copy lineage')
        coverage.append(dict(subject=subject, inherited=h, current=p, included_passes=len(obs['pass_curve'])-1))
    common_k = min(26, min(r['included_passes'] for r in coverage))
    rows = []
    for subject in SUBJECTS[1:]:
        for k in [*range(1, common_k+1), 'stopped']:
            cells_out, effects = {}, {}
            for h, hl in zip(POLICIES, ('O', 'S')):
                for p, pl in zip(POLICIES, ('O', 'S')):
                    def gain(s):
                        obs = indexed[s, h, p]['observation']
                        curve = obs['pass_curve'][:-1]
                        if k != 'stopped': curve = curve[:k]
                        return Fraction(sum(r['output_bits'] for r in curve), obs['predecessor_bits'])
                    control, baseline = gain(subject), gain('baseline')
                    key = hl+pl
                    effects[key] = control-baseline
                    cells_out[key] = dict(control_gain=rational(control), baseline_gain=rational(baseline),
                                          effect=rational(effects[key]), sign=sign(effects[key]))
            flips = {name: sign(effects[a])*sign(effects[b]) == -1 for name, a, b in (
                ('current_at_O', 'OO', 'OS'), ('current_at_S', 'SO', 'SS'),
                ('inherited_at_O', 'OO', 'SO'), ('inherited_at_S', 'OS', 'SS'), ('diagonal', 'OO', 'SS'))}
            rows.append(dict(subject=subject, k=k, cells=cells_out, contrasts=contrasts(effects), sign_flips=flips))
    return dict(schema='b6aj-factorial-v1', scientific_status='completed-descriptive', common_k=common_k,
                missing_previous_prefixes=list(range(common_k+1, 27)), coverage=coverage, rows=rows,
                new_cells=10, reused_cells=10,
                interpretation='Finite simple contrasts; inherited word, masks, counts and terminal state remain bundled')
