"""Retrospective terminal-reference accounting of the complete B6aj factorial."""
from fractions import Fraction

from .equal_pass import fraction, rational, require, sign
from .policy_cross import analyse as validate_factorial, contrasts


PARTS = ('total', 'terminal_reference', 'excess')
KEYS = ('OO', 'OS', 'SO', 'SS')


def components(observation, k):
    curve = observation['pass_curve'][:-1]
    count = len(curve) if k == 'stopped' else k
    require(type(count) is int and 0 < count <= len(curve), 'Prefix outside included curve')
    n, terminal = observation['predecessor_bits'], observation['terminal_bits']
    total = Fraction(sum(r['output_bits'] for r in curve[:count]), n)
    floor = Fraction(count*terminal, n)
    return dict(total=total, terminal_reference=floor, excess=total-floor)


def analyse(cells, previous):
    require(validate_factorial(cells) == previous, 'B6aj factorial differs')
    indexed = {(c['subject'], c['inherited'], c['current']): c for c in cells}
    rows = []
    for old in previous['rows']:
        values = {part: {} for part in PARTS}
        counts = {}
        for h, hl in (('original', 'O'), ('shifted', 'S')):
            for p, pl in (('original', 'O'), ('shifted', 'S')):
                a = indexed[old['subject'], h, p]['observation']
                b = indexed['baseline', h, p]['observation']
                ac, bc = components(a, old['k']), components(b, old['k'])
                key = hl+pl
                counts[key] = dict(control=len(a['pass_curve'])-1 if old['k']=='stopped' else old['k'],
                                   baseline=len(b['pass_curve'])-1 if old['k']=='stopped' else old['k'])
                for part in PARTS:
                    values[part][key] = ac[part]-bc[part]
                require(values['total'][key] == fraction(old['cells'][key]['effect']), 'Published effect differs')
        parts = {part: dict(effects={key: rational(v) for key, v in vals.items()},
                            signs={key: sign(v) for key, v in vals.items()}, contrasts=contrasts(vals))
                 for part, vals in values.items()}
        for key in KEYS:
            require(values['total'][key] == values['terminal_reference'][key]+values['excess'][key], 'Component identity')
        for name, expected in old['contrasts'].items():
            require(parts['total']['contrasts'][name] == expected and fraction(expected) ==
                    fraction(parts['terminal_reference']['contrasts'][name])+fraction(parts['excess']['contrasts'][name]),
                    'Contrast identity')
        rows.append(dict(subject=old['subject'], k=old['k'], included_pass_counts=counts, parts=parts))
    diagnostics = []
    for cell in cells:
        o = cell['observation']; t = o['terminal_bits']; curve = o['pass_curve']
        diagnostics.append(dict(subject=cell['subject'], inherited=cell['inherited'], current=cell['current'],
            predecessor_bits=o['predecessor_bits'], terminal_bits=t, terminal_rate=rational(Fraction(t,o['predecessor_bits'])),
            included_passes=len(curve)-1, negative_excess_passes=[r['pass_number'] for r in curve[:-1] if r['output_bits']<t],
            nonmonotone_bit_steps=[b['pass_number'] for a,b in zip(curve,curve[1:]) if b['output_bits']>a['output_bits']],
            terminal_had_changes=curve[-1]['had_changes']))
    return dict(schema='b6ak-terminal-excess-v1', scientific_status='completed-retrospective-descriptive',
        common_k=previous['common_k'], cells=diagnostics, rows=rows, new_H_trajectories=0,
        limitation='Terminal mass uses future information; components are accounting, not bit genealogy or prediction')


def verify(report, cells, previous):
    """Independent direct integer arithmetic, without components(), analyse() or contrasts()."""
    indexed = {(c['subject'],c['inherited'],c['current']): c for c in cells}
    oldrows = {(r['subject'],r['k']):r for r in previous['rows']}
    require(len(indexed)==len(cells)==20, 'Cell coverage')
    require(report['common_k']==previous['common_k'] and len(report['rows'])==len(oldrows)
            and {(r['subject'],r['k']) for r in report['rows']}==set(oldrows), 'Row coverage')
    coefficients = dict(current_O=(-1,1,0,0), current_S=(0,0,-1,1), inherited_O=(-1,0,1,0),
                        inherited_S=(0,-1,0,1), interaction=(1,-1,-1,1), diagonal=(-1,0,0,1))
    checked = 0

    def check(actual, expected):
        nonlocal checked
        require(actual['denominator']>0 and actual['numerator']*expected.denominator ==
                expected.numerator*actual['denominator'] and actual['decimal']==float(expected), 'Arithmetic mismatch')
        checked += 1

    for row in report['rows']:
        expected = {part: {} for part in PARTS}
        for h,hl in (('original','O'),('shifted','S')):
            for p,pl in (('original','O'),('shifted','S')):
                a=indexed[row['subject'],h,p]['observation']; b=indexed['baseline',h,p]['observation']
                ka=len(a['pass_curve'])-1 if row['k']=='stopped' else row['k']
                kb=len(b['pass_curve'])-1 if row['k']=='stopped' else row['k']
                key=hl+pl; na,nb=a['predecessor_bits'],b['predecessor_bits']
                require(row['included_pass_counts'][key]==dict(control=ka,baseline=kb), 'Own stopping counts')
                av=[sum(a['pass_curve'][j]['output_bits'] for j in range(ka)),ka*a['terminal_bits']]
                bv=[sum(b['pass_curve'][j]['output_bits'] for j in range(kb)),kb*b['terminal_bits']]
                av.append(sum(a['pass_curve'][j]['output_bits']-a['terminal_bits'] for j in range(ka)))
                bv.append(sum(b['pass_curve'][j]['output_bits']-b['terminal_bits'] for j in range(kb)))
                for part,aa,bb in zip(PARTS,av,bv):
                    value=Fraction(aa*nb-bb*na,na*nb); expected[part][key]=value
                    check(row['parts'][part]['effects'][key],value)
                    require(row['parts'][part]['signs'][key]==(value>0)-(value<0), 'Sign mismatch')
                check(oldrows[row['subject'],row['k']]['cells'][key]['effect'],expected['total'][key])
        for part in PARTS:
            for name,weights in coefficients.items():
                check(row['parts'][part]['contrasts'][name],sum(w*expected[part][key] for w,key in zip(weights,KEYS)))
    require(len(report['cells'])==20 and {(r['subject'],r['inherited'],r['current']) for r in report['cells']}==set(indexed), 'Diagnostic coverage')
    for row in report['cells']:
        o=indexed[row['subject'],row['inherited'],row['current']]['observation']; curve=o['pass_curve']
        require(row['predecessor_bits']==o['predecessor_bits'] and row['terminal_bits']==o['terminal_bits']
                and row['included_passes']==len(curve)-1 and row['terminal_had_changes']==curve[-1]['had_changes'], 'Cell diagnostic')
        require(row['negative_excess_passes']==[r['pass_number'] for r in curve[:-1] if r['output_bits']<o['terminal_bits']]
                and row['nonmonotone_bit_steps']==[b['pass_number'] for a,b in zip(curve,curve[1:]) if b['output_bits']>a['output_bits']], 'Signed diagnostics')
        check(row['terminal_rate'],Fraction(o['terminal_bits'],o['predecessor_bits']))
    return checked
