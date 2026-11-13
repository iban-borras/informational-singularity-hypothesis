"""B6bb: exact full-domain comparisons of completed reduction profiles."""
from fractions import Fraction

from . import reduction_profile as profile

require=profile.require
COEFFICIENTS=('L','W','Z')


def rational(n,d):
    if not d:return None
    value=Fraction(n,d)
    return dict(numerator=value.numerator,denominator=value.denominator)


def summarize(p):
    profile.verify(p)
    require(p['fixed_point_certified'],'Complete profile required; unresolved tail cannot be zero-filled')
    totals={k:sum(r[k] for r in p['ranks']) for k in COEFFICIENTS}
    return dict(initial=p['initial'],terminal=p['terminal'],totals=totals,
        max_rank=p['last_reducing_rank'],fixed_point_probe=p['fixed_point_probe_rank'],
        groups_at_rank32_or_above=sum(r['L'] for r in p['ranks'] if r['rank']>=32),
        high_ranks=[{k:r[k] for k in ('rank',*COEFFICIENTS)} for r in p['ranks'] if r['rank']>=28],
        groups_per_initial_bit=rational(totals['L'],p['initial']['bits']),
        residual_fractions={k:rational(p['terminal'][k],p['initial'][k]) for k in profile.FIELDS})


def contrast(left,right):
    a,b=summarize(left),summarize(right)
    ar={r['rank']:r for r in left['ranks']};br={r['rank']:r for r in right['ranks']}
    zero=dict(L=0,W=0,Z=0)
    rows=[dict(rank=i,**{k:ar.get(i,zero)[k]-br.get(i,zero)[k] for k in COEFFICIENTS})
          for i in range(1,max(a['max_rank'],b['max_rank'])+1)]
    tv=None
    if a['totals']['L'] and b['totals']['L']:
        distance=sum((abs(Fraction(ar.get(i,zero)['L'],a['totals']['L'])-
                          Fraction(br.get(i,zero)['L'],b['totals']['L'])) for i in range(1,len(rows)+1)),Fraction())/2
        tv=rational(distance.numerator,distance.denominator)
    return dict(convention='left-minus-right',per_rank=rows,
        initial_delta={k:a['initial'][k]-b['initial'][k] for k in profile.FIELDS},
        terminal_delta={k:a['terminal'][k]-b['terminal'][k] for k in profile.FIELDS},
        total_delta={k:a['totals'][k]-b['totals'][k] for k in COEFFICIENTS},
        max_rank_delta=a['max_rank']-b['max_rank'],same_group_count_profile=all(r['L']==0 for r in rows),
        same_LWZ_profile=all(r[k]==0 for r in rows for k in COEFFICIENTS),
        first_changed_L_rank=next((r['rank'] for r in rows if r['L']),None),normalized_L_TV=tv)


def compare(profiles):
    require(set(profiles)=={'factual','keep_mixed','remove_mixed'},'All three fixed source profiles')
    summaries={name:summarize(p) for name,p in profiles.items()}
    pairs={left+'_minus_'+right:contrast(profiles[left],profiles[right]) for left,right in
           (('keep_mixed','factual'),('remove_mixed','factual'),('keep_mixed','remove_mixed'))}
    return dict(scope='retrospective full saved F3 words; no new H or ancestry localization',
        complete=True,summaries=summaries,contrasts=pairs,
        all_treated_rank32_or_above_absent=all(summaries[name]['groups_at_rank32_or_above']==0
                                            for name in ('keep_mixed','remove_mixed')),
        independent_information_or_universal_claim=False)
