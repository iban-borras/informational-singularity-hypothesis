"""B6ed global H/P rank denominators and fixed-seam conditional counts."""
from .historical_bridge_certificate import require


def normalize(h,p,eb):
    hh={r['rank']:r['L'] for r in h['ranks']};pp={r['rank']:r['L'] for r in p['ranks']}
    hh[0]=h['syntax']['blocked_groups'];pp[0]=p['syntax']['blocked_groups']
    maximum=max(h['max_rank'],p['max_rank'],max(map(int,eb['ranks']),default=0));rows=[]
    for rank in range(maximum+1):
        H,P=hh.get(rank,0),pp.get(rank,0);seam=eb['ranks'].get(str(rank),0);categories=eb['rank_pair_statuses'].get(str(rank),{})
        same=categories.get('same-source-pair',0);repaired=categories.get('re-paired-source-endpoints',0);unordered=categories.get('source-endpoints-not-ordered',0)
        require(0<=seam<=H and same+repaired+unordered==seam,'Seam subset and complete pair classification')
        numerators=dict(seam=seam,same_pair=same,repaired=repaired,unordered=unordered)
        rows.append(dict(rank=rank,kind='blocked' if rank==0 else 'finite',H_groups=H,P_groups=P,H_minus_P=H-P,
                         seam_groups=seam,same_pair_groups=same,repaired_groups=repaired,unordered_groups=unordered,
                         fractions={k:dict(numerator=n,denominator=H) if H else None for k,n in numerators.items()}))
    totals={name:sum(row[field] for row in rows if row['rank']>0) for name,field in
            [('seam','seam_groups'),('same_pair','same_pair_groups'),('repaired','repaired_groups'),('unordered','unordered_groups')]}
    return dict(rows=rows,H_finite=h['T'],P_finite=p['T'],finite_H_minus_P=h['T']-p['T'],
                finite_fractions={k:dict(numerator=n,denominator=h['T']) if h['T'] else None for k,n in totals.items()},
                H_syntax=h['syntax'],P_syntax=p['syntax'],seam_physical_groups=eb['physical_sites'],
                full_rank_domain=True,rank_zero_is_blocked=True,comparison='H fragmentation+trim versus global P on same F0',
                independent_replicates=False,birth_accounting=False,causal_seam_effect_isolated=False)
