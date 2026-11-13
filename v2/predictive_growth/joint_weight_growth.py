"""B6bm: exact B22/B23 joint-cell comparisons and protected intrinsic copies."""
from collections import Counter
from fractions import Fraction

from . import joint_chain_weights as joint

KEY = ('bottom','rank','reach','termination')
FIELDS = ('L','W','Z')
require = joint.require


def key(row): return tuple(row[k] for k in KEY)


def indexed(rows):
    out = {key(r):r for r in rows}
    require(len(out)==len(rows),'Unique joint cells')
    return out


def rational(x): return joint.ratio(x.numerator,x.denominator)


def certificate(c, before, after):
    n=before['summary']['chars']
    require(c['status']=='certified' and c['depth']==23 and c['copies_count']==2 and
        c['predecessor_chars']==n and c['predecessor_sha256']==before['sha256'] and
        c['source_sha256']==after['sha256'] and c['source_summary']==after['summary'] and
        [(r['start'],r['stop']) for r in c['copies']]==[(0,n),(n+2,2*n+2)] and
        all(r['method']=='byte-identical' and r['slice_sha256']==before['sha256'] and r['split_pairs']==0 for r in c['copies']),
        'Prior exact two-copy certificate and source identities')


def compare(before, after):
    """Forward accounting; successor shares weight the within-common-cell term.

    Gained/lost cells have no missing-side mean; do not fill it with zero.
    Counts are finite occurrences, not independent replicates.
    """
    aa,bb=indexed(before),indexed(after)
    na=sum(r['L'] for r in before);nb=sum(r['L'] for r in after)
    rows=[];pieces={k:{name:Fraction() for name in ('within_common','composition_common','gained_support','lost_support')}
                   for k in ('W','Z')}
    for cell in sorted(aa.keys()|bb.keys()):
        a,b=aa.get(cell),bb.get(cell);row=dict(zip(KEY,cell))
        row.update(before={k:a[k] for k in FIELDS} if a else None,after={k:b[k] for k in FIELDS} if b else None,
                   support='common' if a and b else 'gained' if b else 'lost')
        for k in ('W','Z'):
            ma=Fraction(a[k],a['L']) if a else None;mb=Fraction(b[k],b['L']) if b else None
            row['delta_mean_'+k]=rational(mb-ma) if ma is not None and mb is not None else None
            if na and nb:
                if a and b:
                    p,q=Fraction(a['L'],na),Fraction(b['L'],nb)
                    pieces[k]['within_common']+=q*(mb-ma)
                    pieces[k]['composition_common']+=(q-p)*ma
                elif b:pieces[k]['gained_support']+=Fraction(b[k],nb)
                else:pieces[k]['lost_support']-=Fraction(a[k],na)
        rows.append(row)
    changes={}
    for k in ('W','Z'):
        if na and nb:
            delta=Fraction(sum(r[k] for r in after),nb)-Fraction(sum(r[k] for r in before),na)
            require(sum(pieces[k].values())==delta,'Exact within/composition/support mean identity')
            changes[k]=dict(delta=rational(delta),**{name:rational(x) for name,x in pieces[k].items()})
        else:changes[k]=None
    return dict(before=joint.stats(before),after=joint.stats(after),mean_changes=changes,cells=rows,
                support_counts={s:sum(r['support']==s for r in rows) for s in ('common','gained','lost')})


def protected_remainder(before, after, old_copy):
    aa=indexed([r for r in before if r['termination'] in joint.INTERNAL])
    bb=indexed([r for r in after if r['termination'] in joint.INTERNAL])
    rows=[];rest=[]
    for cell in sorted(aa.keys()|bb.keys()):
        inherited={k:2*aa.get(cell,{}).get(k,0) for k in FIELDS}
        total={k:bb.get(cell,{}).get(k,0) for k in FIELDS}
        remainder={k:total[k]-inherited[k] for k in FIELDS};l,w,z=(remainder[k] for k in FIELDS)
        require((0<l<=w and 0<=z<=w-l) or l==w==z==0,'Nonnegative valid intrinsic joint remainder')
        rows.append(dict(zip(KEY,cell))|dict(inherited=inherited,total=total,remainder=remainder))
        if l:rest.append(dict(zip(KEY,cell))|remainder)
    # The old chain remainder fixes every rank count, but not the new W/Z allocation.
    old_counts={}
    for row in old_copy['intrinsic_chains']:
        if row['remainder']:
            for rank in range(row['bottom'],row['top']+1):
                old_counts[row['bottom'],rank,row['top']-rank,row['termination']]=row['remainder']
    require({key(r):r['L'] for r in rest}==old_counts,'Every old protected chain remainder count')
    by_rank={r['rank']:r['remainder'] for r in old_copy['rows']};balance=[]
    for rank in sorted({r['rank'] for r in before+after}):
        a=[r for r in before if r['rank']==rank];b=[r for r in after if r['rank']==rank]
        boundary_a={k:sum(r[k] for r in a if r['termination'] not in joint.INTERNAL) for k in FIELDS}
        boundary_b={k:sum(r[k] for r in b if r['termination'] not in joint.INTERNAL) for k in FIELDS}
        intrinsic={k:sum(r[k] for r in rest if r['rank']==rank) for k in FIELDS}
        net={k:boundary_b[k]-2*boundary_a[k] for k in FIELDS}
        for k in FIELDS:
            require(sum(r[k] for r in b)-2*sum(r[k] for r in a)==by_rank[rank][k], 'Every old all-finite marginal remainder')
            require(intrinsic[k]+net[k]==by_rank[rank][k], 'Intrinsic remainder plus signed boundary balance')
        balance.append(dict(rank=rank,intrinsic_remainder=intrinsic,predecessor_boundary=boundary_a,
            successor_boundary=boundary_b,boundary_net=net,all_finite_remainder=by_rank[rank]))
    return dict(cells=rows,positive_cells=rest,analysis=joint.analyze(rest),
        rank_boundary_balance=balance,boundary_balance_is_signed_marginal_not_joint_remainder=True,
        predecessor_boundary_excluded=joint.stats([r for r in before if r['termination'] not in joint.INTERNAL]),
        full_joint_remainder_certified=False,source_occurrence_copy_identity='two prior byte-identical whole-word copies',
        protection='complete finite stopping parent inside each copied word; intrinsic chain and own W/Z unchanged',
        remainder_is_independent_information=False)


def analyze(before, after, old_copy, guard=lambda:None):
    domains={}
    for name,stops,minimum in (('all_finite',joint.STOPS,1),('full',joint.STOPS,2),
                              ('intrinsic',joint.INTERNAL,2),('boundary',joint.STOPS[3:],2)):
        a=[r for r in before if r['rank']>=minimum and r['termination'] in stops]
        b=[r for r in after if r['rank']>=minimum and r['termination'] in stops]
        ranks=[]
        for rank in sorted({r['rank'] for r in a+b}):
            guard();ranks.append(dict(rank=rank,**compare([r for r in a if r['rank']==rank],[r for r in b if r['rank']==rank])))
        domains[name]=dict(target_min_rank=minimum,**compare(a,b),ranks=ranks)
    guard();copy=protected_remainder(before,after,old_copy)
    return dict(domains=domains,protected_copies=copy,definition_unchanged=True,old_depth=22,new_depth=23,
        conditional_totals_only=True,causal_attribution=False,independent_occurrences_assumed=False,
        statistical_p_values=False,scaling_fit=False,historical_interventions=0,new_P_calls=0,new_H_calls=0)
