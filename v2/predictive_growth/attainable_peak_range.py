"""B6cw: exact ranges of an equal-inventory mean on complete saved families."""
from fractions import Fraction as F
from math import lcm

DEPTHS=('22','23','24')


def require(ok,message):
    if not ok:raise ValueError(message)


def validate(families):
    require(set(families)==set(DEPTHS),'Three depth families')
    ids=families['22']['inventory_ids'];released=families['22']['removed_inventories']
    require(ids and len(set(ids))==len(ids),'Nonempty unique inventory support')
    require(len(set(released))==len(released) and set(released)<=set(ids),'Unique released subset')
    for d,f in families.items():
        require(f['status']=='complete-supported-family' and f['bank']=='old' and f['depth']==d,'Complete own old-bank family')
        require(f['inventory_ids']==ids and f['removed_inventories']==released,'Same ordered support and releases')
        rows=f['tables'];require(len(rows)==f['table_count']>0 and len({r['table_id'] for r in rows})==len(rows),'Every table exactly once')
        originals=[r for r in rows if r['original_table']];require(len(originals)==1,'One original table');original=originals[0]
        total=f['physical_assignment_count'];require(type(total) is int and total>0,'Positive total physical mass')
        require(sum(r['physical_multiplicity'] for r in rows)==total,'Complete physical mass')
        for r in rows:
            bins=r['bins'];mass=r['physical_multiplicity']
            require(len(bins)==len(ids) and all(len(p)==2 and all(type(x) is int and x>=0 for x in p) and sum(p)>0 for p in bins),'Positive integer bins on full support')
            require(type(mass) is int and mass>0,'Positive integer table mass')
            require(r['totals']==list(map(sum,bins)),'Consistent denominators')
            require([F(x) for x in r['aligned_proportions']]==[F(a,a+b) for b,a in bins],'Consistent proportions')
            require(F(r['physical_mass_fraction'])==F(mass,total) and F(r['equal_table_fraction'])==F(1,len(rows)),'Consistent table weights')
            require(all(bins[i]==original['bins'][i] for i,k in enumerate(ids) if k not in released),'Retained bin pairs invariant')
    return ids,released


def build(families,guard=lambda:None):
    ids,released=validate(families);m=len(ids);out={}
    for d in DEPTHS:
        f=families[d];rows=[]
        for r in f['tables']:
            q=[F(a,a+b) for b,a in r['bins']]
            fixed=sum((x for k,x in zip(ids,q) if k not in released),F())/m
            varying=sum((x for k,x in zip(ids,q) if k in released),F())/m
            rows.append(dict(table_id=r['table_id'],original=r['original_table'],score=str(fixed+varying),fixed_contribution=str(fixed),variable_contribution=str(varying),physical_share=r['physical_mass_fraction']))
            guard()
        values=[F(r['score']) for r in rows];lo=min(values);hi=max(values);fixed=F(rows[0]['fixed_contribution'])
        out[d]=dict(tables=rows,minimum=str(lo),maximum=str(hi),width=str(hi-lo),
            minimum_table_ids=[r['table_id'] for r in rows if F(r['score'])==lo],maximum_table_ids=[r['table_id'] for r in rows if F(r['score'])==hi],
            original_score=next(r['score'] for r in rows if r['original']),
            physical_center=str(sum((F(r['score'])*F(r['physical_share']) for r in rows),F())),
            equal_table_center=str(sum(values,F())/len(rows)),fixed_contribution=str(fixed),
            relaxed_outer_interval=dict(minimum=str(fixed),maximum=str(fixed+F(len(released),m))))
    gaps={}
    for d in ('22','24'):
        a,b=out['23'],out[d]
        gaps[d]=dict(family_lower=str(F(a['minimum'])-F(b['maximum'])),family_upper=str(F(a['maximum'])-F(b['minimum'])),
            outer_lower=str(F(a['relaxed_outer_interval']['minimum'])-F(b['relaxed_outer_interval']['maximum'])),
            outer_upper=str(F(a['relaxed_outer_interval']['maximum'])-F(b['relaxed_outer_interval']['minimum'])),
            original_gap=str(F(a['original_score'])-F(b['original_score'])))
    return dict(status='completed',inventory_ids=ids,released_inventories=released,by_depth=out,gap_bounds=gaps,
        strict_peak_forced_by_families=all(F(g['family_lower'])>0 for g in gaps.values()),
        strict_peak_forced_by_fixed_bins=all(F(g['outer_lower'])>0 for g in gaps.values()),
        joint_feasibility_established=False,joint_law_computed=False,inferential_null=False)


def verify(families,result,guard=lambda:None):
    """LCM-scaled integer sums from bins; never calls build or its aggregators."""
    ids,released=validate(families);m=len(ids);ref={};checked=0
    require(result['status']=='completed' and result['inventory_ids']==ids and result['released_inventories']==released,'Output scope')
    require(set(result['by_depth'])==set(DEPTHS) and set(result['gap_bounds'])=={'22','24'},'Full range and gap domain')
    for d,f in families.items():
        raw=f['tables'];out=result['by_depth'][d];means=[];fixed_values=[];actual=out['tables']
        require(len(actual)==len(raw),'No missing output table')
        for r,o in zip(raw,actual):
            n=list(map(sum,r['bins']));den=lcm(*n);scaled=[p[1]*(den//t) for p,t in zip(r['bins'],n)]
            score=F(sum(scaled),m*den);fixed=F(sum(x for i,x in enumerate(scaled) if ids[i] not in released),m*den)
            expected=dict(table_id=r['table_id'],original=r['original_table'],score=str(score),fixed_contribution=str(fixed),variable_contribution=str(score-fixed),physical_share=str(F(r['physical_multiplicity'],f['physical_assignment_count'])))
            require(o==expected,'Exact per-table score and decomposition');means.append(score);fixed_values.append(fixed);checked+=1;guard()
        require(len(set(fixed_values))==1,'Common fixed contribution')
        lo,hi=min(means),max(means);fixed=fixed_values[0];upper=fixed+F(len(released),m)
        den=lcm(*(x.denominator for x in means));scaled=[x.numerator*(den//x.denominator) for x in means]
        center=F(sum(x*r['physical_multiplicity'] for x,r in zip(scaled,raw)),den*f['physical_assignment_count'])
        orig=next(means[i] for i,r in enumerate(raw) if r['original_table'])
        expected=dict(tables=actual,minimum=str(lo),maximum=str(hi),width=str(hi-lo),
            minimum_table_ids=[r['table_id'] for i,r in enumerate(raw) if means[i]==lo],maximum_table_ids=[r['table_id'] for i,r in enumerate(raw) if means[i]==hi],
            original_score=str(orig),physical_center=str(center),equal_table_center=str(F(sum(scaled),den*len(raw))),
            fixed_contribution=str(fixed),relaxed_outer_interval=dict(minimum=str(fixed),maximum=str(upper)))
        require(out==expected,'Exact bounds, endpoints, centers and original')
        require(fixed<=lo<=center<=hi<=upper,'Valid nested bounds')
        ref[d]=(lo,hi,fixed,upper,orig)
    lower=[];outer=[]
    for d in ('22','24'):
        a,b=ref['23'],ref[d];bounds=[a[0]-b[1],a[1]-b[0],a[2]-b[3],a[3]-b[2],a[4]-b[4]]
        require(result['gap_bounds'][d]==dict(zip(('family_lower','family_upper','outer_lower','outer_upper','original_gap'),map(str,bounds))),'Exact gap enclosures')
        lower.append(bounds[0]);outer.append(bounds[2])
    require(result['strict_peak_forced_by_families']==all(x>0 for x in lower) and result['strict_peak_forced_by_fixed_bins']==all(x>0 for x in outer),'Strict peak decision including ties')
    require(all(result[k] is False for k in ('joint_feasibility_established','joint_law_computed','inferential_null')),'No joint or inferential claim')
    return dict(verdict='verified-attainable-peak-ranges',tables_checked=checked,depths_checked=3,producer_called=False,global_source_recertified=False)


def bind_history(families,history,result):
    ids=history['inventory_ids'];rows=history['by_bank']['old']['rows']
    require(ids==result['inventory_ids'] and [r['inventory_id'] for r in rows]==ids,'Historical ordered inventory binding')
    for j,d in enumerate(DEPTHS):
        original=next(t for t in families[d]['tables'] if t['original_table'])
        for row,pair in zip(rows,original['bins']):
            q=row['q'][j];require(row['totals'][j]==sum(pair) and F(q['numerator'],q['denominator'])==F(pair[1],sum(pair)),'Original historical bins')
    for key,d,sign in (('22-23','22',1),('23-24','24',-1)):
        q=history['by_bank']['old']['summaries']['equal']['steps'][key]['net']
        require(F(q['numerator'],q['denominator'])==sign*F(result['gap_bounds'][d]['original_gap']),'Historical equal-weight increment')
    return dict(verdict='verified-historical-indicator-binding',inventory_depth_values=3*len(ids),increments_checked=2)
