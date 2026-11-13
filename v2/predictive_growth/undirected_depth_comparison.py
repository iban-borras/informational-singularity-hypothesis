"""B6da: separate conditional references, own originals and center profiles."""
from fractions import Fraction as F
from itertools import combinations,product
from .undirected_redistributions import require

DEPTHS=('22','23','24')


def coverage(cell,certificate):
    rows=cell['rows'];donors=set(cell['donors']);contents=certificate['contents'];used=set();count=0
    allowed=[contents if i in donors else [r['word']] for i,r in enumerate(rows)]
    paths=[tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique']) for x in r['context']['path']) for r in rows]
    for u,v in combinations(range(len(rows)),2):
        a,b=rows[u]['context']['stop_parent'],rows[v]['context']['stop_parent']
        if max(a['start'],b['start'])<min(a['stop'],b['stop']):continue
        context=tuple(sorted((paths[u],paths[v])))
        if any((tuple(sorted((x,y))),context) in cell['signatures'] for x,y in product(allowed[u],allowed[v])):
            count+=1;used.update((rows[u]['id'],rows[v]['id']))
    return dict(potential_participants=len(used),potential_pairs=count,participant_ids=sorted(used),missing_ids=sorted(used-cell['certified']),method='Conservative all-content pair union; no margin/support pruning')


def validate_scope(pilots):
    require(set(pilots)==set(DEPTHS),'All three depths, no pooled substitutes')
    first=pilots['22'];require(len({p['seed'] for p in pilots.values()})==3,'Distinct fixed streams')
    for p in pilots.values():
        require(p['inventory_ids']==first['inventory_ids'] and p['b24_threshold']==first['b24_threshold'],'Same inventories and anchor')
        require(p['status']=='completed' and len(p['records'])==p['planned_attempts'],'Complete fixed domain')
        require(all(p[k] is False for k in ('original_inserted','top_up','directed')),'Unchanged physical policy')


def build(pilots):
    validate_scope(pilots);rows={}
    for depth in DEPTHS:
        p=pilots[depth];q=p['summary'];c=q['conditional']
        rows[depth]=dict(seed=p['seed'],original=p['original_score'],attempts=q['attempts'],full_support=q['full_support'],support_loss=q['support_loss'],support_fraction=q['full_support_fraction'],
            mean=c['mean'],median=c['quartiles'][1] if c['quartiles'] else None,quartiles=c['quartiles'],minimum=c['minimum'],maximum=c['maximum'],original_comparison=c['original_comparison'])
    profiles={key:[rows[d][key] for d in DEPTHS] for key in ('original','mean','median')}
    delta=lambda a,b:str(F(b)-F(a)) if a is not None and b is not None else None
    differences={k:[delta(v[0],v[1]),delta(v[1],v[2])] for k,v in profiles.items()}
    peaks={k:F(v[1])>F(v[0]) and F(v[1])>F(v[2]) if all(x is not None for x in v) else None for k,v in profiles.items()}
    offsets={d:{k:delta(rows[d][k],rows[d]['original']) for k in ('mean','median')} for d in DEPTHS}
    return dict(status='completed',depth_order=list(DEPTHS),rows=rows,profiles=profiles,consecutive_differences=differences,b23_strict_peak=peaks,original_minus_center=offsets,pooled=False,joint_peak_probability=None,inferential=False)


def verify(pilots,result):
    """Independent saved-bin scores, positions and exact profile arithmetic."""
    require(set(pilots)==set(DEPTHS) and result['depth_order']==list(DEPTHS),'Complete ordered depth domain')
    require(result['status']=='completed' and result['pooled'] is False and result['joint_peak_probability'] is None and result['inferential'] is False,'Separate marginal interpretation')
    require(len({p['seed'] for p in pilots.values()})==3,'Distinct reference streams');rows={};bins_checked=0
    for depth in DEPTHS:
        p=pilots[depth];ids=p['inventory_ids'];m=len(ids);total=len(p['records']);values=[];original=F(p['original_score'])
        require(ids==pilots['22']['inventory_ids'] and p['b24_threshold']==pilots['22']['b24_threshold'],'Common definitions')
        require(p['status']=='completed' and total==p['planned_attempts'] and all(p[k] is False for k in ('original_inserted','top_up','directed')),'Complete fixed batch')
        for r in p['records']:
            require(len(r['bins'])==m,'All inventory bins');bins_checked+=m*2
            lost=[i for i,b in zip(ids,r['bins']) if not sum(b)];require(lost==r['lost_support_inventory_ids'],'Saved loss identities')
            if lost:require(r['score'] is None,'Undefined partial-support score')
            else:
                value=sum((F(b[1],sum(b)) for b in r['bins']),F())/m;require(r['score']==str(value),'Score tied to saved bins');values.append(value)
        values.sort();n=len(values);below=sum(v<original for v in values);equal=sum(v==original for v in values)
        quantiles=[str(values[(n+3)//4-1]),str(values[(n+1)//2-1]),str(values[(3*n+3)//4-1])] if n else None
        rows[depth]=dict(seed=p['seed'],original=str(original),attempts=total,full_support=n,support_loss=total-n,support_fraction=str(F(n,total)),
            mean=str(sum(values,F())/n) if n else None,median=quantiles[1] if n else None,quartiles=quantiles,minimum=str(values[0]) if n else None,maximum=str(values[-1]) if n else None,
            original_comparison=dict(below=below,equal=equal,above=n-below-equal,empirical_percentile_interval=[str(F(below,n)),str(F(below+equal,n))] if n else None))
    require(result['rows']==rows,'Independent full rows and own-original comparisons')
    for key in ('original','mean','median'):
        profile=[rows[d][key] for d in DEPTHS];require(result['profiles'][key]==profile,'Profile '+key)
        edges=[str(F(profile[i+1])-F(profile[i])) if profile[i+1] is not None and profile[i] is not None else None for i in (0,1)]
        require(result['consecutive_differences'][key]==edges,'Directed profile increments')
        peak=None if any(v is None for v in profile) else F(profile[1])-F(profile[0])>0 and F(profile[1])-F(profile[2])>0
        require(result['b23_strict_peak'][key] is peak,'Strict peak, equality is not a peak')
    expected={d:{k:str(F(rows[d]['original'])-F(rows[d][k])) if rows[d][k] is not None else None for k in ('mean','median')} for d in DEPTHS}
    require(result['original_minus_center']==expected,'Original-minus-center direction')
    return dict(verdict='verified-three-depth-marginal-comparison',records_checked=sum(len(p['records']) for p in pilots.values()),saved_bins_checked=bins_checked,producer_reused=False,joint_peak_probability_computed=False)
