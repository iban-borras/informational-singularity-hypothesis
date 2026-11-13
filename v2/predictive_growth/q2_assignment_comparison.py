"""B6ci: fixed-inventory Q2 assignment trajectories, with inherited weight rules."""
from copy import deepcopy
from fractions import Fraction as F
from . import assignment_distributions as dist
from . import q2_provenance_feasibility as support

DEPTHS,MODES,require,Limit=dist.DEPTHS,dist.MODES,dist.require,dist.Limit
VIEWS=support.VIEWS


def restrict(feasible,matchings,catalogs,prior):
    records={r['id']:r for r in feasible['inventories']};ids=feasible['shared_inventory_ids']
    require(ids and len(ids)==len(set(ids)),'Nonempty unique fixed support')
    keys=[(tuple(records[i]['words']),tuple(tuple(map(tuple,p)) for p in records[i]['paths'])) for i in ids]
    matched={};retained={};saved={}
    for bank in ('old','new'):
        m=matchings[bank];matched[bank]=dict(catalog=m['catalog'],blocks=[])
        retained[bank]=dict(by_depth={d:dict(rows=catalogs[bank]['by_depth'][d]['rows'],blocks=[]) for d in DEPTHS})
        saved[bank]=deepcopy(prior[bank]);saved[bank]['blocks']=[];saved[bank]['common_signatures']=2*len(ids)
        for region in ('copy1','copy2'):
            full=support.block(m['blocks'],region);lookup={support.key(m,s):s for s in full['common_signatures']}
            matched[bank]['blocks'].append(dict(quarter=1,region=region,common_signatures=[lookup[k] for k in keys]))
            for d in DEPTHS:
                c=support.block(catalogs[bank]['by_depth'][d]['blocks'],region);lookup={support.key(m,s):s for s in c['signatures']}
                signatures=[lookup[k] for k in keys]
                cell=next(x for x in feasible['cells'] if (x['bank'],x['region'],x['depth'])==(bank,region,d))
                require([s['pairs'] for s in signatures]==[s['pairs'] for s in cell['signatures']],'Exact frozen B6ch pair order')
                require([s['inventory_id'] for s in cell['signatures']]==ids,'Exact frozen B6ch inventory order')
                retained[bank]['by_depth'][d]['blocks'].append(dict(quarter=1,region=region,signatures=signatures))
            p=next(b for b in prior[bank]['blocks'] if (b['quarter'],b['region'])==(2,region))
            lookup={support.key(m,s):s for s in p['signatures']};rows=[]
            for i,k in enumerate(keys):
                row=deepcopy(lookup[k]);row['signature_index']=i;rows.append(row)
            saved[bank]['blocks'].append(dict(quarter=2,region=region,signatures=rows))
    return matched,retained,saved


def compare(counts,prior,ids):
    analyses={bank:dist.summarize(c) for bank,c in counts.items()}
    old_analyses={bank:dist.summarize(c) for bank,c in prior.items()};views=[]
    for bank,region in VIEWS:
        current=next(b for b in analyses[bank]['blocks'] if b['region']==region)
        earlier=next(b for b in old_analyses[bank]['blocks'] if (b['quarter'],b['region'])==(2,region))
        require(current['signatures']==len(ids)>0,'Fixed shared support')
        modes={}
        for mode in MODES:
            values=[dist.exact(current['by_depth'][d]['modes'][mode]['mean_q']) for d in DEPTHS]
            before=[dist.exact(earlier['by_depth'][d]['modes'][mode]['mean_q']) for d in DEPTHS]
            modes[mode]=dict(means=[dist.rational(v) for v in values],shape=dist.trajectory(values),
                net_change=dist.rational(values[2]-values[0]),prior_means=[dist.rational(v) for v in before],
                prior_shape=dist.trajectory(before),support_restriction_delta=[dist.rational(x-y) for x,y in zip(values,before)])
        views.append(dict(bank=bank,region=region,prior_inventories=earlier['signatures'],inventories=len(ids),modes=modes))
    pairs=[]
    comparisons=((0,1,'copies_old'),(2,3,'copies_new'),(0,2,'banks_copy1'),(1,3,'banks_copy2'))
    for a,z,label in comparisons:
        left=counts[VIEWS[a][0]]['blocks'][a%2]['signatures'];right=counts[VIEWS[z][0]]['blocks'][z%2]['signatures'];by_depth={}
        for d in DEPTHS:
            delta=[dist.exact(y['by_depth'][d]['q'])-dist.exact(x['by_depth'][d]['q']) for x,y in zip(left,right)]
            require(len(delta)==len(ids),'Matched cross-view inventory order')
            by_depth[d]=dict(increased=sum(v>0 for v in delta),unchanged=sum(v==0 for v in delta),decreased=sum(v<0 for v in delta),
                delta_mean_q=dist.rational(sum(delta)/len(ids)),mean_conditional_tv=dist.rational(sum(abs(v) for v in delta)/len(ids)))
        pairs.append(dict(comparison=label,left=list(VIEWS[a]),right=list(VIEWS[z]),by_depth=by_depth))
    outcome={}
    for mode in MODES:
        ok={bank:(views[i]['modes'][mode]['shape']=='peak' and views[i+1]['modes'][mode]['shape']=='valley') for bank,i in (('old',0),('new',2))}
        outcome[mode]=ok|dict(both_banks=all(ok.values()))
    return dict(inventory_ids=ids,views=views,analyses=analyses,equal_weight_comparisons=pairs,peak_valley=outcome,
        common_physical_weights='sum over three iterations within each bank/provenance; not shared across views',
        independent_samples=False,historical_p_values=False,global_cohort_compatibility=False)


def verify(banks,matched,counts,prior,saved,ids,comparison,guard=lambda:None):
    checks={bank:dist.verify(banks[bank],matched[bank],counts[bank],comparison['analyses'][bank],guard) for bank in ('old','new')}
    require(counts==saved,'Exact restriction of all stored predecessor orientation counts')
    require(comparison==compare(counts,prior,ids),'Complete comparison reconstruction')
    # Recompute each weighted mean from integer bins, separate from summarize.
    identities=0
    def mean(rows,d,mode):
        mass=[1 if mode=='equal' else sum(r['by_depth'][e]['total'] for e in DEPTHS) if mode=='common_physical' else r['by_depth'][d]['total'] for r in rows]
        return sum(F(w*r['by_depth'][d]['aligned'],r['by_depth'][d]['total']) for w,r in zip(mass,rows))/sum(mass)
    def shape(v):
        a,b,c=v
        if a==b==c:return 'constant'
        if a<=b<=c:return 'nondecreasing'
        if a>=b>=c:return 'nonincreasing'
        return 'peak' if b>max(a,c) else 'valley'
    for view in comparison['views']:
        bank,region=view['bank'],view['region']
        rows=next(b['signatures'] for b in counts[bank]['blocks'] if b['region']==region)
        before=next(b['signatures'] for b in prior[bank]['blocks'] if (b['quarter'],b['region'])==(2,region))
        for mode in MODES:
            values=[mean(rows,d,mode) for d in DEPTHS];previous=[mean(before,d,mode) for d in DEPTHS];record=view['modes'][mode]
            require(values==[dist.exact(x) for x in record['means']] and previous==[dist.exact(x) for x in record['prior_means']],'Integer-bin weighted means')
            require(record['shape']==shape(values) and record['prior_shape']==shape(previous),'Strict extrema and ties')
            require([a-b for a,b in zip(values,previous)]==[dist.exact(x) for x in record['support_restriction_delta']],'Support restriction accounting');identities+=9
    for pair in comparison['equal_weight_comparisons']:
        rows=[]
        for bank,region in (pair['left'],pair['right']):rows.append(next(b['signatures'] for b in counts[bank]['blocks'] if b['region']==region))
        for d,record in pair['by_depth'].items():
            delta=[]
            for x,y in zip(*rows):
                a,z=x['by_depth'][d],y['by_depth'][d];delta.append(F(z['aligned']*a['total']-a['aligned']*z['total'],a['total']*z['total']))
            require(dist.exact(record['delta_mean_q'])==sum(delta)/len(ids) and dist.exact(record['mean_conditional_tv'])==sum(map(abs,delta))/len(ids),'Cross-view count cross-products')
            require([record[k] for k in ('increased','unchanged','decreased')]==[sum(x>0 for x in delta),sum(x==0 for x in delta),sum(x<0 for x in delta)],'All inventory directions');identities+=3
    return dict(status='completed',verdict='verified-q2-assignment-comparison',checks=checks,
        common_inventories=len(ids),physical_pairs_checked=sum(x['physical_pairs_checked'] for x in checks.values()),
        additional_identities=identities,shared_helpers='B6cf metadata and summary assembly; separate interval counts, integer moments and cross-products; no external audit')
