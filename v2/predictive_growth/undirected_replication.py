"""B6cz: compare fixed physical-permutation batches without pooling."""
from fractions import Fraction as F
from .undirected_redistributions import require


def row(p):
    q=p['summary'];c=q['conditional'];n=q['full_support'];a=c['original_comparison']
    return dict(seed=p['seed'],attempts=q['attempts'],full_support=n,support_loss=q['support_loss'],support_fraction=q['full_support_fraction'],
        original_comparison=a,below_fraction=str(F(a['below'],n)) if n else None,equal_fraction=str(F(a['equal'],n)) if n else None,above_fraction=str(F(a['above'],n)) if n else None,
        minimum=c['minimum'],maximum=c['maximum'],mean=c['mean'],quartiles=c['quartiles'],
        at_or_below_b24=c['at_or_below_b24'],at_or_below_b24_fraction=c['at_or_below_b24_fraction'],
        peak_count=n-c['at_or_below_b24'],peak_fraction=str(F(n-c['at_or_below_b24'],n)) if n else None,
        original_above_median=F(p['original_score'])>F(c['quartiles'][1]) if n else None,majority_retains_peak=2*(n-c['at_or_below_b24'])>n if n else None)


def build(first,second):
    require(first['seed']!=second['seed'],'Distinct fixed streams')
    for k in ('inventory_ids','donor_ids','original_score','b24_threshold'):require(first[k]==second[k],'Same '+k)
    for p in (first,second):
        require(p['status']=='completed' and len(p['records'])==p['planned_attempts']==p['summary']['attempts'],'Complete fixed batch')
        require(all(p[k] is False for k in ('original_inserted','top_up','directed')),'Same undirected policy')
    a,b=row(first),row(second);keys=('support_fraction','below_fraction','equal_fraction','above_fraction','peak_fraction','mean')
    delta={k:str(F(b[k])-F(a[k])) if a[k] is not None and b[k] is not None else None for k in keys}
    losses=[]
    for x,y in zip(first['summary']['loss_by_inventory'],second['summary']['loss_by_inventory']):
        require(x['inventory_id']==y['inventory_id'],'Aligned loss inventory')
        u,v=F(x['count'],a['attempts']),F(y['count'],b['attempts'])
        losses.append(dict(inventory_id=x['inventory_id'],first_count=x['count'],second_count=y['count'],first_fraction=str(u),second_fraction=str(v),difference=str(v-u)))
    return dict(status='completed',pooled=False,inferential=False,original_score=first['original_score'],b24_threshold=first['b24_threshold'],first=a,second=b,second_minus_first=delta,loss_by_inventory=losses)


def verify(first,second,result):
    """Recount the comparison directly from saved bins, not summary/row/build."""
    require(result['status']=='completed' and result['pooled'] is False and result['inferential'] is False,'Separate descriptive batches')
    for k in ('inventory_ids','donor_ids','original_score','b24_threshold'):require(first[k]==second[k],'Same bound '+k)
    require(first['seed']!=second['seed'],'Fresh fixed seed')
    for k in ('original_score','b24_threshold'):require(result[k]==first[k],'Bound comparison '+k)
    original,target=F(first['original_score']),F(first['b24_threshold']);counts=[];checked=[]
    for name,p in (('first',first),('second',second)):
        records=p['records'];m=len(p['inventory_ids']);total=len(records);values=[];losses=[0]*m
        require(p['status']=='completed' and total==p['planned_attempts'] and all(p[k] is False for k in ('original_inserted','top_up','directed')),'Fixed complete policy')
        for r in records:
            require(len(r['bins'])==m,'Complete inventory bins');lost=[]
            for j,bins in enumerate(r['bins']):
                if not sum(bins):losses[j]+=1;lost.append(p['inventory_ids'][j])
            require(lost==r['lost_support_inventory_ids'],'Exact loss identities')
            if lost:require(r['score'] is None,'Undefined score with lost support')
            else:
                value=sum((F(pair[1],sum(pair)) for pair in r['bins']),F())/m
                require(str(value)==r['score'],'Score bound to saved bins');values.append(value)
        values.sort();n=len(values);below=sum(v<original for v in values);equal=sum(v==original for v in values);above=n-below-equal;erased=sum(v<=target for v in values)
        quantiles=[str(values[(n+3)//4-1]),str(values[(n+1)//2-1]),str(values[(3*n+3)//4-1])] if n else None
        expected=dict(seed=p['seed'],attempts=total,full_support=n,support_loss=total-n,support_fraction=str(F(n,total)),
            original_comparison=dict(below=below,equal=equal,above=above,empirical_percentile_interval=[str(F(below,n)),str(F(below+equal,n))] if n else None),
            below_fraction=str(F(below,n)) if n else None,equal_fraction=str(F(equal,n)) if n else None,above_fraction=str(F(above,n)) if n else None,
            minimum=str(values[0]) if n else None,maximum=str(values[-1]) if n else None,mean=str(sum(values,F())/n) if n else None,quartiles=quantiles,
            at_or_below_b24=erased,at_or_below_b24_fraction=str(F(erased,n)) if n else None,peak_count=n-erased,peak_fraction=str(F(n-erased,n)) if n else None,
            original_above_median=original>values[(n+1)//2-1] if n else None,majority_retains_peak=2*(n-erased)>n if n else None)
        require(result[name]==expected,'Direct comparison row '+name);counts.append(losses);checked.append(expected)
    a,b=checked
    expected_delta={}
    for key in ('support_fraction','below_fraction','equal_fraction','above_fraction','peak_fraction','mean'):
        expected_delta[key]=None if a[key] is None or b[key] is None else str(F(b[key])-F(a[key]))
    require(result['second_minus_first']==expected_delta,'Exact second-minus-first differences')
    expected_losses=[]
    for i,identity in enumerate(first['inventory_ids']):
        x,y=counts[0][i],counts[1][i];u,v=F(x,a['attempts']),F(y,b['attempts'])
        expected_losses.append(dict(inventory_id=identity,first_count=x,second_count=y,first_fraction=str(u),second_fraction=str(v),difference=str(v-u)))
    require(result['loss_by_inventory']==expected_losses,'All normalized loss marginals')
    return dict(verdict='verified-separate-batch-comparison',first_records=a['attempts'],second_records=b['attempts'],pooled=False,producer_reused=False)
