"""B6cj: exact per-inventory accounting on the frozen Q2/copy1 support."""
from fractions import Fraction as F
from . import assignment_distributions as dist

DEPTHS,MODES,require,Limit=dist.DEPTHS,dist.MODES,dist.require,dist.Limit
STEPS=(('22','23'),('23','24'))
SHAPES=('constant','nondecreasing','nonincreasing','peak','valley')


def source_rows(counts):
    require(set(counts)=={'old','new'},'Both fixed banks')
    out={}
    for bank in ('old','new'):
        found=[b for b in counts[bank]['blocks'] if (b['quarter'],b['region'])==(2,'copy1')]
        require(len(found)==1,'Exactly one Q2/copy1 block');out[bank]=found[0]['signatures']
    return out


def sign(x):return (x>0)-(x<0)


def build(counts,comparison,identities,guard=lambda:None):
    source=source_rows(counts);ids=comparison['inventory_ids'];m=len(ids)
    require(m>0 and len(set(ids))==m and [r['id'] for r in identities]==ids,'Exact ordered literal support')
    banks={}
    for bank,raw in source.items():
        require(len(raw)==m and [r['signature_index'] for r in raw]==list(range(m)),'Exact ordered source signatures')
        n=[[r['by_depth'][d]['total'] for d in DEPTHS] for r in raw]
        q=[[dist.exact(r['by_depth'][d]['q']) for d in DEPTHS] for r in raw]
        totals=[sum(row[j] for row in n) for j in range(3)];pool=sum(totals);rows=[]
        for i,(r,identity) in enumerate(zip(raw,identities)):
            modes={}
            for mode in MODES:
                w=[F(1,m)]*3 if mode=='equal' else [F(sum(n[i]),pool)]*3 if mode=='common_physical' else [F(n[i][j],totals[j]) for j in range(3)]
                steps={}
                for j,(a,z) in enumerate(STEPS):
                    assignment=(w[j]+w[j+1])*(q[i][j+1]-q[i][j])/2
                    composition=(q[i][j]+q[i][j+1])*(w[j+1]-w[j])/2
                    contribution=w[j+1]*q[i][j+1]-w[j]*q[i][j]
                    require(assignment+composition==contribution,'Per-inventory symmetric identity')
                    steps[a+'-'+z]=dict(contribution=dist.rational(contribution),assignment=dist.rational(assignment),composition=dist.rational(composition))
                modes[mode]=dict(weights=[dist.rational(x) for x in w],steps=steps)
            rows.append(dict(inventory_id=ids[i],words=identity['words'],paths=identity['paths'],totals=n[i],q=[dist.rational(x) for x in q[i]],
                shape=dist.trajectory(q[i]),modes=modes));guard()
        summaries={}
        for mode in MODES:
            steps={}
            for a,z in STEPS:
                key=a+'-'+z;values=[dist.exact(r['modes'][mode]['steps'][key]['contribution']) for r in rows]
                up=sum((x for x in values if x>0),F());down=-sum((x for x in values if x<0),F());gross=up+down;net=up-down
                steps[key]=dict(positive_ids=[i for i,x in zip(ids,values) if x>0],negative_ids=[i for i,x in zip(ids,values) if x<0],zero_ids=[i for i,x in zip(ids,values) if x==0],
                    positive=dist.rational(up),negative_magnitude=dist.rational(down),net=dist.rational(net),gross=dist.rational(gross),
                    cancelled_fraction=dist.rational(1-abs(net)/gross) if gross else None,
                    assignment=dist.rational(sum(dist.exact(r['modes'][mode]['steps'][key]['assignment']) for r in rows)),
                    composition=dist.rational(sum(dist.exact(r['modes'][mode]['steps'][key]['composition']) for r in rows)))
            groups={}
            for shape in SHAPES:
                group=[r for r in rows if r['shape']==shape]
                groups[shape]=dict(ids=[r['inventory_id'] for r in group],count=len(group),steps={a+'-'+z:dist.rational(sum((dist.exact(r['modes'][mode]['steps'][a+'-'+z]['contribution']) for r in group),F())) for a,z in STEPS})
            summaries[mode]=dict(steps=steps,groups=groups)
        banks[bank]=dict(rows=rows,summaries=summaries)
    between={}
    for mode in MODES:
        steps={}
        for a,z in STEPS:
            key=a+'-'+z;left=[dist.exact(r['modes'][mode]['steps'][key]['contribution']) for r in banks['old']['rows']];right=[dist.exact(r['modes'][mode]['steps'][key]['contribution']) for r in banks['new']['rows']]
            matrix=[]
            for x in (-1,0,1):
                for y in (-1,0,1):
                    selected=[i for i,(u,v) in enumerate(zip(left,right)) if sign(u)==x and sign(v)==y]
                    matrix.append(dict(old_sign=x,new_sign=y,ids=[ids[i] for i in selected],count=len(selected),
                        old_sum=dist.rational(sum((left[i] for i in selected),F())),new_sum=dist.rational(sum((right[i] for i in selected),F()))))
            delta=[v-u for u,v in zip(left,right)]
            steps[key]=dict(deltas=[dict(inventory_id=i,delta=dist.rational(v)) for i,v in zip(ids,delta)],
                net_difference=dist.rational(sum(delta)),absolute_difference=dist.rational(sum(map(abs,delta))),sign_matrix=matrix)
        between[mode]=steps
    return dict(status='completed',inventory_ids=ids,by_bank=banks,between_banks=between,
        interpretation='retrospective accounting, not causal attribution',new_source_queries=0,independent_samples=False)


def verify(counts,comparison,identities,result,guard=lambda:None):
    """Integer-bin arithmetic; never calls build or its aggregation routines."""
    source=source_rows(counts);ids=comparison['inventory_ids'];m=len(ids);ref={};checked=0
    require(result['inventory_ids']==ids and len(set(ids))==m and [x['id'] for x in identities]==ids,'Exact support identity')
    require(set(result['by_bank'])=={'old','new'} and set(result['between_banks'])==set(MODES),'Complete output domain')
    for bank in ('old','new'):
        raw=source[bank];out=result['by_bank'][bank];rows=out['rows']
        require(len(raw)==len(rows)==m and [x['inventory_id'] for x in rows]==ids,'Every inventory once and ordered')
        totals=[sum(r['by_depth'][d]['total'] for r in raw) for d in DEPTHS];pool=sum(totals);expected={mode:{} for mode in MODES};shapes=[]
        for i,(r,row,identity) in enumerate(zip(raw,rows,identities)):
            require(r['signature_index']==i and row['words']==identity['words'] and row['paths']==identity['paths'],'Bound exact row and literal identity')
            entries=[r['by_depth'][d] for d in DEPTHS];n=[e['total'] for e in entries];a=[e['aligned'] for e in entries]
            require(all(isinstance(e[k],int) and not isinstance(e[k],bool) for e in entries for k in ('aligned','anti','total')),'Integer bins')
            require(all(e['total']>0 and min(e['aligned'],e['anti'])>=0 and e['total']==e['aligned']+e['anti'] for e in entries),'Valid positive multiplicity')
            q=[F(x,y) for x,y in zip(a,n)];require(q==[dist.exact(e['q']) for e in entries]==[dist.exact(x) for x in row['q']] and row['totals']==n,'Exact count probabilities')
            shape='constant' if q[0]==q[1]==q[2] else 'nondecreasing' if q[0]<=q[1]<=q[2] else 'nonincreasing' if q[0]>=q[1]>=q[2] else 'peak' if q[1]>max(q[0],q[2]) else 'valley'
            require(row['shape']==shape and set(row['modes'])==set(MODES),'Complete shape and weight modes');shapes.append(shape)
            for mode in MODES:
                weights=[F(1,m)]*3 if mode=='equal' else [F(sum(n),pool)]*3 if mode=='common_physical' else [F(x,y) for x,y in zip(n,totals)]
                require([dist.exact(x) for x in row['modes'][mode]['weights']]==weights,'Exact normalized weights')
                require(set(row['modes'][mode]['steps'])=={'22-23','23-24'},'Both adjacent steps')
                for j,(d,e) in enumerate(STEPS):
                    key=d+'-'+e;diff=F(a[j+1]*n[j]-a[j]*n[j+1],n[j]*n[j+1])
                    direct=F(a[j+1],totals[j+1])-F(a[j],totals[j]) if mode=='own_physical' else diff*weights[j]
                    assignment=diff*(weights[j]+weights[j+1])/2
                    composition=(F(a[j],n[j])+F(a[j+1],n[j+1]))*(weights[j+1]-weights[j])/2
                    values=dict(contribution=direct,assignment=assignment,composition=composition)
                    saved=row['modes'][mode]['steps'][key]
                    require(set(saved)==set(values) and all(dist.exact(saved[k])==v for k,v in values.items()) and direct==assignment+composition,'Independent bin contributions and symmetric parts')
                    expected[mode].setdefault(key,[]).append(values);checked+=1
            guard()
        ref[bank]=expected
        require(set(out['summaries'])==set(MODES),'All summary modes')
        block=next(b for b in comparison['analyses'][bank]['blocks'] if (b['quarter'],b['region'])==(2,'copy1'))
        for mode in MODES:
            summary=out['summaries'][mode];require(set(summary['steps'])=={'22-23','23-24'} and set(summary['groups'])==set(SHAPES),'Complete steps and five groups')
            for key,values in expected[mode].items():
                c=[v['contribution'] for v in values];u=sum((x for x in c if x>0),F());d=sum((-x for x in c if x<0),F());s=summary['steps'][key]
                require(s['positive_ids']==[ids[i] for i,x in enumerate(c) if x>0] and s['negative_ids']==[ids[i] for i,x in enumerate(c) if x<0] and s['zero_ids']==[ids[i] for i,x in enumerate(c) if not x],'All signs including zero')
                for name,value in dict(positive=u,negative_magnitude=d,net=sum(c),gross=u+d,assignment=sum(v['assignment'] for v in values),composition=sum(v['composition'] for v in values)).items():require(dist.exact(s[name])==value,'Exact gross/net/part accounting')
                require((s['cancelled_fraction'] is None if u+d==0 else dist.exact(s['cancelled_fraction'])==2*min(u,d)/(u+d)),'Cancellation with explicit zero-mass case')
                require(sum(c)==dist.exact(block['comparisons'][key]['modes'][mode]['delta_mean_q']),'Frozen B6ci aggregate')
                if mode=='own_physical':
                    for name in ('assignment','composition'):require(dist.exact(s[name])==dist.exact(block['comparisons'][key]['own_physical_decomposition'][name]),'Frozen symmetric parts')
                for shape in SHAPES:
                    selected=[i for i,x in enumerate(shapes) if x==shape];g=summary['groups'][shape]
                    require(g['ids']==[ids[i] for i in selected] and g['count']==len(selected) and set(g['steps'])=={'22-23','23-24'},'Exhaustive shape groups')
                    require(dist.exact(g['steps'][key])==sum((c[i] for i in selected),F()),'Exact contribution by shape')
            require(sum(dist.exact(s['net']) for s in summary['steps'].values())==dist.exact(block['comparisons']['22-24']['modes'][mode]['delta_mean_q']),'Two legs telescope to frozen endpoint change')
    for mode in MODES:
        require(set(result['between_banks'][mode])=={'22-23','23-24'},'All between-bank steps')
        for key,saved in result['between_banks'][mode].items():
            left=[v['contribution'] for v in ref['old'][mode][key]];right=[v['contribution'] for v in ref['new'][mode][key]];delta=[b-a for a,b in zip(left,right)]
            require(saved['deltas']==[dict(inventory_id=i,delta=dist.rational(x)) for i,x in zip(ids,delta)],'Every between-bank contribution delta')
            require(dist.exact(saved['net_difference'])==sum(delta) and dist.exact(saved['absolute_difference'])==sum(map(abs,delta)),'Signed versus absolute contribution change')
            require(len(saved['sign_matrix'])==9,'All nine sign cells')
            for cell,(x,y) in zip(saved['sign_matrix'],((x,y) for x in (-1,0,1) for y in (-1,0,1))):
                selected=[i for i,(a,b) in enumerate(zip(left,right)) if (1 if a>0 else -1 if a<0 else 0)==x and (1 if b>0 else -1 if b<0 else 0)==y]
                require((cell['old_sign'],cell['new_sign'])==(x,y) and cell['ids']==[ids[i] for i in selected] and cell['count']==len(selected),'Complete sign correspondence')
                require(dist.exact(cell['old_sum'])==sum((left[i] for i in selected),F()) and dist.exact(cell['new_sum'])==sum((right[i] for i in selected),F()),'Sign-cell mass conservation')
    require(result['status']=='completed' and result['new_source_queries']==0 and result['independent_samples'] is False,'Bounded interpretation')
    return dict(status='completed',verdict='verified-inventory-contributions',inventories=m,banks=2,contributions_checked=checked,
        aggregate_steps_checked=12,sign_cells_checked=54,source='frozen integer bins and literal inventory identities; no new pair or certificate replay',
        shared_helpers='input block selection and rational serialization; producer not called by checker')
