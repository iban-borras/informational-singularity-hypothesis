"""B6di: pair-weighted ratios and unweighted scores on unchanged domains."""
from collections import Counter
from fractions import Fraction as F
from .inventory_peak_decomposition import BANKS,DEPTHS,EDGES,require

DOMAINS=('exact_own','sample_own','sample_joint')
METRICS=('score','pair_ratio','ratio_offset','covariance_correction','total_offset')


def moments(rows):
    total=sum(w for a,b,w in rows);positive=sum(w for a,b,w in rows if a+b)
    sa=sum(a*w for a,b,w in rows);sb=sum(b*w for a,b,w in rows)
    result=dict(total_weight=total,support_weight=positive,zero_weight=total-positive,
                unconditional_a=str(F(sa,total)) if total else None,unconditional_b=str(F(sb,total)) if total else None)
    fields=('mean_d','score','pair_ratio','covariance','covariance_correction','ratio_offset','total_offset')
    if not positive:return result|{k:None for k in fields}
    ed=F(sa+sb,positive);es=sum((w*F(b,a+b) for a,b,w in rows if a+b),F())/positive
    ratio=F(sb,sa+sb);cov=F(sb,positive)-ed*es
    return result|{k:str(v) for k,v in dict(mean_d=ed,score=es,pair_ratio=ratio,covariance=cov,covariance_correction=-cov/ed,ratio_offset=ratio-F(1,2),total_offset=es-F(1,2)).items()}


def mean(values):return str(sum(map(F,values),F())/len(values)) if values and None not in values else None


def build(marginals,core,guard=lambda:None,notify=lambda a,b:None):
    cells={};ids=marginals['inventory_ids']
    for label,cell in marginals['cells'].items():
        source=core['cells'][label];entries=[]
        for i,e in enumerate(cell['inventories']):
            guard();own=Counter(tuple(r['bins'][i]) for r in source['records']);joint=Counter(tuple(r['bins'][i]) for r in source['records'] if r['score'] is not None)
            domains=dict(exact_own=moments(e['distribution']['weights']),sample_own=moments([[a,b,w] for (a,b),w in own.items()]),sample_joint=moments([[a,b,w] for (a,b),w in joint.items()]))
            N,rg,rh,mc,md=e['parameters'];expected=F(rg*rh*mc*md,N*(N-1)) if N>=2 else F()
            require(domains['exact_own']['unconditional_a']==domains['exact_own']['unconditional_b']==str(expected),'Analytic pair balance')
            entries.append(dict(inventory_id=e['inventory_id'],parameters=e['parameters'],expected_pair_count=str(expected),domains=domains))
        profiles={d:{k:mean([e['domains'][d][k] for e in entries]) for k in METRICS} for d in DOMAINS}
        cells[label]=dict(attempts=source['attempts'],inventories=entries,means=profiles,undefined={d:{k:[e['inventory_id'] for e in entries if e['domains'][d][k] is None] for k in METRICS} for d in DOMAINS})
        notify(len(cells),6)
    profiles={b:{d:{k:[cells[f'{b}:B{depth}']['means'][d][k] for depth in DEPTHS] for k in METRICS} for d in DOMAINS} for b in BANKS}
    peaks={b:{d:{k:None if None in v else F(v[1])>max(F(v[0]),F(v[2])) for k,v in sub.items()} for d,sub in p.items()} for b,p in profiles.items()}
    edges={b:{d:{name:{k:str(F(cells[f'{b}:B{y}']['means'][d][k])-F(cells[f'{b}:B{x}']['means'][d][k])) if cells[f'{b}:B{x}']['means'][d][k] is not None and cells[f'{b}:B{y}']['means'][d][k] is not None else None for k in METRICS} for name,x,y in EDGES} for d in DOMAINS} for b in BANKS}
    return dict(status='completed',inventory_ids=ids,cells=cells,profiles=profiles,strict_b23_peak=peaks,edges=edges,primary_score_changed=False,pooled_across_inventories=False,new_assignments=False,generator_law_claim=False)


def verify(marginals,core,result,guard=lambda:None,notify=lambda a,b:None):
    require(result['status']=='completed' and all(result[k] is False for k in ('primary_score_changed','pooled_across_inventories','new_assignments','generator_law_claim')),'Declared scope')
    ids=marginals['inventory_ids'];labels={f'{b}:B{d}' for b in BANKS for d in DEPTHS}
    require(ids==core['inventory_ids']==result['inventory_ids'] and len(set(ids))==len(ids)>0,'Inventory identities')
    require(set(marginals['cells'])==set(core['cells'])==set(result['cells'])==labels,'Complete sources')
    checked=0;allmeans={}
    def fmt(x):return str(x) if x is not None else None
    def average(v):return fmt(sum((F(x) for x in v),F())/len(v)) if v and all(x is not None for x in v) else None
    def independently_measure(rows):
        require(all(len(r)==3 and all(type(x) is int and x>=0 for x in r) and r[2]>0 for r in rows),'Integer weighted bins')
        mass=sum(r[2] for r in rows);rows_positive=[r for r in rows if r[0]+r[1]];n=sum(w for a,b,w in rows_positive)
        xsum=sum(a*w for a,b,w in rows);ysum=sum(b*w for a,b,w in rows)
        answer=dict(total_weight=mass,support_weight=n,zero_weight=mass-n,unconditional_a=fmt(F(xsum,mass)) if mass else None,unconditional_b=fmt(F(ysum,mass)) if mass else None)
        if n:
            dbar=F(sum((a+b)*w for a,b,w in rows_positive),n)
            sbar=sum((F(b*w,(a+b)*n) for a,b,w in rows_positive),F())
            centered=sum((w*(a+b-dbar)*(F(b,a+b)-sbar) for a,b,w in rows_positive),F())/n
            ratio=F(ysum,xsum+ysum);correction=-centered/dbar
            require(sbar-F(1,2)==ratio-F(1,2)+correction,'Weighted centered-covariance identity')
            values=dict(mean_d=dbar,score=sbar,pair_ratio=ratio,covariance=centered,covariance_correction=correction,ratio_offset=ratio-F(1,2),total_offset=sbar-F(1,2))
        else:values={k:None for k in ('mean_d','score','pair_ratio','covariance','covariance_correction','ratio_offset','total_offset')}
        return answer|{k:fmt(v) for k,v in values.items()}
    for label,source in core['cells'].items():
        marginal=marginals['cells'][label];actual=result['cells'][label];own=[{} for _ in ids];joint=[{} for _ in ids]
        require(source['attempts']==len(source['records'])>0,'Fixed nonempty lot')
        for j,row in enumerate(source['records']):
            guard();require(row['index']==j and len(row['bins'])==len(ids),'Complete ordered records')
            require(all(len(p)==2 and all(type(v) is int and v>=0 for v in p) for p in row['bins']),'Nonnegative sample bins')
            lost=[i for i,(a,b) in zip(ids,row['bins']) if a+b==0];require(row['lost_support_inventory_ids']==lost,'Sample support')
            score=sum((F(b,a+b) for a,b in row['bins']),F())/len(ids) if not lost else None
            require(row['score']==fmt(score),'Sample score')
            for i,p in enumerate(row['bins']):
                key=tuple(p);own[i][key]=own[i].get(key,0)+1
                if score is not None:joint[i][key]=joint[i].get(key,0)+1
        entries=[];require(len(marginal['inventories'])==len(ids),'Complete exact laws')
        for i,e in enumerate(marginal['inventories']):
            guard();require(e['inventory_id']==ids[i],'Inventory order');law=e['distribution'];params=e['parameters'];N,rg,rh,mc,md=params
            require(all(type(x) is int and x>=0 for x in params) and rg+rh<=N and mc+md<=N,'Feasible certified parameters')
            expected=F(rg*rh,N)*F(mc*md,N-1) if N>1 else F()
            require(sum(w for a,b,w in law['weights'])==law['denominator'],'Exact normalization')
            domains={d:independently_measure(rows) for d,rows in zip(DOMAINS,[law['weights'],[[a,b,w] for (a,b),w in own[i].items()],[[a,b,w] for (a,b),w in joint[i].items()]])}
            exact=domains['exact_own'];require(exact['unconditional_a']==exact['unconditional_b']==str(expected),'Exact law and analytic expectation')
            require(exact['support_weight']==law['support_weight'] and exact['zero_weight']==law['unsupported_weight'],'Exact support preserved')
            if exact['support_weight']:require(exact['pair_ratio']=='1/2' and exact['ratio_offset']=='0' and exact['total_offset']==exact['covariance_correction'],'Marginal symmetry certificate')
            for domain,key in [('exact_own','exact_marginal'),('sample_own','sample_marginal'),('sample_joint','joint')]:require(domains[domain]['score']==e['means'][key],'Unchanged preceding score')
            require(domains['sample_own']['support_weight']==e['own_support'] and domains['sample_joint']['support_weight']==e['joint_support'],'Preceding support')
            entries.append(dict(inventory_id=ids[i],parameters=params,expected_pair_count=str(expected),domains=domains));checked+=3
        means={d:{k:average([e['domains'][d][k] for e in entries]) for k in METRICS} for d in DOMAINS}
        for domain,key in [('exact_own','exact_marginal'),('sample_own','sample_marginal'),('sample_joint','joint')]:require(means[domain]['score']==marginal['means'][key],'Unchanged preceding aggregate')
        for d in DOMAINS:
            if means[d]['score'] is not None:require(F(means[d]['total_offset'])==F(means[d]['ratio_offset'])+F(means[d]['covariance_correction']),'Unpooled equal-inventory balance')
        expected=dict(attempts=source['attempts'],inventories=entries,means=means,undefined={d:{k:[e['inventory_id'] for e in entries if e['domains'][d][k] is None] for k in METRICS} for d in DOMAINS})
        require(actual==expected,'All per-inventory moments and aggregates');allmeans[label]=means;notify(len(allmeans),6)
    profiles={b:{d:{k:[allmeans[f'{b}:B{depth}'][d][k] for depth in DEPTHS] for k in METRICS} for d in DOMAINS} for b in BANKS}
    peaks={b:{d:{k:None if any(x is None for x in vs) else min(F(vs[1])-F(vs[0]),F(vs[1])-F(vs[2]))>0 for k,vs in v.items()} for d,v in p.items()} for b,p in profiles.items()}
    edges={b:{d:{name:{k:fmt(F(allmeans[f'{b}:B{y}'][d][k])-F(allmeans[f'{b}:B{x}'][d][k])) if allmeans[f'{b}:B{x}'][d][k] is not None and allmeans[f'{b}:B{y}'][d][k] is not None else None for k in METRICS} for name,x,y in EDGES} for d in DOMAINS} for b in BANKS}
    require(result['profiles']==profiles and result['edges']==edges and result['strict_b23_peak']==peaks,'All profiles, edges and peaks')
    return dict(verdict='verified-pair-balance',domain_rows_checked=checked,exact_balance_certificates=checked//3,records_checked=sum(c['attempts'] for c in core['cells'].values()),centered_covariance_verifier=True,physical_recount_repeated=False)
