"""B6dh: exact marginal reference, distinct from joint-support sample means."""
from collections import Counter
from fractions import Fraction as F
from math import comb, lcm
from .inventory_peak_decomposition import BANKS, DEPTHS, EDGES, require

KINDS=('joint','sample_marginal','exact_marginal','conditioning_contrast','sampling_discrepancy','total_difference')


def choose(n,k):
    return comb(n,k) if 0<=k<=n else 0


def distribution(N,rg,rh,mc,md,guard=lambda:None):
    """Two successive row draws; integer weights over a common denominator."""
    require(all(type(v) is int and v>=0 for v in (N,rg,rh,mc,md)) and rg+rh<=N and mc+md<=N,'Feasible marginal parameters')
    other=N-mc-md;weights=Counter();den=comb(N,rg)*comb(N-rg,rh)
    for a in range(min(rg,mc)+1):
        guard()
        for b in range(min(rg-a,md)+1):
            og=rg-a-b;w=comb(mc,a)*comb(md,b)*choose(other,og)
            if not w:continue
            for c in range(min(rh,mc-a)+1):
                for d in range(min(rh-c,md-b)+1):
                    z=w*comb(mc-a,c)*comb(md-b,d)*choose(other-og,rh-c-d)
                    if z:weights[a*d,b*c]+=z
    require(sum(weights.values())==den,'Row-draw normalization')
    supported=sum(w for (a,b),w in weights.items() if a+b)
    mean=sum((w*F(b,a+b) for (a,b),w in weights.items() if a+b),F())/supported if supported else None
    return dict(weights=[[a,b,w] for (a,b),w in sorted(weights.items())],denominator=den,support_weight=supported,unsupported_weight=den-supported,support_probability=str(F(supported,den)),mean=str(mean) if mean is not None else None)


def rectangle(pair,n):
    require(len(pair)==2 and all(len(p['quadratic'])==1 for p in pair),'Single-monomial bins')
    a,b,k=pair[0]['quadratic'][0];x,y,t=pair[1]['quadratic'][0]
    g,c=divmod(a,n);h,d=divmod(b,n)
    require(k==t==1 and g!=h and c!=d and sorted((x,y))==sorted((g*n+d,h*n+c)),'Crossed rectangle orientation')
    return g,h,c,d


def average(values):
    return sum(values,F())/len(values) if values and all(v is not None for v in values) else None


def differences(joint,sample,exact):
    return dict(joint=joint,sample_marginal=sample,exact_marginal=exact,
                conditioning_contrast=joint-sample if joint is not None and sample is not None else None,
                sampling_discrepancy=sample-exact if sample is not None and exact is not None else None,
                total_difference=joint-exact if joint is not None and exact is not None else None)


def strings(values):return {k:str(v) if v is not None else None for k,v in values.items()}


def build(alignment,core,guard=lambda:None,notify=lambda a,b:None):
    ids=alignment['inventory_ids'];cells={};cache={};done=0
    for model in alignment['models']:
        label=model['label'];source=core['cells'][label];rows=model['row_margins'];cols=model['column_margins'];N=sum(rows);entries=[]
        for i,(identity,pair) in enumerate(zip(ids,model['polynomials'])):
            guard();g,h,c,d=rectangle(pair,len(cols));params=(N,rows[g],rows[h],cols[c],cols[d])
            if params not in cache:cache[params]=distribution(*params,guard)
            exact=cache[params];own=[];joint=[]
            for record in source['records']:
                a,b=record['bins'][i]
                if a+b:own.append(F(b,a+b))
                if record['score'] is not None:joint.append(F(b,a+b))
            e=F(exact['mean']) if exact['mean'] is not None else None
            entries.append(dict(inventory_id=identity,coordinates=[g,h,c,d],parameters=list(params),distribution=exact,
                                own_support=len(own),lost_support=len(source['records'])-len(own),joint_support=len(joint),
                                means=strings(differences(average(joint),average(own),e))))
        centres={k:average([F(e['means'][k]) if e['means'][k] is not None else None for e in entries]) for k in KINDS}
        require((str(centres['joint']) if centres['joint'] is not None else None)==source['means']['core'],'Inherited joint centre')
        cells[label]=dict(attempts=len(source['records']),inventories=entries,means=strings(centres),undefined={k:[e['inventory_id'] for e in entries if e['means'][k] is None] for k in KINDS})
        done+=1;notify(done,6)
    profiles={b:{k:[cells[f'{b}:B{d}']['means'][k] for d in DEPTHS] for k in KINDS} for b in BANKS}
    peaks={b:{k:None if None in v else F(v[1])>max(F(v[0]),F(v[2])) for k,v in p.items()} for b,p in profiles.items()}
    edges={b:{name:{k:str(F(cells[f'{b}:B{y}']['means'][k])-F(cells[f'{b}:B{x}']['means'][k])) if cells[f'{b}:B{x}']['means'][k] is not None and cells[f'{b}:B{y}']['means'][k] is not None else None for k in KINDS} for name,x,y in EDGES} for b in BANKS}
    return dict(status='completed',inventory_ids=ids,cells=cells,profiles=profiles,strict_b23_peak=peaks,edges=edges,new_assignments=False,independent_inventories=False,generator_law_claim=False)


def column_distribution(N,rg,rh,mc,md,guard=lambda:None):
    """Independent column allocations across three regions, counting literals."""
    ro=N-rg-rh;weights=Counter();den=comb(N,mc)*comb(N-mc,md)
    for a in range(min(mc,rg)+1):
        guard()
        for c in range(min(mc-a,rh)+1):
            co=mc-a-c
            if co>ro:continue
            first=comb(rg,a)*comb(rh,c)*comb(ro,co)
            for b in range(min(md,rg-a)+1):
                for d in range(min(md-b,rh-c)+1):
                    do=md-b-d
                    if 0<=do<=ro-co:
                        weights[a*d,b*c]+=first*comb(rg-a,b)*comb(rh-c,d)*comb(ro-co,do)
    require(sum(weights.values())==den,'Column-allocation normalization')
    return weights,den


def verify(alignment,core,result,guard=lambda:None,notify=lambda a,b:None):
    """Independent integer weights, sample rational arithmetic and aggregation."""
    require(result['status']=='completed' and all(result[k] is False for k in ('new_assignments','independent_inventories','generator_law_claim')),'Declared scope')
    ids=alignment['inventory_ids'];labels={f'{b}:B{d}' for b in BANKS for d in DEPTHS}
    require(ids==result['inventory_ids']==core['inventory_ids'] and len(set(ids))==len(ids)>0,'Inventory identity')
    require(set(result['cells'])==set(core['cells'])=={m['label'] for m in alignment['models']}==labels,'Complete fixed sources')
    checked=0;bins_checked=0;allmeans={};cache={}
    def mean(values):
        if not values or any(v is None for v in values):return None
        den=lcm(*(v.denominator for v in values));return F(sum(v.numerator*(den//v.denominator) for v in values),len(values)*den)
    def fmt(v):return str(v) if v is not None else None
    for model in alignment['models']:
        label=model['label'];source=core['cells'][label];cell=result['cells'][label];rows=model['row_margins'];cols=model['column_margins'];N=sum(rows);n=len(cols)
        require(all(type(x) is int and x>=0 for x in rows+cols) and N==sum(cols),'Integer source margins')
        require(len(model['polynomials'])==len(cell['inventories'])==len(ids),'Every inventory')
        require(cell['attempts']==source['attempts']==len(source['records'])>0,'All attempts retained')
        joint_records=[]
        for j,r in enumerate(source['records']):
            guard();bs=r['bins'];require(r['index']==j and len(bs)==len(ids) and all(len(p)==2 and all(type(x) is int and x>=0 for x in p) for p in bs),'Complete ordered nonnegative bins')
            lost=[i for i,(a,b) in zip(ids,bs) if a+b==0];require(lost==r['lost_support_inventory_ids'],'Source support per record')
            q=mean([F(b,a+b) for a,b in bs]) if not lost else None
            require(r['score']==fmt(q),'Source joint score')
            joint_records.append(q is not None)
        require(sum(joint_records)==source['core_support'],'Source joint support')
        expected_entries=[]
        for i,(identity,pair,actual) in enumerate(zip(ids,model['polynomials'],cell['inventories'])):
            require(len(pair)==2 and all(len(p['quadratic'])==1 for p in pair),'Raw single products')
            variables=[]
            for p in pair:
                u,v,k=p['quadratic'][0];require(k==1,'Unit coefficient');variables.append({divmod(u,n),divmod(v,n)})
            require(all(len(v)==2 for v in variables),'Two different factors')
            g,c=sorted(variables[0])[0];h,d=sorted(variables[0])[1]
            require(0<=g<h<len(rows) and 0<=c<n and 0<=d<n and c!=d and variables[1]=={(g,d),(h,c)},'Independent crossed-bin coordinates')
            params=(N,rows[g],rows[h],cols[c],cols[d])
            if params not in cache:cache[params]=column_distribution(*params,guard)
            weights,den=cache[params];law=actual['distribution'];rows_out=law['weights']
            require(all(len(r)==3 and all(type(x) is int and x>=0 for x in r) and r[2]>0 for r in rows_out),'Positive integer law weights')
            observed={(a,b):w for a,b,w in rows_out};require(len(observed)==len(rows_out) and rows_out==sorted(rows_out),'No duplicated bins; canonical order')
            pd=law['denominator'];require(type(pd) is int and pd>0 and set(observed)==set(weights),'Complete marginal bin support')
            require(sum(observed.values())==pd and all(observed[k]*den==weights[k]*pd for k in weights),'Independent exact probability of every bin')
            ps=sum(w for (a,b),w in observed.items() if a+b);support=sum(w for (a,b),w in weights.items() if a+b)
            terms=[(F(b,a+b),w) for (a,b),w in weights.items() if a+b];lcd=lcm(*(v.denominator for v,w in terms))
            exact=F(sum(v.numerator*(lcd//v.denominator)*w for v,w in terms),lcd*support) if support else None
            require(law==dict(weights=rows_out,denominator=pd,support_weight=ps,unsupported_weight=pd-ps,support_probability=str(F(support,den)),mean=fmt(exact)),'All exact support and mean fields')
            own=[];joint=[]
            for j,r in enumerate(source['records']):
                a,b=r['bins'][i]
                if a+b:own.append(F(b,a+b))
                if joint_records[j]:joint.append(F(b,a+b))
            jmean,smean=mean(joint),mean(own)
            vals=dict(joint=jmean,sample_marginal=smean,exact_marginal=exact,
                      conditioning_contrast=jmean-smean if jmean is not None and smean is not None else None,
                      sampling_discrepancy=smean-exact if smean is not None and exact is not None else None,
                      total_difference=jmean-exact if jmean is not None and exact is not None else None)
            expected=dict(inventory_id=identity,coordinates=[g,h,c,d],parameters=list(params),distribution=law,own_support=len(own),lost_support=len(source['records'])-len(own),joint_support=len(joint),means={k:fmt(v) for k,v in vals.items()})
            require(actual==expected,'Exact marginal and empirical row')
            if all(v is not None for v in vals.values()):require(vals['total_difference']==vals['conditioning_contrast']+vals['sampling_discrepancy'],'Per-inventory balance')
            expected_entries.append(expected);checked+=1;bins_checked+=len(weights)
        centres={k:mean([F(e['means'][k]) if e['means'][k] is not None else None for e in expected_entries]) for k in KINDS}
        require(fmt(centres['joint'])==source['means']['core'],'Inherited joint mean')
        require(cell==dict(attempts=source['attempts'],inventories=expected_entries,means={k:fmt(v) for k,v in centres.items()},undefined={k:[e['inventory_id'] for e in expected_entries if e['means'][k] is None] for k in KINDS}),'All source aggregates')
        if all(v is not None for v in centres.values()):require(centres['total_difference']==centres['conditioning_contrast']+centres['sampling_discrepancy'],'Source balance')
        allmeans[label]=centres;notify(len(allmeans),6)
    profiles={};edges={};peaks={}
    for bank in BANKS:
        profiles[bank]={k:[fmt(allmeans[f'{bank}:B{d}'][k]) for d in DEPTHS] for k in KINDS}
        peaks[bank]={k:None if any(v is None for v in vs) else min(F(vs[1])-F(vs[0]),F(vs[1])-F(vs[2]))>0 for k,vs in profiles[bank].items()}
        edges[bank]={name:{k:fmt(allmeans[f'{bank}:B{b}'][k]-allmeans[f'{bank}:B{a}'][k]) if allmeans[f'{bank}:B{a}'][k] is not None and allmeans[f'{bank}:B{b}'][k] is not None else None for k in KINDS} for name,a,b in EDGES}
    require(result['profiles']==profiles and result['edges']==edges and result['strict_b23_peak']==peaks,'Profiles, edges, peaks and undefined values')
    return dict(verdict='verified-exact-rectangle-marginals',marginals_checked=checked,bin_probabilities_checked=bins_checked,records_checked=sum(c['attempts'] for c in core['cells'].values()),independent_weight_construction=True,physical_recount_repeated=False)
