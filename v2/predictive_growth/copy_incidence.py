"""B6fq exact moment and linear certificates before bounded cube fallback."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, lcm, prod
import re


PAIR_CAP = 2500000


def boundary(cert):
    ids = sorted({t for t in cert['root'] if type(t) is int})
    assert 0 < len(ids) <= 128 and len(cert['root']) <= 4096
    lookup = {o:i for i,o in enumerate(ids)}
    bits = [cert['nodes'][o]['value'] for o in ids]
    assert all(type(v) is int and v in (0,1) for v in bits)
    root = [lookup[t] if type(t) is int else t for t in cert['root']]
    assert all(type(t) is int or t in ('(',')') for t in root)
    word = ''.join(str(bits[t]) if type(t) is int else t for t in root)
    assert word == cert['source']
    assert cert['copy_classes'] == [dict(origin=o,positions=[p for p,t in enumerate(cert['root']) if type(t) is int and t==o]) for o in ids]
    return root, bits, ids


def structure(root, bits, geometry, guard):
    from .hybrid_closure import trace
    word = ''.join(str(bits[t]) if type(t) is int else t for t in root)
    record = trace(word, geometry, guard)
    runs = [(m.start(),m.end()) for m in re.finditer('[01]+', word)]
    weights = [root.count(o) for o in range(len(bits))]
    strata = [dict(weight=w,origins=[o for o,m in enumerate(weights) if m==w]) for w in sorted(set(weights))]
    for s in strata:s['zeros']=sum(bits[o]==0 for o in s['origins'])
    rows = [[int(o in s['origins']) for o in range(len(bits))] for s in strata]
    rows += [[root[a:z].count(o) for o in range(len(bits))] for a,z in runs]
    targets = [sum(a*(1-b) for a,b in zip(row,bits)) for row in rows]
    assert len(rows)<=640
    outputs, skeleton, profiles = [], [], []
    for chunk in record['chunks']:
        for t in chunk['tokens'][chunk['drop']:]:
            if t['value'] not in '01':skeleton.append(t['value']);continue
            a,z=t['source'];span=(a+1,z-1) if t['kind']=='and' else (a,z)
            ids=root[span[0]:span[1]];assert ids and all(type(o)is int for o in ids)
            skeleton.append(len(outputs))
            outputs.append(dict(constant=1,origins=sorted(set(ids)),kind=t['kind']))
            if t['kind']=='and':
                index=runs.index(span);counts=Counter(ids)
                profiles.append(dict(output=len(outputs)-1,run=index,span=list(span),
                                     incidence=[[o,counts[o]] for o in sorted(counts)],
                                     zeros=targets[len(strata)+index],uniform=len(set(counts.values()))==1))
    assert len(outputs)<=4096
    mapping=dict(outputs=outputs,skeleton=skeleton,
                 chunks=[{k:c[k] for k in ('start','stop','drop')} for c in record['chunks']],
                 blocks=[{k:b[k] for k in ('start','stop')} for b in record['blocks']])
    supports=sorted({tuple(q['origins']) for q in outputs if len(q['origins'])>=2})
    return dict(source=word,weights=weights,strata=strata,runs=[list(s) for s in runs],
                rows=rows,targets=targets,mapping=mapping,profiles=profiles,supports=[list(s) for s in supports])


def polynomial(supports):
    coeff=defaultdict(Fraction)
    for s in supports:
        for edge in combinations(s,2):coeff[edge]+=Fraction(1,len(supports)*comb(len(s),2))
    denominator=lcm(*(v.denominator for v in coeff.values())) if coeff else 1
    return denominator, [[a,b,int(v*denominator)] for (a,b),v in sorted(coeff.items())]


def score(supports, zeros):
    if not supports:return None
    return sum((Fraction(comb(sum(zeros[o] for o in s),2),comb(len(s),2)) for s in supports),Fraction())/len(supports)


def moments(strata,supports,edges,denominator,guard):
    count=prod(comb(len(s['origins']),s['zeros']) for s in strata)
    if not supports:return dict(status='no-support',size=count)
    pairs=len(edges)*(len(edges)+1)//2
    if pairs>PAIR_CAP:return dict(status='unresolved-cost',size=count,edge_pairs=pairs)
    group={o:i for i,s in enumerate(strata) for o in s['origins']}
    def signature(ids):return tuple(sorted(Counter(group[o] for o in ids).items()))
    def probability(sig):return prod((Fraction(comb(strata[i]['zeros'],r),comb(len(strata[i]['origins']),r)) for i,r in sig),start=Fraction(1))
    first=defaultdict(int);second=defaultdict(int);steps=0
    for i,(a,b,w) in enumerate(edges):
        first[signature((a,b))]+=w
        for j in range(i,len(edges)):
            c,d,v=edges[j];second[signature({a,b,c,d})]+=w*v*(1 if i==j else 2)
            steps+=1
            if steps%1024==0:guard()
    mean=sum((v*probability(k) for k,v in first.items()),Fraction())/denominator
    square=sum((v*probability(k) for k,v in second.items()),Fraction())/(denominator**2)
    variance=square-mean**2;assert variance>=0
    return dict(status='mobile' if variance else 'constant',size=count,edge_pairs=pairs,
                mean=str(mean),second_moment=str(square),variance=str(variance))


def propagate(rows,targets,original,guard):
    fixed={};actions=[]
    while True:
        changed=False
        for r,(row,target) in enumerate(zip(rows,targets)):
            guard();remaining=[(o,a) for o,a in enumerate(row) if a and o not in fixed]
            residual=target-sum(row[o]*v for o,v in fixed.items());total=sum(a for o,a in remaining)
            assert 0<=residual<=total
            for o,a in remaining:
                value=0 if residual<a else 1 if residual>total-a else None
                if value is not None:
                    assert original[o]==value
                    fixed[o]=value;actions.append(dict(row=r,origin=o,value=value));changed=True;break
        if not changed:break
    return fixed,actions


def span_certificate(rows,targets,supports,guard):
    basis={}
    for i,row in enumerate(rows):
        guard();v=list(map(Fraction,row));representation={i:Fraction(1)}
        for pivot,(bv,bc) in sorted(basis.items()):
            factor=v[pivot]
            if not factor:continue
            v=[x-factor*y for x,y in zip(v,bv)]
            for key,value in bc.items():
                representation[key]=representation.get(key,Fraction())-factor*value
                if not representation[key]:del representation[key]
        pivot=next((i for i,x in enumerate(v) if x),None)
        if pivot is not None:
            factor=v[pivot];basis[pivot]=([x/factor for x in v],{i:x/factor for i,x in representation.items()})
        else:assert sum(targets[j]*v for j,v in representation.items())==0
    certificates=[]
    for support in supports:
        guard();v=[Fraction(int(o in support)) for o in range(len(rows[0]))];representation={}
        for pivot,(bv,bc) in sorted(basis.items()):
            factor=v[pivot]
            if not factor:continue
            v=[x-factor*y for x,y in zip(v,bv)]
            for key,value in bc.items():representation[key]=representation.get(key,Fraction())+factor*value
        if any(v):certificates.append(None);continue
        value=sum(targets[j]*v for j,v in representation.items());assert value.denominator==1
        certificates.append(dict(zero_origins=int(value),combination=[[j,str(v)] for j,v in sorted(representation.items()) if v]))
    return certificates


def small_cube(rows,targets,supports,fixed,original,guard):
    free=[o for o in range(len(original)) if o not in fixed]
    if len(free)>14:return dict(status='unresolved-cost',free_origins=len(free))
    residual=[t-sum(row[o]*v for o,v in fixed.items()) for row,t in zip(rows,targets)]
    reduced=[[(i,row[o]) for i,o in enumerate(free) if row[o]] for row in rows]
    values=set();count=0;witness=None;observed=score(supports,original)
    for bits in product((0,1),repeat=len(free)):
        guard()
        if not all(sum(a*bits[i] for i,a in row)==t for row,t in zip(reduced,residual)):continue
        z=[fixed.get(o,0) for o in range(len(original))]
        for o,v in zip(free,bits):z[o]=v
        value=score(supports,z);values.add(value);count+=1
        if value!=observed and witness is None:witness=z
    assert count and observed in values
    return dict(status='mobile' if len(values)>1 else 'constant',method='complete-small-cube',
                free_origins=len(free),size=count,values=[str(v) for v in sorted(values)],witness_zeros=witness)


def analyse(root,bits,geometry,guard=lambda:None):
    data=structure(root,bits,geometry,guard);supports=data['supports'];z=[1-v for v in bits]
    denominator,edges=polynomial(supports)
    a=moments(data['strata'],supports,edges,denominator,guard)
    observed=score(supports,z)
    fixed,actions=propagate(data['rows'],data['targets'],z,guard)
    rows=[list(r) for r in data['rows']];targets=list(data['targets'])
    for o,v in sorted(fixed.items()):rows.append([int(j==o) for j in range(len(z))]);targets.append(v)
    certificates=span_certificate(rows,targets,supports,guard) if supports else []
    if not supports:b=dict(status='no-support')
    elif all(c is not None for c in certificates):
        value=sum((Fraction(comb(c['zero_origins'],2),comb(len(s),2)) for s,c in zip(supports,certificates)),Fraction())/len(supports)
        assert value==observed
        b=dict(status='constant',method='linear-support-certificates',value=str(value),size=None)
    else:b=small_cube(data['rows'],data['targets'],supports,fixed,z,guard)
    return dict(structure=data,polynomial=dict(denominator=denominator,edges=edges),
                original_C=None if observed is None else str(observed),A=a,B=b,
                forced_actions=actions,fixed_origins=[[o,v] for o,v in sorted(fixed.items())],support_certificates=certificates)
