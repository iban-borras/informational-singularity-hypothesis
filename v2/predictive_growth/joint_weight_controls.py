"""B6bo A: exact bit-block permutations on fixed synthetic parenthesis forests."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from itertools import permutations

from . import joint_chain_weights as joint, maximum_chains as chains

RANKS = (2,3,4,5,6)
STOPS = joint.INTERNAL
LENGTHS = (0,1,3,7,15)
require = joint.require


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode('ascii')).hexdigest().upper()


def rational(value): return joint.ratio(value.numerator,value.denominator)
def fraction(value): return Fraction(value['numerator'],value['denominator'])
def gap(stats): return fraction(stats['mean_R_W'])-fraction(stats['mean_R']) if stats['L'] else None


def plan():
    return [dict(label=f'r{rank}_{stop}',rank=rank,stop=stop,lengths=list(LENGTHS),reaches=list(range(5)),assignments=120)
            for rank in RANKS for stop in STOPS]


def word(rank,stop,lengths):
    require(type(rank) is int and 2<=rank<=16 and stop in STOPS,'Bounded rank and internal stop')
    require(len(lengths)==5 and all(type(n) is int and 0<=n<=128 for n in lengths),'Five bounded bit blocks')
    chunks=[];slots=[];offset=0
    for reach,n in enumerate(lengths):
        target='('+'('*(rank-1)+'0'+')'*(rank-1)+'1'*n+')'
        branch='('*reach+target+')'*reach
        height=rank+reach+int(stop=='subordinate')
        rival='()' if stop=='blocked_parent' else '('*height+'0'+')'*height
        module='('+branch+rival+')'
        slots.append(offset+1+reach);chunks.append(module);offset+=len(module)
    text=''.join(chunks);require(len(text)<=4096,'Synthetic word ceiling')
    return text,slots


def signature(text,tree,census,slots):
    """Stable opening ordinals, not character positions, identify the fixed tree."""
    keys=sorted(tree);ordinal={k:i for i,k in enumerate(keys)};selected=set(slots)
    paths={p['id']:p for p in census['paths']};nodes={n['start']:n for n in census['nodes']}
    structural=[];inventory=Counter();internal_inventory=Counter();joint_counts=Counter();fixed=[]
    for k in keys:
        g=tree[k];require(g['stop'] is not None,'Closed synthetic parentheses')
        structural.append([ordinal[k],ordinal.get(g['parent']),[ordinal[c] for c in g['children']],g['rank'],g['value']])
        if k not in selected:fixed.append([ordinal[k],g['W'],g['Z']])
        if g['rank'] is not None:
            n=nodes[k];p=paths[n['chain']];inventory[g['rank'],g['W'],g['Z'],g['value']]+=1
            if p['termination'] in STOPS:internal_inventory[g['rank'],g['W'],g['Z'],g['value']]+=1
            joint_counts[p['bottom_rank'],g['rank'],n['remaining_edges'],p['termination']]+=1
    def rows(counter):return [list(k)+[v] for k,v in sorted(counter.items())]
    return dict(skeleton=''.join(c for c in text if c in '()'),initial=chains.prior.counts(text),structure=structural,
        fixed_group_WZ=fixed,slot_ordinals=[ordinal[k] for k in slots],inventory=rows(inventory),
        intrinsic_inventory=rows(internal_inventory),joint_counts=rows(joint_counts))


def admit(text,slots,rank,stop,lengths,guard=lambda:None):
    tree=chains.prior.forest(text,guard);c=chains.census(tree,guard=guard)
    nodes={n['start']:n for n in c['nodes']};paths={p['id']:p for p in c['paths']};cert=[]
    for reach,(k,n) in enumerate(zip(slots,lengths)):
        g=tree[k];node=nodes[k];path=paths[node['chain']]
        require(g['bits']==g['ones']==n and len(g['children'])==1 and tree[g['children'][0]]['value']==0 and
            g['rank']==rank and g['W']==n+1 and g['Z']==n and g['value']==0 and node['remaining_edges']==reach and
            path['bottom_rank']==1 and path['termination']==stop,'Compatible slot and exact assigned bit block')
        cert.append(dict(start=k,stop=g['stop'],rank=rank,reach=reach,W=n+1,Z=n,value=0,termination=stop))
    return signature(text,tree,c,slots),cert


def describe(rows):
    out={}
    for name,stops in [('full',joint.STOPS),('intrinsic',STOPS),('boundary',joint.STOPS[3:])]:
        part=[v for v in rows if v['rank']>=2 and v['termination'] in stops]
        out[name]=dict(**joint.stats(part),ranks=[dict(rank=k,**joint.stats([v for v in part if v['rank']==k])) for k in sorted({v['rank'] for v in part})])
    return dict(all_finite=joint.stats(rows),domains=out)


def expected_gap(stop,lengths):
    # All target-rank intrinsic groups initially have W=1 and mean R=2.
    groups=10 if stop=='tied_maximum' else 5
    return Fraction(sum((k-2)*n for k,n in enumerate(lengths)),groups+sum(lengths))


def summarize(cases,rank):
    result={}
    for name in ('full','intrinsic','boundary'):
        ranks=sorted({v['rank'] for c in cases for v in c['descriptive']['domains'][name]['ranks']})
        records=[]
        for selected in [None,*ranks]:
            values=[]
            for c in cases:
                domain=c['descriptive']['domains'][name]
                stats=domain if selected is None else next(v for v in domain['ranks'] if v['rank']==selected)
                values.append(gap(stats))
            if values[0] is None:
                require(all(v is None for v in values),'Consistent empty domain');records.append(dict(rank=selected,status='empty'));continue
            low,high=min(values),max(values)
            records.append(dict(rank=selected,status='complete',minimum=rational(low),maximum=rational(high),
                signs={s:sum((v>0)-(v<0)==sign for v in values) for s,sign in [('negative',-1),('zero',0),('positive',1)]},
                minimum_case=values.index(low),maximum_case=values.index(high),zero_case=next((i for i,v in enumerate(values) if not v),None)))
        result[name]=records
    target=next(v for v in result['intrinsic'] if v['rank']==rank)
    return dict(domains=result,target=target,assignments=len(cases),distinct_words=len({c['word'] for c in cases}),
        exact_enumeration=True,random_sample=False,p_value=False,historical_distribution_matched=False)


def family(case,encode,guard=lambda:None,notify=lambda n:None):
    baseline=None;records=[]
    for i,assignment in enumerate(permutations(case['lengths'])):
        text,slots=word(case['rank'],case['stop'],assignment)
        admitted,cert=admit(text,slots,case['rank'],case['stop'],assignment,guard)
        if baseline is None:baseline=admitted
        require(admitted==baseline,'Same skeleton, identities/ranks/values, full and internal W/Z inventories, unweighted joint cells')
        raw=encode(text);measured=joint.measure(raw,guard);rows=measured['cells'];d=describe(rows)
        require(measured['initial']==admitted['initial'],'Original synthetic counts')
        require([[v[k] for k in ('bottom','rank','reach','termination','L')] for v in rows]==admitted['joint_counts'],'Every unweighted joint cell preserved')
        target=next(v for v in d['domains']['intrinsic']['ranks'] if v['rank']==case['rank'])
        require(gap(target)==expected_gap(case['stop'],assignment),'Analytic slot-permutation covariance')
        records.append(dict(index=i,assignment=list(assignment),word=text,source_sha256=hashlib.sha256(text.encode('ascii')).hexdigest().upper(),
            admission_sha256=digest(admitted),slots=cert,cells=rows,descriptive=d))
        guard();notify(i+1)
    return dict(spec=case,admission=baseline,cases=records,summary=summarize(records,case['rank']))
