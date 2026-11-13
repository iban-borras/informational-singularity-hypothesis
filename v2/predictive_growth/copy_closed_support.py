"""B6ek exact finite assignments on a declared two-copy projection."""
from collections import Counter
from itertools import combinations
from math import comb


def need(ok,message):
    if not ok:raise ValueError(message)


def domain(physical,words,n):
    need(type(n) is int and n>0 and len(physical)<=35,'Bounded physical domain')
    need(len({p['id'] for p in physical})==len(physical),'Unique physical IDs')
    ordered=sorted(physical,key=lambda p:p['start_char'])
    need(all(x['stop_char']<=y['start_char'] for x,y in zip(ordered,ordered[1:])),'Physical antichain')
    need(len(words)==2 and words[0]!=words[1],'Two distinct contents')
    a,b=words
    need(len(a)==len(b) and a.count('1')==b.count('1'),'Exact composition')
    need(all(w.startswith('(') and w.endswith(')') and set(w[1:-1])<=set('01') and '0' in w for w in words),'Zero-containing leaf masks')
    origins={};classified=[];lookup={(p['start_char'],p['stop_char']):p for p in physical}
    need(len(lookup)==len(physical),'Unique physical coordinates')
    for p in physical:
        if p['actual'] not in words:continue
        x,z=p['start_char'],p['stop_char'];need(z-x==len(p['actual']),'Whole group')
        offset=next((o for o in (0,n+2) if o<=x<z<=o+n),None)
        row=dict(id=p['id'],start=x,stop=z,status='outside-projection')
        if offset is not None:
            key=x-offset,z-offset;value=words.index(p['actual'])
            if key in origins:need(origins[key]==value,'Copy consistency')
            origins[key]=value;row.update(status='included',copy=1 if offset==0 else 2,origin=list(key))
        classified.append(row)
    keys=sorted(origins);observed=[origins[k] for k in keys];closed=[]
    need(all(x[1]<=y[0] for x,y in zip(keys,keys[1:])),'Disjoint frontier groups')
    for i,(x,z) in enumerate(keys):
        sites=[]
        for copy,offset in ((1,0),(2,n+2)):
            key=x+offset,z+offset;prior=lookup.get(key)
            if prior:need(prior['actual']==words[observed[i]],'Known counterpart agrees')
            sites.append(dict(copy=copy,start=key[0],stop=key[1],catalogue_id=prior['id'] if prior else None,
                content_certificate='whole-direct-copy map plus bound historical source'))
        closed.append(dict(origin=[x,z],observed=observed[i],sites=sites))
    count0=observed.count(0);assignments=[]
    need(len(keys)<=35 and comb(len(keys),count0)<=100000,'Finite assignment ceiling')
    for zeroes in combinations(range(len(keys)),count0):
        zeroes=set(zeroes);assignment=[0 if i in zeroes else 1 for i in range(len(keys))]
        need(Counter(assignment)==Counter(observed),'Frontier inventory')
        for copy in (1,2):need(Counter(assignment)==Counter(observed),'Each-copy inventory')
        assignments.append(assignment)
    need(len(assignments)==comb(len(keys),count0) and observed in assignments,'Complete finite family')
    supported=set(observed)=={0,1}
    verdict='mobile-in-declared-projection' if supported and len(assignments)>1 else 'missing-content-in-projection'
    return dict(words=words,chars=len(a),ones=a.count('1'),original_sites=classified,closed_origins=closed,
        observed=observed,assignments=assignments,source_inventory=dict(Counter(observed)),
        physical_inventory=dict(Counter(v for v in observed for _ in (1,2))),
        observed_admissible=True,assignment_count=len(assignments),verdict=verdict,
        both_contents_supported=supported,outside_sites=sum(x['status']=='outside-projection' for x in classified),
        added_counterparts=sum(s['catalogue_id'] is None for c in closed for s in c['sites']),
        context_certificate='fixed entire mask and same per-leaf bits/ones/AND0',
        ancestor_context_content_inventories_certified=False,earlier_ancestry_independence=False)
