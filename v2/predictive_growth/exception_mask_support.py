"""B6ej retrospective support from all certified B6ad actual leaf cores."""
from collections import Counter
from itertools import combinations
import hashlib
import json


def require(ok, message):
    if not ok: raise ValueError(message)


def pairs(physical):
    out=[]
    for a,b in combinations(physical,2):
        x,y=a['actual'],b['actual']
        require(len(x)>2 and x[0]=='(' and x[-1]==')' and set(x[1:-1])<=set('01'),'Actual leaf')
        require(len(y)>2 and y[0]=='(' and y[-1]==')' and set(y[1:-1])<=set('01'),'Actual leaf')
        if x!=y and len(x)==len(y):
            require(a['stop_char']<=b['start_char'] or b['stop_char']<=a['start_char'],'Disjoint pair')
            out.append(dict(left=a['id'],right=b['id'],chars=len(x),equal_ones=x.count('1')==y.count('1')))
    return out


def reconcile(cat,selection):
    p=cat['physical'];slots=cat['slots'];cases=selection['cases']
    require(not cat['pending'] and not cat['support_edges'],'Complete disjoint saved support')
    require((len(cases),sum(len(c['members']) for c in cases),len(slots),len(p))==(34,61,65,35),'Entire fixed cohort')
    members={(c['descriptor']['key'],m['member']):(c['descriptor'],m) for c in cases for m in c['members']}
    require(len(members)==61 and len({c['descriptor']['key'] for c in cases})==34,'Unique selection')
    ids={x['id']:x for x in p};require(len(ids)==35,'Unique physical IDs')
    require(all(s['physical_id'] in ids for s in slots),'Every slot has physical support')
    require(sum(len(x['actual'])+len(x['ideal']) for x in p)<=1<<20,'Literal ceiling')
    require(sum(c['descriptor']['mismatched_cores'] for c in cases)==36,'All class cores')
    for key,(desc,member) in members.items():
        require(sum((s['class_key'],s['member'])==key for s in slots)==desc['mismatched_cores'],'Every member core count')
    ordered=sorted(p,key=lambda x:x['start_char'])
    require(all(a['stop_char']<=b['start_char'] for a,b in zip(ordered,ordered[1:])),'All supports physically disjoint')
    label=lambda x:json.dumps({k:x[k] for k in ('class_key','member','ell')},sort_keys=True)
    require(len({(s['class_key'],s['member'],s['score_id']) for s in slots})==65,'Unique labelled slots')
    require(set((s['class_key'],s['member']) for s in slots)==set(members),'All members represented')
    for x in p:
        actual,ideal=x['actual'],x['ideal']
        require(x['stop_char']-x['start_char']==len(actual)==len(ideal),'Whole support length')
        require(actual[0]==ideal[0]=='(' and actual[-1]==ideal[-1]==')' and set(actual[1:-1]+ideal[1:-1])<=set('01'),'Leaf mask')
        require(actual!=ideal and '0' in actual and '0' in ideal,'Saved exceptional zero-containing leaf')
        for field in ('actual','ideal'):
            require(hashlib.sha256(x[field].encode()).hexdigest().upper()==x[field+'_sha256'],'Literal hash')
        local=[s for s in slots if s['physical_id']==x['id']]
        require(Counter(map(label,local))==Counter(map(label,x['labels'])),'Labels agree with slots')
        for s in local:
            d,m=members[s['class_key'],s['member']]
            require(s['ell']==d['ell'] and all(s[k]==x[k] for k in ('start_char','stop_char','start_bit')),'Slot coordinate binding')
            require(int(m['start_char'])<=x['start_char']<x['stop_char']<=int(m['stop_char']),'Core inside member')
    found=pairs(p);wordpairs=set();equal=set()
    for pair in found:
        words=tuple(sorted((ids[pair['left']]['actual'],ids[pair['right']]['actual'])))
        wordpairs.add(words)
        if pair['equal_ones']:equal.add(words)
    buckets={}
    for x in p:buckets.setdefault(len(x['actual']),{}).setdefault(x['actual'],[]).append(x['id'])
    classes=[dict(mask='('+'b'*(n-2)+')',contents=[dict(actual=w,physical_ids=sorted(v)) for w,v in sorted(words.items())]) for n,words in sorted(buckets.items())]
    return dict(classes=classes,physical_pairs=found,distinct_content_pairs=[list(x) for x in sorted(wordpairs)],
        equal_ones_content_pairs=[list(x) for x in sorted(equal)],summary=dict(selected_classes=34,labelled_rows=61,
        labelled_slots=65,physical_supports=35,distinct_actual_texts=len({x['actual'] for x in p}),mask_classes=len(classes),
        nontrivial_mask_classes=sum(len(c['contents'])>1 for c in classes),physical_pairs=len(found),
        distinct_content_pairs=len(wordpairs),equal_ones_physical_pairs=sum(x['equal_ones'] for x in found),
        equal_ones_content_pairs=len(equal),actual_only=True,rank=1,genealogical_control_certified=False))
