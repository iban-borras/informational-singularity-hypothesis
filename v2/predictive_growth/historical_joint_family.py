"""B6eu: finite joint assignments, using saved directed certificates only."""
from collections import Counter
from itertools import product
from math import factorial, prod
from .historical_bridge_certificate import require


def mask(w):
    return ''.join('b' if c in '01' else c for c in w)


def family(controls):
    origins = {}
    for ctl in controls:
        for j, oid in enumerate(ctl['origin_indices']):
            sites = [{k:s[k] for k in ('copy','start','stop')} for s in ctl['sites'] if s['origin']==j]
            item = dict(id=oid, span=ctl['origins'][j], word=ctl['words'][j], sites=sites)
            require(oid not in origins or origins[oid]==item, 'Origin consensus')
            origins[oid]=item
    rows=[origins[k] for k in sorted(origins)]
    classes={}
    for o in rows:
        w=o['word'];require(w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and '0' in w,'Flat AND0')
        require(sorted(s['copy'] for s in o['sites'])==[1,2],'Two mandatory copies')
        require(all(s['stop']-s['start']==len(w) for s in o['sites']),'Site lengths')
        require([o['sites'][0]['start'],o['sites'][0]['stop']]==o['span'],'Origin first copy')
        require(o['sites'][1]['start']-o['sites'][0]['start']==90362617150,'Copy offset')
        key=(mask(w),w.count('1'));classes.setdefault(key,[]).append(o['id'])
    sites=sorted((s['start'],s['stop']) for o in rows for s in o['sites'])
    require(all(a[1]<=b[0] for a,b in zip(sites,sites[1:])),'Disjoint sites')
    blocks=[]
    for key,ids in sorted(classes.items()):
        texts=sorted(set(origins[i]['word'] for i in ids));counts=[sum(origins[i]['word']==w for i in ids) for w in texts]
        blocks.append(dict(origins=ids,texts=texts,counts=counts,assignments=factorial(len(ids))//prod(factorial(n) for n in counts)))
        for i in ids:
            origins[i]['allowed']=texts
    size=prod(b['assignments'] for b in blocks);require(size<=10000,'Assignment cap')
    return dict(origins=rows,classes=blocks,assignment_count=size,selection='union of twelve fixed controls',strata=[1,2])


def dependency_map(fam,plan,cases,guard=lambda:None):
    saved={}
    fields=('mode','pruned_chars','post_prune_offset','drop','retained_offset')
    for case in cases:
        for r in case['ledger']:
            key=(r['input_position'],r['chunk']);value={k:r[k] for k in fields}
            require(key not in saved or saved[key]==value,'Saved map agreement')
            saved[key]=value
    rows=[]
    for o in fam['origins']:
        offsets=[i for i in range(len(o['word'])) if len({w[i] for w in o['allowed']})>1]
        for s in o['sites']:
            a,z=s['start']+1,s['stop']+1
            for k in offsets:
                guard();p=a+k;members=[c for c in plan['chunks'] if c['start']<=p<c['stop']]
                require(members,'Covered variable input')
                for c in members:
                    r=dict(origin=o['id'],copy=s['copy'],local_offset=k,input_position=p,chunk=c['id'])
                    old=saved.get((p,c['id']))
                    if c['start']<=a and z<=c['stop']:
                        require(old is None or old['mode']=='collapsed-same-and','Full leaf map consensus')
                        r.update(mode='collapsed-same-and',evidence='whole allowed leaf AND0')
                    elif old is None:
                        r.update(mode='unresolved-map',evidence='missing exact partial map')
                    else:
                        require(old['mode'] in ('retained-copy','trimmed-copy'),'Partial image copied')
                        q=old['post_prune_offset'];n=old['pruned_chars'];drop=10000 if c['ordinal'] and n>10000 else 0
                        require(0<=q<n and drop==old['drop'],'Prune/drop range')
                        require(old['mode']==('retained-copy' if q>=drop else 'trimmed-copy'),'Trim status')
                        require(old['retained_offset']==(q-drop if q>=drop else None),'Output position')
                        r.update(old,evidence='saved exact position/chunk')
                    rows.append(r)
    keys=[(r['chunk'],r['retained_offset']) for r in rows if r['mode']=='retained-copy']
    require(len(keys)==len(set(keys)),'Distinct retained physical positions')
    return dict(rows=rows,counts=dict(Counter(r['mode'] for r in rows)),complete=not any(r['mode']=='unresolved-map' for r in rows),
                variable_input_positions=len({r['input_position'] for r in rows}))


def multiset(counts,prefix=()):
    if not any(counts):
        yield prefix;return
    for k,n in enumerate(counts):
        if n:
            rest=list(counts);rest[k]-=1
            yield from multiset(rest,prefix+(k,))


def enumerate_family(fam,dep,guard=lambda:None):
    original={o['id']:o['word'] for o in fam['origins']}
    images=sorted((r for r in dep['rows'] if r['mode']=='retained-copy'),key=lambda r:(r['chunk'],r['retained_offset']))
    original_values=''.join(original[r['origin']][r['local_offset']] for r in images)
    table=[]
    for choices in product(*(list(multiset(b['counts'])) for b in fam['classes'])):
        guard();assigned={oid:b['texts'][label] for b,c in zip(fam['classes'],choices) for oid,label in zip(b['origins'],c)}
        require(Counter(assigned.values())==Counter(original.values()),'Origin inventory')
        for copy in (1,2):
            before=Counter(o['word'] for o in fam['origins'] for s in o['sites'] if s['copy']==copy)
            after=Counter(assigned[o['id']] for o in fam['origins'] for s in o['sites'] if s['copy']==copy)
            require(before==after,'Physical copy inventory')
        values=''.join(assigned[r['origin']][r['local_offset']] for r in images)
        table.append(dict(labels=[list(c) for c in choices],original=assigned==original,F1_variable_values=values,
            F1_distance=sum(a!=b for a,b in zip(values,original_values)) if dep['complete'] else None,
            F1_ones_delta=values.count('1')-original_values.count('1') if dep['complete'] else None))
    require(len(table)==fam['assignment_count'] and sum(x['original'] for x in table)==1,'Complete enumeration/original')
    return dict(assignments=table,output_keys=[[r['chunk'],r['retained_offset']] for r in images],original_values=original_values,
                full_output_patterns=dict(Counter(t['F1_variable_values'] for t in table)) if dep['complete'] else None)


def second_pass(fam,dep,prefix,response):
    if not dep['complete']:return dict(status='unresolved',reason='incomplete first map')
    ledger=response['ledger']
    if len(ledger)!=1 or ledger[0]['kind']!='and':return dict(status='unresolved',reason='unsupported saved H2 map')
    leaf=ledger[0];known={x['position']:x for x in leaf['changes']};origins={o['id']:o for o in fam['origins']};positions=[]
    segments={s['chunk']:s for s in prefix['segments']}
    for r in dep['rows']:
        if r['mode']!='retained-copy':continue
        s=segments.get(r['chunk'])
        if s is None:return dict(status='unresolved',reason='missing global output offset')
        require(s['pruned_chars']==r['pruned_chars'] and s['drop']==r['drop'],'Prefix map binding')
        p=s['output'][0]+r['retained_offset']
        if p not in known:return dict(status='unresolved',reason='variable support outside saved H2 certificate')
        require(leaf['input'][0]<=p<leaf['input'][1],'Same actual H2 leaf')
        require(origins[r['origin']]['word'][r['local_offset']]==known[p]['original'],'Original F1 bit binding')
        positions.append(p)
    require(len(positions)==len(set(positions)),'Physical zero accounting')
    fixed=leaf['zeros_original']-sum(known[p]['original']=='0' for p in positions)
    return dict(status='erasure-certified' if fixed>0 else 'unresolved',whole_H2_equal=True if fixed>0 else None,
                potential_F1_positions=sorted(positions),fixed_zeros=fixed,H2_leaf=leaf['input'],H2_output_position=leaf['output_position'],
                method='complete joint variable support plus saved unchanged-zero obstruction')


def fixtures():
    fam=dict(origins=[dict(id=1,word='(001)',allowed=['(001)','(010)','(100)'],sites=[dict(copy=1,start=0,stop=5),dict(copy=2,start=10,stop=15)])])
    plan=dict(chunks=[dict(id=0,start=0,stop=3,ordinal=0),dict(id=1,start=3,stop=20,ordinal=1)])
    d=dependency_map(fam,plan,[])
    assert d['variable_input_positions']==6 and not d['complete']
    assert d['counts']['collapsed-same-and']==3 and d['counts']['unresolved-map']==3
    rows=[dict(input_position=p,chunk=c,mode='retained-copy',pruned_chars=20,post_prune_offset=p,
               drop=0,retained_offset=p) for p,c in [(2,0),(3,1),(4,1)]]
    # Replace the second chunk ordinal only for this tiny no-drop map fixture.
    plan['chunks'][1]['ordinal']=0
    complete=dependency_map(fam,plan,[dict(ledger=rows)])
    missing=dependency_map(fam,plan,[dict(ledger=rows[:2])])
    assert complete['complete'] and complete['counts']['retained-copy']==3
    assert not missing['complete'] and missing['counts']['unresolved-map']==1
    plan=dict(chunks=[dict(id=0,start=0,stop=20,ordinal=0)])
    d=dependency_map(fam,plan,[]);assert d['complete'] and d['counts']=={'collapsed-same-and':6}
    assert list(multiset([2,1]))==[(0,0,1),(0,1,0),(1,0,0)]
    return dict(status='passed',checks=5)
