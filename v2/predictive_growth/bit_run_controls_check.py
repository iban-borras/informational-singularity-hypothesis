"""B6ey separate Graph oracle and donor-label matching; no producer import."""
from collections import Counter, defaultdict
from math import factorial, prod
from pathlib import Path
import json
import re
from . import operation_state_graph as graph
from .historical_frame_response_check import dispatch, literal_graph
from .seam_capacity_search_check import text, verify_span, literal_into

N = 90362617148
TARGETS = [[910875880,910875927],[2264626288,2264626327]]


def cls(o):
    return o['kind'], len(o['word']), o['word'].count('1')


def run_at(g, frame, x):
    assert text(g, frame, x, x+1) in '01'
    before = g.summaries[g.sub(frame, 0, x)]
    after = g.summaries[g.sub(frame, x+1, g.summaries[frame].chars)]
    a, z = x-before.tail, x+1+after.head
    flanks = [text(g,frame,a-1,a) if a else '', text(g,frame,z,z+1) if z<g.summaries[frame].chars else '']
    assert all(v not in ('0','1') for v in flanks)
    origin = next(([a-s,z-s] for s in (1,N+3) if s<=a<z<=s+N), None)
    return dict(span=[a,z],origin=origin,flanks=flanks,kind='primitive' if flanks==['(',')'] else 'nonprimitive')


def can_match(units, req):
    """Match constrained origins to distinct donor slots; free slots then fill by class."""
    edges = {int(i): [j for j,d in enumerate(units) if cls(d)==cls(units[int(i)]) and all(d['word'][p]=='1' for p in offsets)] for i,offsets in req.items()}
    owners = {}
    def augment(i, seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owners or augment(owners[j],seen): owners[j]=i; return True
        return False
    return all(augment(i,set()) for i in sorted(edges,key=lambda i:(len(edges[i]),i)))


def verify_physical(g,frame,units,assignment,contexts):
    assert len(assignment)==len(units)
    assert Counter((cls(o),w) for o,w in zip(units,assignment))==Counter((cls(o),o['word']) for o in units)
    assert all(w in o['allowed'] for o,w in zip(units,assignment))
    replacements=sorted((a,z,w) for o,w in zip(units,assignment) if w!=o['word'] for a,z in o['sites'])
    cursor=0; pieces=[]
    for a,z,w in replacements:
        pieces.extend([g.sub(frame,cursor,a),literal_into(g,w)]); cursor=z
    pieces.append(g.sub(frame,cursor,g.summaries[frame].chars)); alt=g.join(pieces)
    assert g.summaries[alt].chars==g.summaries[frame].chars and g.summaries[alt].ones==g.summaries[frame].ones
    for o,w in zip(units,assignment):
        for a,z in o['sites']: assert text(g,alt,a,z,512)==w
    responses=[]
    for c in contexts:
        before=''.join(str(t['value']) for t in c['tokens']); after=''.join(text(g,alt,*t['source']) for t in c['tokens'])
        responses.append(dict(target=c['leaf'],before=before,after=after,distance=sum(a!=b for a,b in zip(before,after)),before_AND=int('0' not in before),after_AND=int('0' not in after)))
    return dict(changed_origins=sum(w!=o['word'] for o,w in zip(units,assignment)),changed_sites=len(replacements),input_hamming=sum(sum(a!=b for a,b in zip(o['word'],w))*2 for o,w in zip(units,assignment)),responses=responses,method='physical input patch and complete frozen singleton-copy projection')


def verify(source_path,oldpool,windows,prior,run,guard=lambda:None):
    read=lambda name:json.loads((Path(run)/name).read_text(encoding='utf8'))
    units=read('units_before_assignments.json'); support=read('run_support.json'); result=read('family.json'); feasibility=read('feasibility.json'); witness=read('witness.json')
    g=graph.decode(Path(source_path).read_bytes(),16<<20)
    assert all(tag!=graph.OPAQUE and (tag!=graph.RUN or data[1] in (0,data[0])) for tag,data in g.nodes)
    native=g.add
    def add(tag,data=None):
        if len(g.nodes)%1024==0:guard()
        assert len(g.nodes)<8000000
        return native(tag,data)
    g.add=add
    frame=g.join([g.add(graph.OPEN),g.root,g.add(graph.RUN,(1,0)),g.add(graph.CLOSE),g.add(graph.RUN,(1,1))])
    _,chunks=dispatch(g,frame,(30000000000,500000000,10000),guard)
    contexts=[c for c in prior['contexts'] if c.get('leaf') in TARGETS]
    assert [c['leaf'] for c in contexts]==TARGETS and len(oldpool)==118 and len(windows)==43
    selected={}; exclusions=[]; target_sources=[]; target_spans=set()
    def select(origin,kind,word,label):
        k=tuple(origin)
        if k in selected:
            assert selected[k]['kind']==kind and (word is None or selected[k]['word'] in (None,word))
            selected[k]['labels'].append(label)
        else:selected[k]=dict(kind=kind,word=word,labels=[label])
    for o in oldpool:
        a,z=o['sites'][0]; select([a,z-2],'primitive',o['word'][1:-1],'prior-primitive')
    for window in windows:
        guard(); w=window['text']; assert len(w)==512
        for m in re.finditer('[01]+',w):
            a,z=m.span(); span=[window['start']+a+1,window['start']+z+1]
            if a==0 or z==512:exclusions.append(dict(window=window['id'],span=span,reason='window-edge-censored'));continue
            if [w[a-1],w[z]]==['(',')']:continue
            origin=next(([span[0]-s,span[1]-s] for s in (1,N+3) if s<=span[0]<span[1]<=s+N),None)
            if origin is None:exclusions.append(dict(window=window['id'],span=span,reason='outside-projection'));continue
            select(origin,'nonprimitive',m[0],window['id'])
    roots={}
    for c in contexts:
        assert len(c['tokens'])==c['leaf'][1]-c['leaf'][0]-2
        assert [t['position'] for t in c['tokens']]==list(range(c['leaf'][0]+1,c['leaf'][1]-1))
        for t in c['tokens']:
            guard(); assert t['kind']=='copy'; x,y=t['source']; assert y==x+1
            chunk=chunks[t['chunk']]
            if t['chunk'] not in roots:roots[t['chunk']]=g.sub(frame,chunk['start'],chunk['stop'])
            verify_span(g,roots[t['chunk']],t['q'],x-chunk['start'],y-chunk['start'],'copy',str(t['value']))
            d=run_at(g,frame,x); row=dict(target=c['leaf'],position=t['position'],source=t['source'],**d);target_sources.append(row);target_spans.add(tuple(d['span']))
            if d['origin'] is None or d['span'][1]-d['span'][0]>512:row['status']='unresolved-outside-projection-or-size';continue
            row['status']='eligible';select(d['origin'],d['kind'],None,'target')
    assert len(target_spans)<=32 and len(selected)<=1024
    expected=[]
    for (a,z),entry in sorted(selected.items()):
        guard(); sites=[[a+1,z+1],[a+N+3,z+N+3]]; words=[];flanks=[]
        for lo,hi in sites:
            d=run_at(g,frame,lo); assert d['span']==[lo,hi] and d['kind']==entry['kind']
            words.append(text(g,frame,lo,hi,512));flanks.append(d['flanks'])
        assert words[0]==words[1] and flanks[0]==flanks[1] and (entry['word'] is None or entry['word']==words[0])
        expected.append(dict(id=len(expected),origin=[a,z],kind=entry['kind'],word=words[0],sites=sites,flanks=flanks[0],labels=entry['labels']))
    assert support==dict(exclusions=exclusions,unsupported=[],target_sources=target_sources)
    sites=sorted(s for o in expected for s in o['sites']);assert all(a[1]<=b[0] for a,b in zip(sites,sites[1:]))
    groups=defaultdict(list)
    for o in expected:groups[cls(o)].append(o)
    classes=[]; total=1; nonprimitive=1; pair=None
    for k,rows in sorted(groups.items()):
        counts=Counter(o['word'] for o in rows); size=factorial(len(rows))//prod(factorial(n) for n in counts.values());total*=size
        if k[0]=='nonprimitive':nonprimitive*=size
        for o in rows:o['allowed']=sorted(counts)
        classes.append(dict(kind=k[0],length=k[1],ones=k[2],origins=[o['id'] for o in rows],texts=[dict(word=w,count=counts[w]) for w in sorted(counts)],assignments=size))
        if pair is None and k[0]=='nonprimitive' and len(counts)>1:pair=next([a['id'],b['id']] for j,a in enumerate(rows) for b in rows[j+1:] if a['word']!=b['word'])
    assert units==expected
    assert result==dict(classes=classes,total_assignments=total,nonprimitive_assignments=nonprimitive,nonprimitive_mobility=nonprimitive>1,canonical_pair=pair)
    assert len(feasibility)==2
    for c,row in zip(contexts,feasibility):
        req=defaultdict(set);missing=[]
        for t in c['tokens']:
            x=t['source'][0]; hits=[(o,a) for o in units for a,z in o['sites'] if a<=x<z]
            assert len(hits)<=1
            if not hits:missing.append(t['position']);continue
            o,a=hits[0];assert o['word'][x-a]==str(t['value']);req[o['id']].add(x-a)
        requirements={str(i):sorted(v) for i,v in sorted(req.items())}
        assert row['target']==c['leaf'] and row['requirements']==requirements and row['missing_positions']==missing
        if missing:assert row['status']=='unresolved-target-coverage';continue
        filters=[]
        for i,positions in sorted(req.items()):
            o=units[i];filters.append(dict(origin=i,kind=o['kind'],required=len(positions),ones=o['word'].count('1'),capacity_pass=len(positions)<=o['word'].count('1'),eligible_texts=[w for w in o['allowed'] if all(w[p]=='1' for p in positions)]))
        assert row['filters']==filters
        if any(not f['capacity_pass'] or not f['eligible_texts'] for f in filters):assert row['status']=='blocked-before-joint';continue
        possible=can_match(units,requirements)
        if row['status']=='infeasible':assert not possible
        elif row['status']=='feasible':
            assert possible
            actual=verify_physical(g,frame,units,row['joint']['assignment'],[c]); assert actual==row['physical_witness'] and actual['responses'][0]['after_AND']==1
        else:assert row['status']=='unresolved-state-cap'
    if pair is not None:
        assignment=[o['word'] for o in units];a,b=pair;assignment[a],assignment[b]=assignment[b],assignment[a]
        actual=verify_physical(g,frame,units,assignment,contexts)
        actual['assignment']=assignment; actual['pair']=pair
        assert actual==witness and actual['input_hamming']>0 and actual['changed_sites']==4
    else:assert witness['status']=='no-new-nonprimitive-mobility'
    return dict(status='passed',units=len(units),target_tokens=sum(len(c['tokens']) for c in contexts),independent_engine='Graph',matching='distinct donor slots',nonprimitive_mobility=nonprimitive>1)


def fixtures():
    import itertools
    cases=0
    for words in itertools.product(('01','10'),repeat=3):
        units=[dict(id=i,kind='nonprimitive',word=w) for i,w in enumerate(words)]
        for offsets in itertools.product(((),(0,),(1,),(0,1)),repeat=3):
            req=dict(enumerate(offsets)); expected=any(all(all(w[k]=='1' for k in req[i]) for i,w in enumerate(p)) for p in itertools.permutations(words))
            assert can_match(units,req)==expected;cases+=1
    checks=0
    for w in ('((01)001)','01(10)1','(010)','(01(10)01)'):
        g=literal_graph(w)
        for m in re.finditer('[01]+',w):
            for x in range(*m.span()):assert run_at(g,g.root,x)['span']==list(m.span());checks+=1
    return dict(status='passed',matching_cases=cases,run_boundary_cases=checks)
