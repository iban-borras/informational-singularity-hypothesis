"""B6ey whole maximal bit-run permutations with separate structural kinds."""
import re
from collections import Counter,defaultdict
from math import factorial,prod
from .historical_bridge_certificate import require
N=90362617148
TARGETS=[[910875880,910875927],[2264626288,2264626327]]


def project(a,z):
    for shift in (1,N+3):
        if shift<=a<z<=shift+N:return [a-shift,z-shift]
    return None


def descriptor(rope,frame,x):
    size=rope.nodes[frame].chars;left=rope.nodes[rope.sub(frame,0,x)];right=rope.nodes[rope.sub(frame,x+1,size)]
    a,z=x-left.tail,x+right.head+1
    flanks=[rope.expand(rope.sub(frame,a-1,a),1) if a else '',rope.expand(rope.sub(frame,z,z+1),1) if z<size else '']
    require(all(c not in ('0','1') for c in flanks),'Maximal bitrun')
    return dict(span=[a,z],origin=project(a,z),flanks=flanks,kind='primitive' if flanks==['(',')'] else 'nonprimitive')


def collect(rope,frame,oldpool,windows,prior,guard=lambda:None):
    selected={}; exclusions=[];target_sources=[]
    def add(origin,kind,expected=None,label=None):
        key=tuple(origin)
        if key in selected:
            require(selected[key]['kind']==kind and (expected is None or selected[key]['expected'] in (None,expected)),'Origin consensus')
            selected[key]['labels'].append(label);return
        selected[key]=dict(kind=kind,expected=expected,labels=[label])
    require(len(oldpool)==118 and len(windows)==43,'Fixed pools')
    for o in oldpool:
        a,z=o['sites'][0];add([a,z-2],'primitive',o['word'][1:-1],'prior-primitive')
    for window in windows:
        guard();text=window['text'];require(len(text)==512,'Fixed window size')
        for match in re.finditer('[01]+',text):
            a,z=match.span();span=[window['start']+a+1,window['start']+z+1]
            if a==0 or z==len(text):exclusions.append(dict(window=window['id'],span=span,reason='window-edge-censored'));continue
            flanks=[text[a-1],text[z]]
            if flanks==['(',')']:continue
            origin=project(*span)
            if origin is None:exclusions.append(dict(window=window['id'],span=span,reason='outside-projection'));continue
            add(origin,'nonprimitive',match[0],window['id'])
    contexts=[c for c in prior['contexts'] if c.get('leaf') in TARGETS];require([c['leaf'] for c in contexts]==TARGETS,'Both fixed contexts')
    target_unique=set()
    for c in contexts:
        for t in c['tokens']:
            guard();require(t['kind']=='copy' and t['source'][1]-t['source'][0]==1,'Full saved singleton map')
            d=descriptor(rope,frame,t['source'][0]);row=dict(target=c['leaf'],position=t['position'],source=t['source'],**d);target_sources.append(row)
            target_unique.add(tuple(d['span']))
            if d['origin'] is None or d['span'][1]-d['span'][0]>512:
                row['status']='unresolved-outside-projection-or-size';continue
            row['status']='eligible';add(d['origin'],d['kind'],None,'target')
    require(len(target_unique)<=32 and len(selected)<=1024,'Whole pool limits; no truncation')
    units=[];unsupported=[]
    for (a,z),entry in sorted(selected.items()):
        guard();sites=[[a+1,z+1],[a+N+3,z+N+3]];records=[]
        for x,y in sites:
            d=descriptor(rope,frame,x)
            if d['span']!=[x,y] or d['kind']!=entry['kind']:records=[];break
            records.append((rope.expand(rope.sub(frame,x,y),512),d['flanks']))
        if len(records)!=2 or records[0]!=records[1]:
            unsupported.append(dict(origin=[a,z],reason='copy-maximal-context-mismatch',labels=entry['labels']));continue
        word=records[0][0];require(set(word)<=set('01') and word,'Whole bitrun')
        if entry['expected'] is not None:require(word==entry['expected'],'Saved word binding')
        units.append(dict(id=len(units),origin=[a,z],kind=entry['kind'],word=word,sites=sites,flanks=records[0][1],labels=entry['labels']))
    require(sum(o['kind']=='primitive' for o in units)==118,'All prior primitive units retained')
    sites=sorted(s for o in units for s in o['sites']);require(all(a[1]<=b[0] for a,b in zip(sites,sites[1:])),'Disjoint units')
    return units,dict(exclusions=exclusions,unsupported=unsupported,target_sources=target_sources)


def key(o):return o['kind'],len(o['word']),o['word'].count('1')


def family(units):
    groups=defaultdict(list)
    for o in units:groups[key(o)].append(o)
    classes=[];total=1;nonprimitive=1;pair=None
    for k,rows in sorted(groups.items()):
        counts=Counter(o['word'] for o in rows);size=factorial(len(rows))//prod(factorial(n) for n in counts.values());total*=size
        if k[0]=='nonprimitive':nonprimitive*=size
        texts=sorted(counts)
        for o in rows:o['allowed']=texts
        classes.append(dict(kind=k[0],length=k[1],ones=k[2],origins=[o['id'] for o in rows],texts=[dict(word=w,count=counts[w]) for w in texts],assignments=size))
        if pair is None and k[0]=='nonprimitive' and len(texts)>1:
            pair=next([a['id'],b['id']] for i,a in enumerate(rows) for b in rows[i+1:] if a['word']!=b['word'])
    return dict(classes=classes,total_assignments=total,nonprimitive_assignments=nonprimitive,nonprimitive_mobility=nonprimitive>1,canonical_pair=pair)


def joint(units,requirements,guard=lambda:None):
    counts=Counter((key(o),o['word']) for o in units);byid={o['id']:o for o in units};eligible={int(i):[w for w in byid[int(i)]['allowed'] if all(w[p]=='1' for p in offsets)] for i,offsets in requirements.items()}
    order=sorted(eligible,key=lambda i:(len(eligible[i]),i));chosen={};states=0;hit=False
    def visit(j):
        nonlocal states,hit
        guard();states+=1
        if states>100000:hit=True;return False
        if j==len(order):return True
        i=order[j]
        for w in eligible[i]:
            k=(key(byid[i]),w)
            if counts[k]:
                counts[k]-=1;chosen[i]=w
                if visit(j+1):return True
                counts[k]+=1;chosen.pop(i)
            if hit:return False
        return False
    if not visit(0):return dict(status='unresolved-state-cap' if hit else 'infeasible',states=states)
    for o in units:
        if o['id'] in chosen:continue
        w=next(w for w in o['allowed'] if counts[(key(o),w)]);counts[(key(o),w)]-=1;chosen[o['id']]=w
    return dict(status='feasible',states=states,assignment=[chosen[o['id']] for o in units])


def physical(rope,frame,units,assignment,contexts):
    require(len(assignment)==len(units),'Full assignment')
    require(Counter((key(o),w) for o,w in zip(units,assignment))==Counter((key(o),o['word']) for o in units),'Separate kind/class inventories')
    require(all(w in o['allowed'] for o,w in zip(units,assignment)),'Allowed labels')
    replacements=sorted((a,z,w) for o,w in zip(units,assignment) if w!=o['word'] for a,z in o['sites']);parts=[];cursor=0
    for a,z,w in replacements:parts.extend([rope.sub(frame,cursor,a),rope.text(w)]);cursor=z
    parts.append(rope.sub(frame,cursor,rope.nodes[frame].chars));alt=rope.join(parts)
    for o,w in zip(units,assignment):
        for a,z in o['sites']:require(rope.expand(rope.sub(alt,a,z),512)==w,'Both copies assigned')
    responses=[]
    for c in contexts:
        before=''.join(str(t['value']) for t in c['tokens']);after=''.join(rope.expand(rope.sub(alt,*t['source']),1) for t in c['tokens'])
        responses.append(dict(target=c['leaf'],before=before,after=after,distance=sum(a!=b for a,b in zip(before,after)),before_AND=int('0' not in before),after_AND=int('0' not in after)))
    return dict(changed_origins=sum(w!=o['word'] for o,w in zip(units,assignment)),changed_sites=len(replacements),input_hamming=sum(sum(x!=y for x,y in zip(o['word'],w))*2 for o,w in zip(units,assignment)),responses=responses,method='physical input patch and complete frozen singleton-copy projection')


def assess(rope,frame,units,prior,guard=lambda:None):
    contexts=[c for c in prior['contexts'] if c.get('leaf') in TARGETS];rows=[]
    for c in contexts:
        req=defaultdict(set);missing=[]
        for t in c['tokens']:
            guard();x=t['source'][0];hits=[(o,a) for o in units for a,z in o['sites'] if a<=x<z]
            if not hits:missing.append(t['position']);continue
            require(len(hits)==1 and hits[0][0]['word'][x-hits[0][1]]==str(t['value']),'Target token binding')
            o,a=hits[0];req[o['id']].add(x-a)
        row=dict(target=c['leaf'],requirements={str(i):sorted(v) for i,v in sorted(req.items())},missing_positions=missing);rows.append(row)
        if missing:row['status']='unresolved-target-coverage';continue
        filters=[]
        for i,positions in sorted(req.items()):
            o=units[i];filters.append(dict(origin=i,kind=o['kind'],required=len(positions),ones=o['word'].count('1'),capacity_pass=len(positions)<=o['word'].count('1'),eligible_texts=[w for w in o['allowed'] if all(w[p]=='1' for p in positions)]))
        row['filters']=filters
        if any(not f['capacity_pass'] or not f['eligible_texts'] for f in filters):row['status']='blocked-before-joint';continue
        row['joint']=joint(units,row['requirements'],guard);row['status']=row['joint']['status']
        if row['status']=='feasible':
            row['physical_witness']=physical(rope,frame,units,row['joint']['assignment'],[c]);require(row['physical_witness']['responses'][0]['after_AND']==1,'Actual activation')
    return rows


def fixtures():
    units=[dict(id=i,kind=k,word=w) for i,(k,w) in enumerate([('primitive','01'),('primitive','10'),('nonprimitive','01'),('nonprimitive','10')])]
    f=family(units);require(f['total_assignments']==4 and f['nonprimitive_assignments']==2 and f['canonical_pair']==[2,3],'Separate mobile strata')
    require(joint(units,{'0':[0],'1':[0]})['status']=='infeasible','Cannot borrow other-kind inventory')
    require(joint(units,{'0':[0],'2':[0]})['status']=='feasible','Both classes coherent')
    singleton=[dict(id=0,kind='nonprimitive',word='01')];require(family(singleton)['nonprimitive_assignments']==1,'Singleton no mobility')
    from .historical_rope import Rope
    r=Rope();root=r.text('((01)001)')
    require(descriptor(r,root,2)['kind']=='primitive' and descriptor(r,root,5)['kind']=='nonprimitive','Kinds')
    require(descriptor(r,root,5)['span']==[5,8],'Full maximal run')
    root=r.text('(01)10(01)10')
    units=[dict(id=0,kind='nonprimitive',word='01',sites=[[1,3],[7,9]],allowed=['01','10']),dict(id=1,kind='nonprimitive',word='10',sites=[[4,6],[10,12]],allowed=['01','10'])]
    c=dict(leaf=[0,2],tokens=[dict(source=[1,2],value=0),dict(source=[4,5],value=1)])
    witness=physical(r,root,units,['10','01'],[c])
    require(witness['changed_sites']==4 and witness['input_hamming']==8 and witness['responses'][0]['after']=='10','Linked physical projection')
    require(joint(units,{'0':[0,1]})['status']=='infeasible','Capacity obstruction')
    return dict(status='passed',checks=8)
