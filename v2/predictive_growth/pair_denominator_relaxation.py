"""B6cr: two-denominator deletions, exact proportion goals and physical controls."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from math import prod
import re,time
from . import exact_invariance as prior

require,Limit,quotient=prior.require,prior.Limit,prior.quotient


def signed_interval(terms,box):
    low=high=0
    for n,key in terms:
        a=n*prod(box[i][0] for i in key);b=n*prod(box[i][1] for i in key)
        low+=min(a,b);high+=max(a,b)
    return [low,high]


def prepare(cell,certificate,removed):
    require(len(removed)==2 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']) and all(sum(p)>0 for p in cell['expected']),'Two distinct sorted releases and positive original support');base=prior.prepare(cell,certificate);goals=[]
    for i,(anti,aligned) in enumerate(zip(base['bins'][::2],base['bins'][1::2])):
        N=sum(cell['expected'][i]);A=cell['expected'][i][1];terms=Counter()
        for n,key in aligned:terms[tuple(key)]+=(N-A)*n
        for n,key in anti:terms[tuple(key)]-=A*n
        goals.append([[n,list(key)] for key,n in sorted(terms.items()) if n])
    indices=[cell['inventory_ids'].index(i) for i in removed]
    return dict(**{k:v for k,v in base.items() if k!='equations'},equations=[e for e in base['equations'] if not(e['label'][0]=='inventory' and e['label'][1] in removed)],
        removed_inventories=list(removed),goals=goals,released_totals=[base['bins'][2*i]+base['bins'][2*i+1] for i in indices])


def prove(problem,guard=lambda:None,notify=lambda n:None,node_limit=20000,step_limit=200000,attempt_limit=1000000,depth_limit=256,seconds=3):
    start=time.monotonic();nodes=[];attempts=steps=0;witness=loss=None;reason=None;equations=problem['equations']
    variables=[sorted({i for n,key in e['terms'] for i in key}) for e in equations];forms=[{v:prior.isolate(e['terms'],v) for v in vv} for e,vv in zip(equations,variables)]
    class LocalLimit(Exception):pass
    class Found(Exception):pass
    def budget():
        if time.monotonic()-start>seconds:raise LocalLimit('Per-case proof time ceiling')
        guard()
    def visit(box,depth):
        nonlocal attempts,steps,witness,loss
        if len(nodes)>=node_limit or depth>depth_limit:raise LocalLimit('Proof node/depth ceiling')
        index=len(nodes);node=dict(steps=[],kind='open');nodes.append(node);notify(len(nodes));budget();changed=True
        while changed:
            changed=False
            for j,e in enumerate(equations):
                budget();lo,hi=prior.interval(e['terms'],box)
                if not lo<=e['target']<=hi:node.update(kind='contradiction',equation=j);return index
                for v in variables[j]:
                    attempts+=1
                    if attempts>attempt_limit:raise LocalLimit('Bound-attempt ceiling')
                    lo,hi=prior.narrowed(e,v,box,forms[j][v])
                    if lo>hi:node.update(kind='integer-contradiction',equation=j,variable=v,cut=min(max(lo,box[v][0]),box[v][1]+1));return index
                    if [lo,hi]!=box[v]:
                        if steps>=step_limit:raise LocalLimit('Proof step ceiling')
                        node['steps'].append([j,v,lo,hi]);steps+=1;box[v]=[lo,hi];changed=True
        free=[i for i,(lo,hi) in enumerate(box) if lo<hi]
        if any(prior.interval(p,box)[1]==0 for p in problem['released_totals']):
            node['kind']='zero-support'
            if not free and loss is None:loss=[lo for lo,hi in box]
            return index
        ranges=[signed_interval(p,box) for p in problem['goals']]
        if all(r==[0,0] for r in ranges):node['kind']='association-invariant';return index
        if not free:witness=[lo for lo,hi in box];node['kind']='control';raise Found()
        active=Counter(i for p,r in zip(problem['goals'],ranges) if r!=[0,0] for n,key in p for i in key if i in free)
        v=min(list(active) or free,key=lambda i:(box[i][1]-box[i][0],-active[i],i));middle=sum(box[v])//2
        node.update(kind='split',variable=v,middle=middle,children=[])
        left=[x[:] for x in box];left[v][1]=middle;node['children'].append(visit(left,depth+1))
        right=[x[:] for x in box];right[v][0]=middle+1;node['children'].append(visit(right,depth+1));return index
    status='no-supported-contrast'
    try:visit([x[:] for x in problem['bounds']],0)
    except Found:status='control-table'
    except LocalLimit as e:status='incomplete';reason=str(e)
    return dict(status=status,reason=reason,removed_inventories=problem['removed_inventories'],bounds=problem['bounds'],nodes=nodes,witness=witness,lost_support_point=loss,
        work=dict(nodes=len(nodes),steps=steps,bound_attempts=attempts,seconds=time.monotonic()-start),numerical_solver_used=False)


def verify(cell,certificate,removed,proof,guard=lambda:None,notify=lambda a,b:None,node_limit=20000,step_limit=200000):
    require(proof['status']=='no-supported-contrast' and proof['witness'] is None and proof['numerical_solver_used'] is False,'Complete negative proof only')
    require(len(removed)==2 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']) and proof['removed_inventories']==list(removed) and all(sum(p)>0 for p in cell['expected']),'Two fixed deletions and positive original support')
    groups=[r['members'] for r in certificate['classes']];contents=certificate['contents'];K=len(contents);N=len(groups)*K
    counts=[sum(cell['words'][i]==w for i in cell['donors']) for w in contents];initial=[[0,min(len(g),counts[c])] for g in groups for c in range(K)]
    def polynomial(p):
        terms=[(p['constant'],())] if p['constant'] else []
        terms.extend((n,(g*K+c,)) for g,c,n in p['linear']);terms.extend((n,tuple(sorted((g*K+c,h*K+d)))) for g,c,h,d,n in p['quadratic'])
        require(all(type(n) is int and n>0 and len(set(key))==len(key)<=2 and all(type(i) is int and 0<=i<N for i in key) for n,key in terms),'Raw positive polynomial terms');return terms
    bins=[polynomial(p) for pair in certificate['polynomials'] for p in pair];goals=[]
    for i,pair in enumerate(cell['expected']):
        target={};total=sum(pair);aligned=pair[1]
        for n,key in bins[2*i+1]:target[key]=target.get(key,0)+total*n
        for n,key in bins[2*i]+bins[2*i+1]:target[key]=target.get(key,0)-aligned*n
        goals.append([(n,key) for key,n in target.items() if n])
    indices=[cell['inventory_ids'].index(i) for i in removed];released=[bins[2*j]+bins[2*j+1] for j in indices]
    eq=[([(1,(g*K+c,)) for c in range(K)],len(group)) for g,group in enumerate(groups)]
    eq.extend(([(1,(g*K+c,)) for g in range(len(groups))],counts[c]) for c in range(K))
    eq.extend((bins[2*i]+bins[2*i+1],sum(pair)) for i,pair in enumerate(cell['expected']) if cell['inventory_ids'][i] not in removed)
    def endpoints(poly,box):
        lower=upper=0
        for coefficient,key in poly:
            a=b=1
            for v in key:a*=box[v][0];b*=box[v][1]
            if coefficient<0:a,b=b,a
            lower+=coefficient*a;upper+=coefficient*b
        return lower,upper
    point=[[sum(cell['words'][i]==w for i in group)]*2 for group in groups for w in contents]
    require(all(endpoints(p,point)==(t,t) for p,t in eq) and all(endpoints(p,point)==(0,0) for p in goals),'Original base feasible with unchanged proportions')
    require([endpoints(p,point)[0] for p in bins]==[v for pair in cell['expected'] for v in pair],'Exact original physical counts')
    require(proof['bounds']==initial,'Exact initial box');nodes=proof['nodes'];require(0<len(nodes)<=node_limit,'Bounded nonempty tree')
    seen=set();stack=[(0,initial,0)];steps=branches=invariant=zero=contradictions=maxdepth=0
    def integer(x):return type(x) is int
    def impossible(j,box):
        require(integer(j) and 0<=j<len(eq),'Retained equation identity');p,t=eq[j];lo,hi=endpoints(p,box);return t<lo or t>hi
    while stack:
        index,box,depth=stack.pop();require(integer(index) and 0<=index<len(nodes) and index not in seen,'Unique reachable node');seen.add(index);maxdepth=max(maxdepth,depth);guard();node=nodes[index]
        for step in node['steps']:
            require(len(step)==4 and all(integer(x) for x in step),'Integer bound step');j,v,lo,hi=step
            require(0<=v<N and box[v][0]<=lo<=hi<=box[v][1] and [lo,hi]!=box[v],'Strict subinterval')
            if lo>box[v][0]:
                part=[x[:] for x in box];part[v][1]=lo-1;require(impossible(j,part),'Lower slab impossible')
            if hi<box[v][1]:
                part=[x[:] for x in box];part[v][0]=hi+1;require(impossible(j,part),'Upper slab impossible')
            box[v]=[lo,hi];steps+=1;require(steps<=step_limit,'Verification step ceiling')
            if steps%256==0:guard()
        kind=node['kind']
        if kind=='contradiction':require(impossible(node['equation'],box),'Contradictory leaf');contradictions+=1
        elif kind=='integer-contradiction':
            v,cut=node['variable'],node['cut'];require(integer(v) and 0<=v<N and integer(cut) and box[v][0]<=cut<=box[v][1]+1,'Integer cut')
            for lo,hi in ((box[v][0],cut-1),(cut,box[v][1])):
                if lo<=hi:
                    part=[x[:] for x in box];part[v]=[lo,hi];require(impossible(node['equation'],part),'Every integer part impossible')
            contradictions+=1
        elif kind=='zero-support':require(any(endpoints(p,box)==(0,0) for p in released),'At least one released denominator zero throughout leaf');zero+=1
        elif kind=='association-invariant':require(all(endpoints(p,box)==(0,0) for p in goals),'All cross products vanish');invariant+=1
        else:
            require(kind=='split','No pending leaf');v,m=node['variable'],node['middle'];children=node['children']
            require(integer(v) and 0<=v<N and integer(m) and box[v][0]<=m<box[v][1] and len(children)==2,'Exhaustive integer partition')
            left=[x[:] for x in box];left[v][1]=m;right=[x[:] for x in box];right[v][0]=m+1;stack.extend([(children[1],right,depth+1),(children[0],left,depth+1)]);branches+=1
        notify(len(seen),len(nodes))
    require(len(seen)==len(nodes) and proof['work']['nodes']==len(nodes) and proof['work']['steps']==steps,'Full tree and exact step count');require(invariant>0,'Original positive-support point covered')
    return dict(verdict='verified-no-supported-contrast',removed_inventories=list(removed),nodes=len(nodes),steps=steps,branches=branches,contradiction_leaves=contradictions,
        invariant_leaves=invariant,zero_support_boxes=zero,max_depth=maxdepth,proportions_certified=len(goals),producer_reused=False,support_loss_existence_not_inferred_from_boxes=True)


def verify_assignment(cell,assignment,removed,kind='control'):
    rows=cell['rows'];original=[r['word'] for r in rows];D=set(cell['donors']);require(len(removed)==2 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']) and kind in ('control','support-loss'),'Fixed two-release witness question')
    require(len(assignment)==len(rows) and all(assignment[i]==original[i] for i in range(len(rows)) if i not in D),'Full physical domain, fixed nondonors')
    require(Counter(assignment[i] for i in D)==Counter(original[i] for i in D),'Exact literal multiplicities');weights={}
    for word in set(original+assignment):
        m=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',word);require(m is not None,'Same local tree');a,b,c=m.groups();require('0' in b,'Zero child/root');weights[word]=len(a)+len(c)+1
    require(all(weights[r['word']]==r['features']['W'] for r in rows),'Literal source weights')
    moves=[dict(id=r['id'],slot=i,before=original[i],after=assignment[i]) for i,r in enumerate(rows) if original[i]!=assignment[i]]
    for a,b in combinations([r['slot'] for r in moves],2):require(max(rows[a]['source']['start'],rows[b]['source']['start'])>=min(rows[a]['source']['stop'],rows[b]['source']['stop']),'Disjoint changed targets')
    def count(words):
        bins=[[0,0] for _ in cell['signatures']];used=set()
        for u,v in combinations(range(len(rows)),2):
            a,b=rows[u]['context']['stop_parent'],rows[v]['context']['stop_parent']
            if max(a['start'],b['start'])<min(a['stop'],b['stop']):continue
            paths=tuple(sorted(tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique']) for x in rows[i]['context']['path']) for i in (u,v)))
            key=(tuple(sorted((words[u],words[v]))),paths)
            if key not in cell['signatures']:continue
            i=cell['signatures'].index(key);sign=(weights[words[u]]-weights[words[v]])*(rows[u]['context']['reach']-rows[v]['context']['reach']);require(sign!=0,'Informative pair')
            bins[i][int(sign>0)]+=1;used.update((rows[u]['id'],rows[v]['id']))
        return bins,used
    before,_=count(original);after,used=count(assignment);require(before==cell['expected'],'Saved original bins')
    require(all(sum(a)==sum(b) for i,a,b in zip(cell['inventory_ids'],before,after) if i not in removed),'Eighteen retained denominators fixed')
    lost=[i for i,b in zip(cell['inventory_ids'],after) if sum(b)==0];cross=[sum(a)*b[1]-a[1]*sum(b) for a,b in zip(before,after)]
    changed=[i for i,d,b in zip(cell['inventory_ids'],cross,after) if sum(b)>0 and d!=0]
    if kind=='control':require(not lost and changed,'Full support and genuine proportion change')
    else:require(lost and set(lost)<=set(removed),'Only released inventories can lose support')
    missing=sorted(used-cell['certified']);status=('supported-control-needs-certificates' if missing else 'verified-supported-control') if kind=='control' else ('support-loss-needs-certificates' if missing else 'verified-support-loss')
    return dict(status=status,removed_inventories=list(removed),before_bins=before,after_bins=after,before_totals=list(map(sum,before)),after_totals=list(map(sum,after)),cross_products=cross,
        changed_ratio_inventory_ids=changed,changed_total_inventory_ids=[i for i,a,b in zip(cell['inventory_ids'],before,after) if sum(a)!=sum(b)],lost_support_inventory_ids=lost,
        moves=moves,participants=sorted(used),additional_uncertified_ids=missing,checker='exact-physical-pair-recount',solver_reused=False)


def reuse(problem,old_problem,old_proof):
    """Remap a complete saved tree only when every cited equation remains present."""
    require(old_proof['status']=='no-supported-contrast' and old_proof['witness'] is None,'Complete reusable proof')
    require(problem['bounds']==old_proof['bounds']==old_problem['bounds'] and problem['goals']==old_problem['goals'],'Same domain box and normalized goals')
    # A prior support-zero leaf would require an extra support-identity argument.
    if any(n['kind']=='zero-support' for n in old_proof['nodes']):return None
    lookup={tuple(e['label']):i for i,e in enumerate(problem['equations'])};mapping={}
    used={s[0] for n in old_proof['nodes'] for s in n['steps']}|{n['equation'] for n in old_proof['nodes'] if 'equation' in n}
    for j in used:
        e=old_problem['equations'][j];target=lookup.get(tuple(e['label']))
        if target is None:return None
        require(e==problem['equations'][target],'Identical retained equation');mapping[j]=target
    proof=deepcopy(old_proof);proof.pop('removed_inventory');proof['removed_inventories']=problem['removed_inventories'];proof['reused_from_inventory']=old_problem['removed_inventory']
    proof['work']=dict(nodes=len(proof['nodes']),steps=sum(len(n['steps']) for n in proof['nodes']),bound_attempts=0,seconds=0)
    for n in proof['nodes']:
        for step in n['steps']:step[0]=mapping[step[0]]
        if 'equation' in n:n['equation']=mapping[n['equation']]
    return proof
