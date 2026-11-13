"""B6cu: three releases; frozen B6cr producer and a separate triple-domain checker."""
from collections import Counter
from itertools import combinations
import re
from . import pair_denominator_relaxation as pair

require,Limit,quotient,prior=pair.require,pair.Limit,pair.quotient,pair.prior
prove=pair.prove


def prepare(cell,certificate,removed):
    require(len(removed)==3 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']),'Three distinct sorted releases')
    p=pair.prepare(cell,certificate,removed[:2]);last=removed[2];i=cell['inventory_ids'].index(last)
    p['equations']=[e for e in p['equations'] if e['label']!=['inventory',last]]
    p['removed_inventories']=list(removed);p['released_totals'].append(p['bins'][2*i]+p['bins'][2*i+1])
    return p


# B6cr checker snapshot: only domain arity and descriptive labels change.
# Keep historical code immutable; neither checker calls the producer arithmetic.
def verify(cell,certificate,removed,proof,guard=lambda:None,notify=lambda a,b:None,node_limit=20000,step_limit=200000):
    require(proof['status']=='no-supported-contrast' and proof['witness'] is None and proof['numerical_solver_used'] is False,'Complete negative proof only')
    require(len(removed)==3 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']) and proof['removed_inventories']==list(removed) and all(sum(p)>0 for p in cell['expected']),'Three fixed deletions and positive original support')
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
    rows=cell['rows'];original=[r['word'] for r in rows];D=set(cell['donors']);require(len(removed)==3 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']) and kind in ('control','support-loss'),'Fixed three-release witness question')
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
    require(all(sum(a)==sum(b) for i,a,b in zip(cell['inventory_ids'],before,after) if i not in removed),'Seventeen retained denominators fixed')
    lost=[i for i,b in zip(cell['inventory_ids'],after) if sum(b)==0];cross=[sum(a)*b[1]-a[1]*sum(b) for a,b in zip(before,after)]
    changed=[i for i,d,b in zip(cell['inventory_ids'],cross,after) if sum(b)>0 and d!=0]
    if kind=='control':require(not lost and changed,'Full support and genuine proportion change')
    else:require(lost and set(lost)<=set(removed),'Only released inventories can lose support')
    missing=sorted(used-cell['certified']);status=('supported-control-needs-certificates' if missing else 'verified-supported-control') if kind=='control' else ('support-loss-needs-certificates' if missing else 'verified-support-loss')
    return dict(status=status,removed_inventories=list(removed),before_bins=before,after_bins=after,before_totals=list(map(sum,before)),after_totals=list(map(sum,after)),cross_products=cross,
        changed_ratio_inventory_ids=changed,changed_total_inventory_ids=[i for i,a,b in zip(cell['inventory_ids'],before,after) if sum(a)!=sum(b)],lost_support_inventory_ids=lost,
        moves=moves,participants=sorted(used),additional_uncertified_ids=missing,checker='exact-physical-pair-recount',solver_reused=False)


