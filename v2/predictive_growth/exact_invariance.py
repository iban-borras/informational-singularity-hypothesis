"""B6cp: integer interval proof trees, checked by independent excluded-slice tests."""
from collections import Counter
from math import prod
import time
from . import structural_equivalence as quotient

require,Limit=quotient.require,quotient.Limit


def prepare(cell,certificate):
    groups=[r['members'] for r in certificate['classes']];contents=certificate['contents'];K=len(contents)
    mult=Counter(cell['words'][i] for i in cell['donors']);sizes=list(map(len,groups))
    bounds=[[0,min(n,mult[w])] for n in sizes for w in contents]
    def terms(p):
        out=Counter({():p['constant']})
        for g,c,n in p['linear']:out[(g*K+c,)]+=n
        for g,c,h,d,n in p['quadratic']:out[tuple(sorted((g*K+c,h*K+d)))]+=n
        return [[n,list(key)] for key,n in sorted(out.items()) if n]
    bins=[terms(p) for pair in certificate['polynomials'] for p in pair];original=[x for pair in cell['expected'] for x in pair]
    equations=[dict(terms=[[1,[g*K+c]] for c in range(K)],target=n,label=['row',g]) for g,n in enumerate(sizes)]
    equations.extend(dict(terms=[[1,[g*K+c]] for g in range(len(groups))],target=mult[w],label=['column',c]) for c,w in enumerate(contents))
    equations.extend(dict(terms=a+b,target=sum(pair),label=['inventory',i]) for i,a,b,pair in zip(cell['inventory_ids'],bins[::2],bins[1::2],cell['expected']))
    point=[sum(cell['words'][i]==w for i in g) for g in groups for w in contents]
    result=dict(shape=[len(groups),K],bounds=bounds,equations=equations,bins=bins,original=original,original_point=point)
    for p in [e['terms'] for e in equations]+bins:
        require(all(type(n) is int and n>0 and len(key)==len(set(key))<=2 and all(type(i) is int and 0<=i<len(bounds) for i in key) for n,key in p),'Nonnegative multilinear integer polynomials')
    require(all(0<=v<=b[1] for v,b in zip(point,bounds)),'Original point bounds')
    require(all(sum(n*prod(point[i] for i in key) for n,key in e['terms'])==e['target'] for e in equations),'Original feasible base')
    require([sum(n*prod(point[i] for i in key) for n,key in p) for p in bins]==original,'Original bin identities');return result


def interval(terms,box):return [sum(n*prod(box[i][k] for i in key) for n,key in terms) for k in (0,1)]


def isolate(terms,v):
    return ([(n,[i for i in key if i!=v]) for n,key in terms if v in key],[(n,key) for n,key in terms if v not in key])


def narrowed(equation,v,box,parts=None):
    a,b=parts if parts is not None else isolate(equation['terms'],v)
    amin,amax=interval(a,box);bmin,bmax=interval(b,box);lo,hi=box[v];N=equation['target']
    if amax:lo=max(lo,-((bmax-N)//amax))
    if amin:hi=min(hi,(N-bmin)//amin)
    return lo,hi


def prove(problem,guard=lambda:None,notify=lambda n:None,node_limit=50000,step_limit=500000,attempt_limit=2000000,depth_limit=256,seconds=100):
    start=time.monotonic();nodes=[];attempts=steps=0;witness=None;reason=None
    equations=problem['equations'];variables=[sorted({i for n,key in e['terms'] for i in key}) for e in equations]
    forms=[{v:isolate(e['terms'],v) for v in vv} for e,vv in zip(equations,variables)]
    class LocalLimit(Exception):pass
    class Found(Exception):pass
    def budget():
        if time.monotonic()-start>seconds:raise LocalLimit('Per-cell proof time ceiling')
        guard()
    def visit(box,depth):
        nonlocal attempts,steps,witness
        if len(nodes)>=node_limit or depth>depth_limit:raise LocalLimit('Proof node/depth ceiling')
        index=len(nodes);node=dict(steps=[],kind='open');nodes.append(node);notify(len(nodes));budget()
        changed=True
        while changed:
            changed=False
            for j,e in enumerate(equations):
                budget();lo,hi=interval(e['terms'],box)
                if not lo<=e['target']<=hi:node.update(kind='contradiction',equation=j);return index
                for v in variables[j]:
                    attempts+=1
                    if attempts>attempt_limit:raise LocalLimit('Bound-attempt ceiling')
                    lo,hi=narrowed(e,v,box,forms[j][v])
                    if lo>hi:
                        node.update(kind='integer-contradiction',equation=j,variable=v,cut=min(max(lo,box[v][0]),box[v][1]+1));return index
                    if [lo,hi]!=box[v]:
                        if steps>=step_limit:raise LocalLimit('Proof step ceiling')
                        node['steps'].append([j,v,lo,hi]);steps+=1;box[v]=[lo,hi];changed=True
        ranges=[interval(p,box) for p in problem['bins']]
        if all(x==[v,v] for x,v in zip(ranges,problem['original'])):node['kind']='invariant';return index
        free=[i for i,(lo,hi) in enumerate(box) if lo<hi]
        if not free:
            witness=[lo for lo,hi in box];node['kind']='witness';raise Found()
        active=Counter(i for p,r,value in zip(problem['bins'],ranges,problem['original']) if r!=[value,value] for n,key in p for i in key if i in free)
        choices=list(active) or free;v=min(choices,key=lambda i:(box[i][1]-box[i][0],-active[i],i));middle=sum(box[v])//2
        node.update(kind='split',variable=v,middle=middle,children=[])
        left=[x[:] for x in box];left[v][1]=middle;node['children'].append(visit(left,depth+1))
        right=[x[:] for x in box];right[v][0]=middle+1;node['children'].append(visit(right,depth+1));return index
    status='invariant'
    try:visit([x[:] for x in problem['bounds']],0)
    except Found:status='counterexample-table'
    except LocalLimit as e:status='incomplete';reason=str(e)
    return dict(status=status,reason=reason,bounds=problem['bounds'],original=problem['original'],nodes=nodes,witness=witness,
        work=dict(nodes=len(nodes),steps=steps,bound_attempts=attempts,seconds=time.monotonic()-start),numerical_solver_used=False)


def verify(cell,certificate,proof,guard=lambda:None,notify=lambda a,b:None,node_limit=50000,step_limit=500000):
    """Rebind margins; validate excluded slabs instead of repeating bound propagation."""
    require(proof['status']=='invariant' and proof['witness'] is None and proof['numerical_solver_used'] is False,'Complete invariant proof only')
    groups=[r['members'] for r in certificate['classes']];contents=certificate['contents'];K=len(contents);N=len(groups)*K
    counts=[sum(cell['words'][i]==w for i in cell['donors']) for w in contents]
    initial=[[0,min(len(g),counts[c])] for g in groups for c in range(K)]
    original=[x for pair in cell['expected'] for x in pair]
    def polynomial(p):
        terms=[(p['constant'],())] if p['constant'] else []
        terms.extend((n,(g*K+c,)) for g,c,n in p['linear'])
        terms.extend((n,(g*K+c,h*K+d)) for g,c,h,d,n in p['quadratic'])
        require(all(type(n) is int and n>0 and len(set(key))==len(key)<=2 and all(type(i) is int and 0<=i<N for i in key) for n,key in terms),'Valid raw polynomial terms')
        return terms
    polynomials=[polynomial(p) for pair in certificate['polynomials'] for p in pair]
    eq=[([(1,(g*K+c,)) for c in range(K)],len(group)) for g,group in enumerate(groups)]
    eq.extend(([(1,(g*K+c,)) for g in range(len(groups))],counts[c]) for c in range(K))
    eq.extend((polynomials[2*i]+polynomials[2*i+1],sum(pair)) for i,pair in enumerate(cell['expected']))
    def endpoints(poly,box):
        low=high=0
        for coefficient,key in poly:
            a=b=coefficient
            for v in key:a*=box[v][0];b*=box[v][1]
            low+=a;high+=b
        return low,high
    point=[[sum(cell['words'][i]==w for i in group)]*2 for group in groups for w in contents]
    require(all(initial[i][0]<=x[0]<=initial[i][1] for i,x in enumerate(point)),'Original feasible bounds')
    require(all(endpoints(poly,point)==(target,target) for poly,target in eq),'Nonempty original feasible domain')
    require([endpoints(p,point)[0] for p in polynomials]==original,'Exact original bins')
    require(proof['bounds']==initial and proof['original']==original,'Exact initial domain and target')
    nodes=proof['nodes'];require(0<len(nodes)<=node_limit,'Bounded nonempty proof tree');seen=set();stack=[(0,initial,0)]
    steps=branches=invariant=contradictions=maxdepth=free_invariant=0;used=set()
    def integer(x):return type(x) is int
    def impossible(j,box):
        require(integer(j) and 0<=j<len(eq),'Equation identity');used.add(j);poly,target=eq[j];lo,hi=endpoints(poly,box);return target<lo or target>hi
    while stack:
        index,box,depth=stack.pop();require(integer(index) and 0<=index<len(nodes) and index not in seen,'Unique reachable tree node');seen.add(index);maxdepth=max(maxdepth,depth);guard()
        node=nodes[index]
        for step in node['steps']:
            require(len(step)==4 and all(integer(x) for x in step),'Integral proof step');j,v,lo,hi=step
            require(0<=v<N and box[v][0]<=lo<=hi<=box[v][1] and [lo,hi]!=box[v],'Strict interval tightening')
            if lo>box[v][0]:
                removed=[x[:] for x in box];removed[v][1]=lo-1;require(impossible(j,removed),'Excluded lower slab contradicts equation')
            if hi<box[v][1]:
                removed=[x[:] for x in box];removed[v][0]=hi+1;require(impossible(j,removed),'Excluded upper slab contradicts equation')
            box[v]=[lo,hi];steps+=1;require(steps<=step_limit,'Proof verification step ceiling')
        kind=node['kind']
        if kind=='contradiction':require(impossible(node['equation'],box),'Contradictory leaf');contradictions+=1
        elif kind=='integer-contradiction':
            v,cut=node['variable'],node['cut'];require(integer(v) and 0<=v<N and integer(cut) and box[v][0]<=cut<=box[v][1]+1,'Integer cut identity')
            for lo,hi in ((box[v][0],cut-1),(cut,box[v][1])):
                if lo<=hi:
                    part=[x[:] for x in box];part[v]=[lo,hi];require(impossible(node['equation'],part),'Every integer-cut part impossible')
            contradictions+=1
        elif kind=='invariant':
            require(all(endpoints(p,box)==(v,v) for p,v in zip(polynomials,original)),'Every bin forced in leaf');invariant+=1;free_invariant+=any(lo<hi for lo,hi in box)
        else:
            require(kind=='split','No pending or unknown leaf');v,m=node['variable'],node['middle'];children=node['children']
            require(integer(v) and 0<=v<N and integer(m) and box[v][0]<=m<box[v][1] and len(children)==2,'Full two-way integer partition')
            left=[x[:] for x in box];left[v][1]=m;right=[x[:] for x in box];right[v][0]=m+1
            stack.extend([(children[1],right,depth+1),(children[0],left,depth+1)]);branches+=1
        notify(len(seen),len(nodes))
    require(len(seen)==len(nodes) and proof['work']['nodes']==len(nodes) and proof['work']['steps']==steps,'No orphan nodes and exact work counts')
    require(invariant>0,'Nonempty domain has an invariant leaf')
    labels=[['row',g] for g in range(len(groups))]+[['column',c] for c in range(K)]+[['inventory',i] for i in cell['inventory_ids']]
    return dict(verdict='verified-exact-invariance',nodes=len(nodes),steps=steps,branches=branches,invariant_leaves=invariant,contradiction_leaves=contradictions,
        invariant_boxes_with_free_counts=free_invariant,max_depth=maxdepth,equations_used=[labels[j] for j in sorted(used)],bins_certified=len(original),producer_reused=False,numerical_solver_used=False)
