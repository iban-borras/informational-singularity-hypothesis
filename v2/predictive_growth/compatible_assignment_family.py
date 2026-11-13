"""B6cs: complete supported table catalog and exact physical literal multiplicities."""
from collections import Counter
from itertools import combinations
from math import prod,factorial,comb
from fractions import Fraction
import re,time
from . import exact_invariance as prior
from . import pair_denominator_relaxation as pair

require,Limit,quotient=prior.require,prior.Limit,prior.quotient
prepare,signed_interval=pair.prepare,pair.signed_interval


def enumerate_tables(problem,guard=lambda:None,notify=lambda n:None,node_limit=20000,step_limit=200000,attempt_limit=1000000,depth_limit=256,table_limit=10000,seconds=600):
    start=time.monotonic();nodes=[];tables=[];attempts=steps=0;reason=None;equations=problem['equations']
    variables=[sorted({i for n,key in e['terms'] for i in key}) for e in equations];forms=[{v:prior.isolate(e['terms'],v) for v in vv} for e,vv in zip(equations,variables)]
    class LocalLimit(Exception):pass
    def budget():
        if time.monotonic()-start>seconds:raise LocalLimit('Per-case proof time ceiling')
        guard()
    def visit(box,depth):
        nonlocal attempts,steps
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
            return index
        if not free:
            if len(tables)>=table_limit:raise LocalLimit('Table count ceiling')
            node.update(kind='table',table_index=len(tables));tables.append([lo for lo,hi in box]);return index
        ranges=[signed_interval(p,box) for p in problem['goals']]
        active=Counter(i for p,r in zip(problem['goals'],ranges) if r!=[0,0] for n,key in p for i in key if i in free)
        v=min(list(active) or free,key=lambda i:(box[i][1]-box[i][0],-active[i],i));middle=sum(box[v])//2
        node.update(kind='split',variable=v,middle=middle,children=[])
        left=[x[:] for x in box];left[v][1]=middle;node['children'].append(visit(left,depth+1))
        right=[x[:] for x in box];right[v][0]=middle+1;node['children'].append(visit(right,depth+1));return index
    status='complete-supported-family'
    try:visit([x[:] for x in problem['bounds']],0)
    except LocalLimit as e:status='incomplete';reason=str(e)
    return dict(status=status,reason=reason,removed_inventories=problem['removed_inventories'],bounds=problem['bounds'],nodes=nodes,tables=tables,
        work=dict(nodes=len(nodes),steps=steps,bound_attempts=attempts,seconds=time.monotonic()-start),numerical_solver_used=False)


def verify(cell,certificate,removed,proof,guard=lambda:None,notify=lambda a,b:None,node_limit=20000,step_limit=200000,table_limit=10000):
    require(proof['status']=='complete-supported-family' and proof['numerical_solver_used'] is False,'Complete family proof only')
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
    tables=proof['tables'];require(0<len(tables)<=table_limit,'Bounded nonempty table catalog')
    seen=set();seen_tables=set();distinct_points=set();stack=[(0,initial,0)];steps=branches=zero=contradictions=maxdepth=0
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
        elif kind=='table':
            j=node['table_index'];require(integer(j) and 0<=j<len(tables) and j not in seen_tables,'Unique table leaf');seen_tables.add(j)
            require(all(lo==hi for lo,hi in box),'Singleton table leaf');point_values=[lo for lo,hi in box]
            require(tables[j]==point_values and all(integer(x) for x in tables[j]),'Exact table point')
            require(all(endpoints(p,box)==(t,t) for p,t in eq) and all(endpoints(p,box)[0]>0 for p in released),'Feasible full-support table')
            require(tuple(point_values) not in distinct_points,'No duplicate table');distinct_points.add(tuple(point_values))
        else:
            require(kind=='split','No pending leaf');v,m=node['variable'],node['middle'];children=node['children']
            require(integer(v) and 0<=v<N and integer(m) and box[v][0]<=m<box[v][1] and len(children)==2,'Exhaustive integer partition')
            left=[x[:] for x in box];left[v][1]=m;right=[x[:] for x in box];right[v][0]=m+1;stack.extend([(children[1],right,depth+1),(children[0],left,depth+1)]);branches+=1
        notify(len(seen),len(nodes))
    require(len(seen)==len(nodes) and proof['work']['nodes']==len(nodes) and proof['work']['steps']==steps,'Full tree and exact step count')
    require(seen_tables==set(range(len(tables))) and tuple(x[0] for x in point) in distinct_points,'Full catalog including original')
    return dict(verdict='verified-complete-supported-family',removed_inventories=list(removed),nodes=len(nodes),steps=steps,branches=branches,contradiction_leaves=contradictions,
        table_leaves=len(tables),zero_support_boxes=zero,max_depth=maxdepth,producer_reused=False,support_loss_existence_not_inferred_from_boxes=True)


def verify_assignment(cell,assignment,removed):
    rows=cell['rows'];original=[r['word'] for r in rows];D=set(cell['donors']);require(len(removed)==2 and list(removed)==sorted(set(removed)) and set(removed)<=set(cell['inventory_ids']),'Fixed two-release family domain')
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
    require(not lost,'Full support for every family table')
    missing=sorted(used-cell['certified']);status='family-table-needs-certificates' if missing else 'verified-family-table'
    return dict(status=status,removed_inventories=list(removed),before_bins=before,after_bins=after,before_totals=list(map(sum,before)),after_totals=list(map(sum,after)),cross_products=cross,
        changed_ratio_inventory_ids=changed,changed_total_inventory_ids=[i for i,a,b in zip(cell['inventory_ids'],before,after) if sum(a)!=sum(b)],lost_support_inventory_ids=lost,
        moves=moves,participants=sorted(used),additional_uncertified_ids=missing,checker='exact-physical-pair-recount',solver_reused=False)


def family(problem,proof):
    require(proof['status']=='complete-supported-family','No normalization of partial catalog');G,K=problem['shape'];rows=[]
    for i,point in enumerate(proof['tables']):
        table=[point[g*K:(g+1)*K] for g in range(G)]
        weight=prod(factorial(sum(row))//prod(factorial(n) for n in row) for row in table)
        flat=[sum(n*prod(point[v] for v in key) for n,key in p) for p in problem['bins']];bins=[flat[j:j+2] for j in range(0,len(flat),2)]
        require(all(sum(p)>0 for p in bins),'Positive support before ratios')
        rows.append(dict(table_id=i,table=table,physical_multiplicity=weight,bins=bins,totals=list(map(sum,bins)),aligned_proportions=[str(Fraction(a,sum((n,a)))) for n,a in bins],original_table=point==problem['original_point']))
    total=sum(r['physical_multiplicity'] for r in rows);require(total>0,'Positive family mass')
    for r in rows:r.update(physical_mass_fraction=str(Fraction(r['physical_multiplicity'],total)),equal_table_fraction=str(Fraction(1,len(rows))))
    return dict(status='complete-supported-family',table_count=len(rows),physical_assignment_count=total,tables=rows,
        measure='Distinct literal assignments to distinct physical donor slots; identical contents indistinguishable.',inferential_null=False)


def verify_multiplicities(cell,certificate,proof,result):
    require(proof['status']==result['status']=='complete-supported-family','Complete family only');groups=[r['members'] for r in certificate['classes']];contents=certificate['contents'];K=len(contents)
    rows=result['tables'];require(result['table_count']==len(rows)==len(proof['tables']),'Same complete table list');weights=[];originals=0
    for i,r in enumerate(rows):
        table=r['table'];require(r['table_id']==i and len(table)==len(groups) and all(len(row)==K for row in table) and sum(table,[])==proof['tables'][i],'Bound table identity')
        require(all(type(x) is int and x>=0 for row in table for x in row),'Integer table entries')
        require([sum(row) for row in table]==list(map(len,groups)),'Class capacities')
        require([sum(row[k] for row in table) for k in range(K)]==[sum(cell['words'][i]==w for i in cell['donors']) for w in contents],'Literal margins')
        weight=1
        for group,row in zip(groups,table):
            remaining=len(group)
            for n in row:weight*=comb(remaining,n);remaining-=n
            require(remaining==0,'Multinomial row exhaustion')
        require(r['physical_multiplicity']==weight,'Independent binomial orbit count');weights.append(weight)
        original=all(row==[sum(cell['words'][i]==w for i in group) for w in contents] for row,group in zip(table,groups))
        require(r['original_table']==original,'Original table identity');originals+=original
    total=sum(weights);require(result['physical_assignment_count']==total and originals==1,'Exact family mass and unique original table')
    for r,w in zip(rows,weights):require(r['physical_mass_fraction']==str(Fraction(w,total)) and r['equal_table_fraction']==str(Fraction(1,len(rows))),'Exact descriptive mass fractions')
    require(result['inferential_null'] is False,'No inferential null claim')
    return dict(verdict='verified-physical-multiplicities',table_count=len(rows),physical_assignment_count=total,original_tables=originals,producer_reused=False,
        method='Successive binomial choices within each class; disjoint table fibers summed.')
