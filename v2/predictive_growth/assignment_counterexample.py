"""B6cm A: integer assignment model; numerical proposals, exact witnesses."""
from collections import Counter
from itertools import combinations
import math,re,time,warnings
from . import assignment_control_feasibility as prior

require,Limit,support=prior.require,prior.Limit,prior.support


def compile_model(cell,guard=lambda:None,var_limit=15000,row_limit=50000,nz_limit=250000):
    rows,words,paths=cell['rows'],cell['words'],cell['paths'];donors=cell['donors'];contents=sorted({words[i] for i in donors})
    for u,v in combinations(donors,2):require(rows[u]['source']['stop']<=rows[v]['source']['start'],'All donor targets disjoint')
    variables=[];constraints=[];x={};products={};nz=0
    def variable(label):
        if len(variables)>=var_limit:raise Limit('Model variable ceiling')
        variables.append(label);return len(variables)-1
    def constraint(terms,lower,upper,label):
        nonlocal nz
        terms=sorted((i,c) for i,c in terms.items() if c);nz+=len(terms)
        if len(constraints)>=row_limit or nz>nz_limit:raise Limit('Model constraint/coefficient ceiling')
        constraints.append(dict(terms=terms,lower=lower,upper=upper,label=label))
    for i in donors:
        x[i]=[variable(['x',i,c]) for c in range(len(contents))]
        constraint(dict.fromkeys(x[i],1),1,1,'one-content')
    multiplicity=Counter(words[i] for i in donors)
    for c,w in enumerate(contents):constraint({x[i][c]:1 for i in donors},multiplicity[w],multiplicity[w],'content-multiplicity')
    def factor(i,w):
        return ('var',x[i][contents.index(w)]) if i in x and w in contents else ('const',0 if i in x else int(words[i]==w))
    def term(expr,a,b):
        if ('const',0) in (a,b):return
        if a[0]==b[0]=='const':expr['constant']+=1;return
        if a[0]=='const':index=b[1]
        elif b[0]=='const':index=a[1]
        else:
            key=tuple(sorted((a[1],b[1])))
            if key not in products:
                index=variable(['product',*key]);products[key]=index;u,v=key
                constraint({index:1,u:-1},None,0,'and-upper')
                constraint({index:1,v:-1},None,0,'and-upper')
                constraint({index:1,u:-1,v:-1},-1,None,'and-lower')
            index=products[key]
        expr['terms'][index]+=1
    bins=[]
    for ws,ps in cell['signatures']:
        pair=[dict(constant=0,terms=Counter()) for _ in (0,1)]
        for u,v in combinations(range(len(rows)),2):
            if tuple(sorted((paths[u],paths[v])))!=ps or not support.disjoint(rows[u],rows[v]):continue
            for a,b in (ws,tuple(reversed(ws))):
                aligned=int((cell['weights'][a]-cell['weights'][b])*(cell['reach'][u]-cell['reach'][v])>0)
                term(pair[aligned],factor(u,a),factor(v,b))
        bins.append(pair);guard()
    selectors=[]
    for i,(pair,original) in enumerate(zip(bins,cell['expected'])):
        anti,aligned=pair;N=sum(original);A=original[1];terms=anti['terms']+aligned['terms']
        constant=anti['constant']+aligned['constant'];constraint(terms,N-constant,N-constant,'inventory-total')
        if A<N:
            q=variable(['selector',i,1]);selectors.append(q);terms=aligned['terms'].copy();terms[q]-=A+1
            constraint(terms,-aligned['constant'],None,'increase-if-selected')
        if A>0:
            q=variable(['selector',i,-1]);selectors.append(q);terms=aligned['terms'].copy();terms[q]+=N-A+1
            constraint(terms,None,N-aligned['constant'],'decrease-if-selected')
    constraint(dict.fromkeys(selectors,1),1,1,'different-association')
    for pair in bins:
        for expr in pair:expr['terms']=sorted(expr['terms'].items())
    result=dict(schema='b6cm-binary-model-v1',contents=contents,donors=donors,x=[x[i] for i in donors],variables=variables,constraints=constraints,bins=bins,
        original_bins=cell['expected'],objective='zero-feasibility-only',limits=dict(solver_seconds=100,node_limit=50000,threads=1,seed=0),nonzeros=nz)
    initial=encode(result,words)
    require(model_bins(result,initial)==cell['expected'],'Model original bins')
    require(violations(result,initial)==['different-association'],'Original assignment satisfies all base constraints')
    return result


def model_bins(model,vector):
    return [[e['constant']+sum(c*vector[i] for i,c in e['terms']) for e in pair] for pair in model['bins']]


def encode(model,assignment):
    v=[0]*len(model['variables']);chosen=False
    for j,label in enumerate(model['variables']):
        kind,a,b=label
        if kind=='x':v[j]=int(assignment[a]==model['contents'][b])
        elif kind=='product':v[j]=v[a]*v[b]
        else:
            A=model_bins(model,v)[a][1];old=model['original_bins'][a][1]
            if not chosen and (A-old)*b>0:v[j]=1;chosen=True
    return v


def violations(model,vector):
    bad=[]
    for row in model['constraints']:
        value=sum(c*vector[i] for i,c in row['terms'])
        if (row['lower'] is not None and value<row['lower']) or (row['upper'] is not None and value>row['upper']):bad.append(row['label'])
    return bad


def solve(model):
    import numpy as np
    import scipy
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import coo_matrix
    start=time.monotonic();n=len(model['variables']);rr=[];cc=[];data=[];lower=[];upper=[]
    for j,row in enumerate(model['constraints']):
        for i,c in row['terms']:rr.append(j);cc.append(i);data.append(c)
        lower.append(-np.inf if row['lower'] is None else row['lower']);upper.append(np.inf if row['upper'] is None else row['upper'])
    matrix=coo_matrix((data,(rr,cc)),shape=(len(lower),n)).tocsc();limit=model['limits']
    options=dict(time_limit=limit['solver_seconds'],node_limit=limit['node_limit'],threads=limit['threads'],random_seed=limit['seed'],presolve=True,disp=False,mip_rel_gap=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');r=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lower,upper),options=options.copy())
    return dict(status=int(r.status),message=str(r.message),x=None if r.x is None else r.x.tolist(),elapsed_seconds=time.monotonic()-start,
        nodes=None if r.get('mip_node_count') is None else int(r.mip_node_count),options=options,warnings=[str(w.message) for w in caught],scipy=scipy.__version__,numpy=np.__version__,is_exact_infeasibility_proof=False)


def decode(cell,model,result,tolerance=1e-6):
    if result.get('x') is None:return None
    vector=result['x'];require(len(vector)==len(model['variables']),'Complete numeric vector');assignment=cell['words'][:]
    for slot,indices in zip(model['donors'],model['x']):
        values=[vector[i] for i in indices]
        require(all(math.isfinite(x) and min(abs(x),abs(x-1))<=tolerance for x in values),'Integral assignment proposal')
        picked=[c for c,x in enumerate(values) if x>0.5];require(len(picked)==1,'One content in decoded proposal');assignment[slot]=model['contents'][picked[0]]
    return assignment


def verify_assignment(cell,assignment):
    """Enumerate physical pairs from raw rows; no compiler/solver expressions."""
    rows=cell['rows'];original=[r['word'] for r in rows];donors=set(cell['donors']);require(len(assignment)==len(rows),'Full assignment domain')
    require(all(assignment[i]==original[i] for i in range(len(rows)) if i not in donors),'Nondonors fixed')
    require(Counter(assignment[i] for i in donors)==Counter(original[i] for i in donors),'Exact donor content multiplicities')
    weights={}
    for word in set(original+assignment):
        m=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',word);require(m is not None,'Same local tree')
        a,b,c=m.groups();require('0' in b,'Child and root zero');weights[word]=len(a)+len(c)+1
    for r in rows:require(weights[r['word']]==r['features']['W'],'Literal original weight')
    moves=[dict(id=r['id'],slot=i,before=original[i],after=assignment[i]) for i,r in enumerate(rows) if original[i]!=assignment[i]]
    for a,b in combinations([x['slot'] for x in moves],2):require(max(rows[a]['source']['start'],rows[b]['source']['start'])>=min(rows[a]['source']['stop'],rows[b]['source']['stop']),'Changed targets disjoint')
    def count(words):
        bins=[[0,0] for _ in cell['signatures']];used=set()
        for u,v in combinations(range(len(rows)),2):
            a,b=rows[u]['context']['stop_parent'],rows[v]['context']['stop_parent']
            if max(a['start'],b['start'])<min(a['stop'],b['stop']):continue
            p=tuple(sorted((tuple(tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique'])) for x in rows[u]['context']['path']),tuple(tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique'])) for x in rows[v]['context']['path']))))
            key=(tuple(sorted((words[u],words[v]))),p)
            if key not in cell['signatures']:continue
            k=cell['signatures'].index(key);sign=(weights[words[u]]-weights[words[v]])*(rows[u]['context']['reach']-rows[v]['context']['reach']);require(sign!=0,'Informative pair')
            bins[k][int(sign>0)]+=1;used.update((rows[u]['id'],rows[v]['id']))
        return bins,used
    before,_=count(original);after,used=count(assignment)
    require(before==cell['expected'],'Exact original physical bins')
    require(all(sum(a)==sum(b) for a,b in zip(before,after)),'Every inventory denominator fixed')
    changed=[i for i,(a,b) in zip(cell['inventory_ids'],zip(before,after)) if a!=b];require(changed,'Nontrivial association change')
    missing=sorted(used-cell['certified'])
    return dict(status='witness-needs-certificates' if missing else 'verified-counterexample',before_bins=before,after_bins=after,changed_inventory_ids=changed,
        moves=moves,participants=sorted(used),additional_uncertified_ids=missing,checker='exact-integer-physical-pair-enumeration',solver_reused=False)
