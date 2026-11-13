"""B6co A: bounded count-table MILP; exact product encoding and physical witnesses."""
from collections import Counter
import math,time,warnings
from . import assignment_counterexample as physical
from . import structural_equivalence as quotient

require,Limit=physical.require,physical.Limit
model_bins=physical.model_bins


def compile_model(cell,certificate,guard=lambda:None,var_limit=15000,row_limit=50000,nz_limit=250000):
    groups=[g['members'] for g in certificate['classes']];contents=certificate['contents'];multiplicity=Counter(cell['words'][i] for i in cell['donors'])
    require(certificate['original_bins']==cell['expected'],'Same certified original bins')
    variables=[];upper=[];constraints=[];nz=0;bits={};products={}
    def variable(label,bound):
        if len(variables)>=var_limit:raise Limit('Model variable ceiling')
        require(isinstance(bound,int) and bound>=0,'Integer variable bound');variables.append(label);upper.append(bound);return len(variables)-1
    def constraint(terms,lo,hi,label):
        nonlocal nz
        terms=sorted((i,c) for i,c in terms.items() if c);nz+=len(terms)
        if len(constraints)>=row_limit or nz>nz_limit:raise Limit('Model constraint/coefficient ceiling')
        constraints.append(dict(terms=terms,lower=lo,upper=hi,label=label))
    y=[[variable(['count',g,c],min(len(members),multiplicity[w])) for c,w in enumerate(contents)] for g,members in enumerate(groups)]
    for members,indices in zip(groups,y):constraint(dict.fromkeys(indices,1),len(members),len(members),'class-capacity')
    for c,w in enumerate(contents):constraint({indices[c]:1 for indices in y},multiplicity[w],multiplicity[w],'content-multiplicity')
    def product(a,b):
        key=tuple(sorted((a,b)))
        if key in products:return products[key]
        u,v=sorted((a,b),key=lambda i:(upper[i],i));expr=Counter()
        if not upper[u] or not upper[v]:products[key]=expr;return expr
        if u not in bits:
            bits[u]=[variable(['bit',u,k],1) for k in range(upper[u].bit_length())]
            terms={u:1};terms.update({j:-(1<<k) for k,j in enumerate(bits[u])});constraint(terms,0,0,'binary-expansion')
        for k,binary in enumerate(bits[u]):
            z=variable(['gated',v,binary],upper[v]);U=upper[v]
            constraint({z:1,binary:-U},None,0,'product-bit-upper')
            constraint({z:1,v:-1},None,0,'product-count-upper')
            constraint({z:1,v:-1,binary:-U},-U,None,'product-lower');expr[z]=1<<k
        products[key]=expr;return expr
    bins=[]
    for pair in certificate['polynomials']:
        out=[]
        for p in pair:
            terms=Counter()
            for g,c,n in p['linear']:terms[y[g][c]]+=n
            for g,c,h,d,n in p['quadratic']:
                for index,value in product(y[g][c],y[h][d]).items():terms[index]+=n*value
            out.append(dict(constant=p['constant'],terms=terms))
        bins.append(out);guard()
    selectors=[]
    for i,(pair,original) in enumerate(zip(bins,cell['expected'])):
        anti,aligned=pair;N=sum(original);A=original[1]
        constraint(anti['terms']+aligned['terms'],N-anti['constant']-aligned['constant'],N-anti['constant']-aligned['constant'],'inventory-total')
        if A<N:
            q=variable(['selector',i,1],1);selectors.append(q);terms=aligned['terms'].copy();terms[q]-=A+1
            constraint(terms,-aligned['constant'],None,'increase-if-selected')
        if A>0:
            q=variable(['selector',i,-1],1);selectors.append(q);terms=aligned['terms'].copy();terms[q]+=N-A+1
            constraint(terms,None,N-aligned['constant'],'decrease-if-selected')
    constraint(dict.fromkeys(selectors,1),1,1,'different-association')
    for pair in bins:
        for p in pair:p['terms']=sorted(p['terms'].items())
    result=dict(schema='b6co-count-table-model-v1',classes=groups,contents=contents,y=y,variables=variables,upper=upper,constraints=constraints,bins=bins,
        original_bins=cell['expected'],original_table=certificate['original_table'],objective='zero-feasibility-only',nonzeros=nz,
        limits=dict(solver_seconds=100,node_limit=50000,threads=1,seed=0),product_pairs=len(products),binary_expansions=len(bits))
    initial=encode(result,result['original_table']);require(model_bins(result,initial)==cell['expected'],'Model original bins')
    require(violations(result,initial)==['different-association'],'Original satisfies all base constraints');return result


def encode(model,table):
    require(len(table)==len(model['y']) and all(len(x)==len(model['contents']) for x in table),'Full count table')
    v=[0]*len(model['variables']);chosen=False
    for j,(kind,a,b) in enumerate(model['variables']):
        if kind=='count':v[j]=table[a][b]
        elif kind=='bit':v[j]=(v[a]>>b)&1
        elif kind=='gated':v[j]=v[a]*v[b]
        elif not chosen and (model_bins(model,v)[a][1]-model['original_bins'][a][1])*b>0:v[j]=1;chosen=True
    return v


def violations(model,vector):
    if len(vector)!=len(model['variables']):return ['vector-length']
    bad=['integral-bounds'] if any(not isinstance(x,int) or not 0<=x<=u for x,u in zip(vector,model['upper'])) else []
    return bad+physical.violations(model,vector)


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
        warnings.simplefilter('always');r=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(np.zeros(n),model['upper']),constraints=LinearConstraint(matrix,lower,upper),options=options.copy())
    return dict(status=int(r.status),message=str(r.message),x=None if r.x is None else r.x.tolist(),elapsed_seconds=time.monotonic()-start,
        nodes=None if r.get('mip_node_count') is None else int(r.mip_node_count),options=options,warnings=[str(w.message) for w in caught],scipy=scipy.__version__,numpy=np.__version__,is_exact_infeasibility_proof=False)


def decode(model,result,tolerance=1e-6):
    if result.get('x') is None:return None
    vector=result['x'];require(len(vector)==len(model['variables']),'Complete numeric vector');table=[]
    for indices in model['y']:
        row=[]
        for j in indices:
            x=vector[j];require(math.isfinite(x) and abs(x-round(x))<=tolerance,'Integral count proposal');n=round(x)
            require(0<=n<=model['upper'][j],'Count proposal bounds');row.append(n)
        table.append(row)
    return table


def verify_candidate(cell,certificate,model,table):
    assignment=quotient.lift(cell['words'],model['classes'],model['contents'],table)
    vector=encode(model,table);require(not violations(model,vector),'Exact candidate model constraints')
    check=physical.verify_assignment(cell,assignment)
    require(model_bins(model,vector)==quotient.evaluate(certificate['polynomials'],table)==check['after_bins'],'Model/quotient/physical bins agree')
    return dict(table=table,assignment=assignment,inventory_ids=cell['inventory_ids'],certificate=check)
