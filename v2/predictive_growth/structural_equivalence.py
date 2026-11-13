"""B6cn: exact same-path/equal-neighbour classes and quotient bin identities."""
from collections import Counter,defaultdict
from itertools import combinations
from math import factorial,prod
from . import assignment_control_feasibility as source

require,Limit,support=source.require,source.Limit,source.support


def partition(cell):
    rows=cell['rows'];N=len(rows);require(N<=256,'Bounded full pool')
    adjacency=[[j for j in range(N) if cell['reach'][i]!=cell['reach'][j] and support.disjoint(rows[i],rows[j])] for i in range(N)]
    groups=defaultdict(list)
    for i in cell['donors']:groups[(cell['paths'][i],tuple(adjacency[i]))].append(i)
    return sorted(groups.values(),key=lambda g:g[0]),adjacency


def project(words,classes,contents):return [[sum(words[i]==c for i in g) for c in contents] for g in classes]


def lift(original,classes,contents,table):
    require(len(table)==len(classes) and all(len(row)==len(contents) for row in table),'Full class table')
    result=original[:]
    for g,counts in zip(classes,table):
        require(all(isinstance(n,int) and n>=0 for n in counts) and sum(counts)==len(g),'Integral class capacity')
        values=[c for c,n in zip(contents,counts) for _ in range(n)]
        for i,w in zip(g,values):result[i]=w
    slots=[i for g in classes for i in g];require(Counter(result[i] for i in slots)==Counter(original[i] for i in slots),'Fixed global content inventory')
    return result


def evaluate(polynomials,table):
    result=[]
    for pair in polynomials:
        result.append([p['constant']+sum(n*table[g][c] for g,c,n in p['linear'])+
            sum(n*table[g][c]*table[h][d] for g,c,h,d,n in p['quadratic']) for p in pair])
    return result


def polynomials(cell,classes,adjacency,contents,guard=lambda:None):
    donor_group={i:g for g,members in enumerate(classes) for i in members};nodes=[(members[0],g) for g,members in enumerate(classes)]
    nodes.extend((i,None) for i in range(len(cell['rows'])) if i not in donor_group);result=[]
    def factor(slot,g,w):return ('var',(g,contents.index(w))) if g is not None and w in contents else ('const',0 if g is not None else int(cell['words'][slot]==w))
    for ws,ps in cell['signatures']:
        const=[0,0];linear=[Counter(),Counter()];quadratic=[Counter(),Counter()]
        for (u,g),(v,h) in combinations(nodes,2):
            if v not in adjacency[u] or tuple(sorted((cell['paths'][u],cell['paths'][v])))!=ps:continue
            for a,b in (ws,tuple(reversed(ws))):
                sign=int((cell['weights'][a]-cell['weights'][b])*(cell['reach'][u]-cell['reach'][v])>0);x,y=factor(u,g,a),factor(v,h,b)
                if ('const',0) in (x,y):continue
                if x[0]==y[0]=='const':const[sign]+=1
                elif x[0]=='const':linear[sign][y[1]]+=1
                elif y[0]=='const':linear[sign][x[1]]+=1
                else:
                    left,right=sorted((x[1],y[1]));quadratic[sign][(*left,*right)]+=1
        result.append([dict(constant=const[k],linear=[[*key,n] for key,n in sorted(linear[k].items())],quadratic=[[*key,n] for key,n in sorted(quadratic[k].items())]) for k in (0,1)]);guard()
    return result


def build(cell,guard=lambda:None):
    for u,v in combinations(cell['donors'],2):require(cell['rows'][u]['source']['stop']<=cell['rows'][v]['source']['start'],'Disjoint donor targets')
    classes,adjacency=partition(cell);contents=sorted({cell['words'][i] for i in cell['donors']});table=project(cell['words'],classes,contents)
    polys=polynomials(cell,classes,adjacency,contents,guard);bins=evaluate(polys,table);require(bins==cell['expected'],'Quotient original bins')
    canonical=lift(cell['words'],classes,contents,table);sizes=list(map(len,classes));n=len(cell['donors']);multiplicity=Counter(cell['words'][i] for i in cell['donors'])
    records=[dict(members=g,ids=[cell['rows'][i]['id'] for i in g],path=[list(x) for x in cell['paths'][g[0]]],content_counts=counts) for g,counts in zip(classes,table)]
    return dict(row_ids=[r['id'] for r in cell['rows']],donors=cell['donors'],adjacency=adjacency,contents=contents,classes=records,original_table=table,canonical_assignment=canonical,
        polynomials=polys,original_bins=bins,metrics=dict(pool_groups=len(cell['rows']),donor_groups=n,classes=len(classes),class_sizes=sizes,contents=len(contents),
            physical_assignment_entries=n*len(contents),class_count_entries=len(classes)*len(contents),permutation_group_order=prod(factorial(x) for x in sizes),
            original_orbit_size=prod(factorial(len(g))//prod(factorial(x) for x in counts) for g,counts in zip(classes,table)),
            all_physical_content_assignments=factorial(n)//prod(factorial(x) for x in multiplicity.values())),
        solver_executed=False,all_orbits_counted=False,source_global_word_materialized=False)


def verify(cell,result,guard=lambda:None,entry_limit=1000000):
    """Raw-coordinate equivalence test; coefficients from all physical pairs."""
    rows=cell['rows'];N=len(rows);D=cell['donors'];require(N*N<=entry_limit,'Adjacency verification ceiling')
    require(all(rows[i]['id'] in cell['certified'] for i in D),'All permutable slots certified')
    paths=[tuple((t['child']['rank'],t['parent']['rank'],t['other_max_rank'],t['unique']) for t in r['context']['path']) for r in rows]
    R=[len(p)-1 for p in paths];require(R==cell['reach'],'Path/reach identity');E=[]
    for i,a in enumerate(rows):
        row=[];x=a['context']['stop_parent']
        for j,b in enumerate(rows):
            y=b['context']['stop_parent'];row.append(R[i]!=R[j] and max(x['start'],y['start'])>=min(x['stop'],y['stop']))
        E.append(row)
    require(result['row_ids']==[r['id'] for r in rows] and result['donors']==D,'Exact fixed domains')
    require(result['adjacency']==[[j for j in range(N) if E[i][j]] for i in range(N)],'All physical adjacencies')
    classes=[g['members'] for g in result['classes']];flat=[i for g in classes for i in g]
    require(all(g and g==sorted(g) for g in classes) and sorted(flat)==D and len(flat)==len(set(flat)) and classes==sorted(classes,key=lambda g:g[0]),'Complete ordered partition')
    location={i:g for g,members in enumerate(classes) for i in members};checks=0
    for u,v in combinations(D,2):
        equivalent=paths[u]==paths[v] and all(E[u][z]==E[v][z] for z in range(N))
        require((location[u]==location[v])==equivalent,'Exact maximal same-row/path equivalence');checks+=1
    contents=sorted(set(rows[i]['word'] for i in D));require(result['contents']==contents,'Literal content types');table=[];canonical=[r['word'] for r in rows]
    for g,record in zip(classes,result['classes']):
        counts=[sum(rows[i]['word']==w for i in g) for w in contents];table.append(counts)
        require(record==dict(members=g,ids=[rows[i]['id'] for i in g],path=[list(x) for x in paths[g[0]]],content_counts=counts),'Class metadata')
        ordered=sorted(rows[i]['word'] for i in g)
        for i,w in zip(g,ordered):canonical[i]=w
        require(all(not E[u][v] for u,v in combinations(g,2)),'No informative internal class pairs')
    require(table==result['original_table'] and canonical==result['canonical_assignment'],'Original projection and canonical representative')
    for g,h in combinations(classes,2):require(all(E[u][v]==E[g[0]][h[0]] for u in g for v in h),'Uniform class cross-edges')
    weights=cell['weights'];expected_polys=[];physical_checks=0
    for words,sigpaths in cell['signatures']:
        const=[0,0];lin=[Counter(),Counter()];quad=[Counter(),Counter()]
        for u,v in combinations(range(N),2):
            physical_checks+=1
            if not E[u][v] or tuple(sorted((paths[u],paths[v])))!=sigpaths:continue
            for a,b in (words,tuple(reversed(words))):
                if (u not in location and rows[u]['word']!=a) or (v not in location and rows[v]['word']!=b):continue
                if (u in location and a not in contents) or (v in location and b not in contents):continue
                k=int((weights[a]<weights[b])==(R[u]<R[v]));slots=[]
                if u in location:slots.append((location[u],contents.index(a)))
                if v in location:slots.append((location[v],contents.index(b)))
                if not slots:const[k]+=1
                elif len(slots)==1:lin[k][slots[0]]+=1
                else:
                    slots.sort();quad[k][(*slots[0],*slots[1])]+=1
        pair=[]
        for k in (0,1):
            l=[];q=[]
            for (g,c),n in sorted(lin[k].items()):
                require(n%len(classes[g])==0,'Exact linear normalization');l.append([g,c,n//len(classes[g])])
            for (g,c,h,d),n in sorted(quad[k].items()):
                denominator=len(classes[g])*len(classes[h]);require(n%denominator==0,'Exact quadratic normalization');q.append([g,c,h,d,n//denominator])
            pair.append(dict(constant=const[k],linear=l,quadratic=q))
        expected_polys.append(pair);guard()
    require(result['polynomials']==expected_polys,'All quotient coefficients from physical pairs')
    def count(assignment):
        out=[[0,0] for _ in cell['signatures']]
        for u,v in combinations(range(N),2):
            if not E[u][v]:continue
            key=(tuple(sorted((assignment[u],assignment[v]))),tuple(sorted((paths[u],paths[v]))))
            if key in cell['signatures']:
                i=cell['signatures'].index(key);out[i][int((weights[assignment[u]]-weights[assignment[v]])*(R[u]-R[v])>0)]+=1
        return out
    before=count([r['word'] for r in rows]);after=count(canonical);require(before==after==cell['expected']==result['original_bins'],'Original and canonical physical bins')
    n=len(D);sizes=[len(g) for g in classes];mult=Counter(rows[i]['word'] for i in D)
    # Compute multinomial factors by sequential binomial placement, not factorial quotients.
    def multinomial(counts):
        from math import comb
        remaining=sum(counts);ways=1
        for x in counts:ways*=comb(remaining,x);remaining-=x
        return ways
    order=1
    for size in sizes:
        for x in range(2,size+1):order*=x
    orbit=1
    for counts in table:orbit*=multinomial(counts)
    metrics=dict(pool_groups=N,donor_groups=n,classes=len(classes),class_sizes=sizes,contents=len(contents),physical_assignment_entries=n*len(contents),class_count_entries=len(classes)*len(contents),permutation_group_order=order,original_orbit_size=orbit,all_physical_content_assignments=multinomial(list(mult.values())))
    require(result['metrics']==metrics,'Exact reduction/orbit quantities')
    require(result['solver_executed'] is False and result['all_orbits_counted'] is False and result['source_global_word_materialized'] is False,'Scope flags')
    return dict(verdict='verified-structural-equivalence-quotient',adjacency_entries_checked=N*N,donor_pairs_checked=checks,polynomials_checked=2*len(cell['signatures']),physical_coefficient_pairs_checked=physical_checks,
        canonical_bins_checked=2*len(cell['signatures']),producer_reused=False,metrics=metrics)
