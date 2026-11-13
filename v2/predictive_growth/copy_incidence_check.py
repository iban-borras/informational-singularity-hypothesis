"""B6fq direct certificate identities, ordered moments and physical witnesses."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb, lcm, prod
import copy
from .content_context_pilot_check import literal_h, run_positions, text, oracle


def rebuild(root,bits,geometry,guard):
    case=dict(kind='literal_h',root=root,original=bits,geometry=geometry)
    observed_word,mapping=literal_h(case,bits,guard)
    source=text(root,bits);runs=run_positions(source);n=len(bits)
    weights=[sum(type(t)is int and t==o for t in root) for o in range(n)]
    strata=[dict(weight=w,origins=[o for o in range(n) if weights[o]==w],
                 zeros=sum(bits[o]==0 for o in range(n) if weights[o]==w)) for w in sorted(set(weights))]
    rows=[[int(o in s['origins']) for o in range(n)] for s in strata]
    rows += [[sum(root[p]==o for p in run) for o in range(n)] for run in runs]
    targets=[sum(v for o,v in enumerate(row) if bits[o]==0) for row in rows]
    supports=sorted({tuple(q['origins']) for q in mapping['outputs'] if q['constant'] and len(q['origins'])>1})
    return case,source,observed_word,mapping,runs,weights,strata,rows,targets,[list(s) for s in supports]


def c_value(supports,z):
    if not supports:return None
    total=Fraction()
    for s in supports:
        pairs=[(a,b) for i,a in enumerate(s) for b in s[i+1:]]
        total+=Fraction(sum(z[a]*z[b] for a,b in pairs),len(pairs))
    return total/len(supports)


def exact_A(strata,supports,coefficients,denominator,guard):
    size=prod(comb(len(s['origins']),s['zeros']) for s in strata)
    if not supports:return dict(status='no-support',size=size)
    pair_count=len(coefficients)*(len(coefficients)+1)//2
    if pair_count>2500000:return dict(status='unresolved-cost',size=size,edge_pairs=pair_count)
    group={o:i for i,s in enumerate(strata) for o in s['origins']}
    def key(origins):
        counts=[0]*len(strata)
        for o in set(origins):counts[group[o]]+=1
        return tuple(counts)
    def prob(counts):
        result=Fraction(1)
        for s,r in zip(strata,counts):
            for j in range(r):result*=Fraction(s['zeros']-j,len(s['origins'])-j)
        return result
    first=Counter();second=Counter();steps=0
    for a,b,v in coefficients:
        first[key((a,b))]+=v
        for c,d,w in coefficients:
            second[key((a,b,c,d))]+=v*w;steps+=1
            if steps%1024==0:guard()
    mean=sum((v*prob(k) for k,v in first.items()),Fraction())/denominator
    square=sum((v*prob(k) for k,v in second.items()),Fraction())/denominator**2
    variance=square-mean*mean;assert variance>=0
    return dict(status='mobile' if variance>0 else 'constant',size=size,edge_pairs=pair_count,
                mean=str(mean),second_moment=str(square),variance=str(variance))


def verify(root,bits,geometry,result,guard=lambda:None):
    case,source,out,mapping,runs,weights,strata,rows,targets,supports=rebuild(root,bits,geometry,guard)
    data=result['structure'];n=len(bits);original=[1-v for v in bits]
    assert data['source']==source and data['mapping']==mapping and data['weights']==weights
    assert data['runs']==[[r[0],r[-1]+1] for r in runs] and data['strata']==strata
    assert data['rows']==rows and data['targets']==targets and data['supports']==supports
    # Each recorded AND must name exactly one whole maximal input run.
    and_ids=[i for i,q in enumerate(mapping['outputs']) if q['kind']=='and']
    assert [p['output'] for p in data['profiles']]==and_ids
    positions=[i for i,t in enumerate(root) if type(t)is int]
    labels={p:i for i,p in enumerate(positions)}
    unique_root=[labels[p] if type(t)is int else t for p,t in enumerate(root)]
    unique_bits=[bits[root[p]] for p in positions]
    unique_case=dict(root=unique_root,original=unique_bits,geometry=geometry)
    unique_word,unique_map=literal_h(unique_case,unique_bits,guard)
    assert unique_word==out and len(unique_map['outputs'])==len(mapping['outputs'])
    for p in data['profiles']:
        r=runs[p['run']];ids=[root[i] for i in r];counts=Counter(ids)
        assert [positions[o] for o in unique_map['outputs'][p['output']]['origins']]==r
        assert p['span']==[r[0],r[-1]+1] and p['incidence']==[[o,counts[o]] for o in sorted(counts)]
        assert sorted(counts)==mapping['outputs'][p['output']]['origins']
        assert p['zeros']==sum(source[i]=='0' for i in r) and p['uniform']==(len(set(counts.values()))==1)
    coeff=defaultdict(Fraction)
    for s in supports:
        pairs=[(a,b) for i,a in enumerate(s) for b in s[i+1:]]
        for a,b in pairs:coeff[a,b]+=Fraction(1,len(pairs)*len(supports))
    denominator=lcm(*(v.denominator for v in coeff.values())) if coeff else 1
    edges=[[a,b,int(v*denominator)] for (a,b),v in sorted(coeff.items())]
    assert result['polynomial']==dict(denominator=denominator,edges=edges)
    observed=c_value(supports,original)
    assert result['original_C']==(None if observed is None else str(observed))
    assert result['A']==exact_A(strata,supports,edges,denominator,guard)
    fixed={}
    for action in result['forced_actions']:
        guard();r,o,value=action['row'],action['origin'],action['value']
        assert 0<=r<len(rows) and 0<=o<n and o not in fixed and value in (0,1)
        row=rows[r];a=row[o];assert a>0
        t=targets[r]-sum(row[j]*v for j,v in fixed.items());remaining=sum(v for j,v in enumerate(row) if j not in fixed)
        assert 0<=t<=remaining
        assert t<a if value==0 else t>remaining-a
        assert original[o]==value;fixed[o]=value
    assert result['fixed_origins']==[[o,v] for o,v in sorted(fixed.items())]
    augmented=[list(r) for r in rows];rhs=list(targets)
    for o,v in sorted(fixed.items()):augmented.append([int(i==o) for i in range(n)]);rhs.append(v)
    certificates=result['support_certificates'];assert len(certificates)==len(supports)
    for s,cert in zip(supports,certificates):
        if cert is None:continue
        guard();vector=[Fraction() for _ in range(n)];value=Fraction();seen=set()
        for r,v in cert['combination']:
            assert 0<=r<len(augmented) and r not in seen;seen.add(r);v=Fraction(v)
            vector=[x+v*y for x,y in zip(vector,augmented[r])];value+=v*rhs[r]
        assert vector==[int(o in s) for o in range(n)] and value==cert['zero_origins']
        assert type(cert['zero_origins'])is int and 0<=value<=len(s)
    b=result['B']
    if not supports:assert b==dict(status='no-support')
    elif b.get('method')=='linear-support-certificates':
        assert all(c is not None for c in certificates)
        value=sum((Fraction(comb(c['zero_origins'],2),comb(len(s),2)) for s,c in zip(supports,certificates)),Fraction())/len(supports)
        assert b==dict(status='constant',method='linear-support-certificates',value=str(value),size=None) and value==observed
    else:
        free=[o for o in range(n) if o not in fixed]
        assert any(c is None for c in certificates)
        if len(free)>14:assert b==dict(status='unresolved-cost',free_origins=len(free))
        else:
            accepted=0;values=set();witness=b['witness_zeros']
            sparse=[[(o,a) for o,a in enumerate(row) if a] for row in rows]
            for mask in range(1<<len(free)):
                guard();z=[fixed.get(o,0) for o in range(n)]
                for j,o in enumerate(free):z[o]=(mask>>j)&1
                if not all(sum(a*z[o] for o,a in row)==t for row,t in zip(sparse,targets)):continue
                accepted+=1;values.add(c_value(supports,z))
            assert accepted==b['size']>0 and b['free_origins']==len(free)
            assert b['values']==[str(v) for v in sorted(values)]
            assert b['status']==('mobile' if len(values)>1 else 'constant') and b['method']=='complete-small-cube'
            if len(values)>1:
                assert witness is not None and len(witness)==n and all(type(v)is int and v in (0,1) for v in witness)
                assert all(sum(a*witness[o] for o,a in row)==t for row,t in zip(sparse,targets))
                assert c_value(supports,witness)!=observed
                alternative,altmap=literal_h(case,[1-v for v in witness],guard);assert altmap==mapping
                for i,q in enumerate(mapping['outputs']):
                    if q['kind']=='and':assert all(bits[o] for o in q['origins'])==all(not witness[o] for o in q['origins'])
                assert alternative==text(mapping['skeleton'],[int(all(not witness[o] for o in q['origins'])) for q in mapping['outputs']])
            else:assert witness is None
    return dict(status='passed',origins=n,retained_ANDs=len(and_ids),distinct_supports=len(supports),
                A=result['A']['status'],B=b['status'],fixed_origins=len(fixed),
                span_certificates=sum(c is not None for c in certificates),source_boundary='saved exposed event-copy certificate')


def fixtures(study,guard):
    geometry=dict(outer=100,inner=64,overlap=1)
    cases=[(['(',0,1,')','(',2,3,')'],[0,1,0,1]),
           (['(',0,0,1,2,')','(',3,3,1,2,')'],[0,1,1,0]),
           (['(',0,1,2,')'],[0,1,1]),
           (['(',0,0,1,')'],[0,1]),
           (['(',0,')'],[0])]
    results=[]
    for root,bits in cases:
        r=study.analyse(root,bits,geometry,guard);verify(root,bits,geometry,r,guard)
        records,*_=oracle(dict(kind='literal_h',root=root,original=bits,geometry=geometry),guard)
        for label,records_f in [('A',records),('B',[x for x in records if x['in_B']])]:
            values={x['C'] for x in records_f}
            expected='no-support' if values=={None} else 'constant' if len(values)==1 else 'mobile'
            assert r[label]['status']==expected
        if r['A']['status']!='no-support':
            values=[Fraction(x['C']) for x in records];mean=sum(values,Fraction())/len(values)
            assert Fraction(r['A']['mean'])==mean and Fraction(r['A']['variance'])==sum((v-mean)**2 for v in values)/len(values)
        results.append(r)
    original_span=study.span_certificate
    try:
        study.span_certificate=lambda rows,targets,supports,guard: [None for _ in supports]
        fallback=study.analyse(*cases[0],geometry,guard)
    finally:
        study.span_certificate=original_span
    verify(*cases[0],geometry,fallback,guard)
    cube,*_=oracle(dict(kind='literal_h',root=cases[0][0],original=cases[0][1],geometry=geometry),guard)
    compatible=[r for r in cube if r['in_B']]
    assert fallback['B']['method']=='complete-small-cube' and fallback['B']['status']=='constant'
    assert fallback['B']['size']==len(compatible)==4 and fallback['B']['values']==sorted({r['C'] for r in compatible})
    rejected=[]
    for name,index in [('incidence',0),('moment',0),('forced_value',3),('linear_certificate',0),('witness',1)]:
        bad=copy.deepcopy(results[index])
        if name=='incidence':bad['structure']['rows'][0][0]+=1
        elif name=='moment':bad['A']['variance']='99'
        elif name=='forced_value':bad['forced_actions'][0]['value']=1-bad['forced_actions'][0]['value']
        elif name=='linear_certificate':bad['support_certificates'][0]['combination'][0][1]='99'
        else:bad['B']['witness_zeros']=[0]*len(cases[index][1])
        try:verify(*cases[index],geometry,bad,guard)
        except AssertionError:rejected.append(name)
        else:raise AssertionError('Corruption accepted: '+name)
    return dict(status='passed',cases=5,complete_cube_crosschecks=True,rejected_corruptions=rejected,
                A_statuses=[r['A']['status'] for r in results],B_statuses=[r['B']['status'] for r in results],
                forced_incomplete_span=dict(method=fallback['B']['method'],status=fallback['B']['status'],size=fallback['B']['size']))
