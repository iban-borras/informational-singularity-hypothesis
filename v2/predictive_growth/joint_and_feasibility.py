"""B6et finite coherent assignment domains and conjunctive support checks."""
from itertools import product
from collections import Counter


def margins(case, assignment):
    result=Counter(('origins',c) for c in assignment)
    result.update((o['stratum'],assignment[o['origin']]) for o in case['occurrences'])
    return result


def coherent(case, words, assignment):
    return all(words[i]==case['contents'][assignment[o['origin']]] for i,o in enumerate(case['occurrences']))


def evaluate(case):
    contents=case['contents'];original=tuple(case['original']);n=len(original)
    assert 0<n<=4 and len(contents)==len(set(contents))==2
    assert all(w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and '0' in w for w in contents)
    assert len({(len(w),w.count('1')) for w in contents})==1
    assert all(0<=o['origin']<n and o['stratum']!='origins' for o in case['occurrences'])
    assert len({(o['origin'],o['copy']) for o in case['occurrences']})==len(case['occurrences'])
    assert set(o['origin'] for o in case['occurrences'])==set(range(n))
    assert len(case['allowed'])==n and all(c in case['allowed'][i] for i,c in enumerate(original))
    assert all(set(a)<=set(range(len(contents))) for a in case['allowed'])
    assert len(case['output_weights'])==len(case['outputs']) and all(type(w) is int and w>=0 for w in case['output_weights'])
    assert all(type(o) is int and type(k) is int and 0<=o<n and 0<=k<len(contents[0])-2 for q in case['outputs'] for o,k in q['tokens'])
    target=margins(case,original);rows=[]
    for a in product(range(len(contents)),repeat=n):
        if not all(c in case['allowed'][i] for i,c in enumerate(a)) or margins(case,a)!=target:continue
        physical=[contents[a[o['origin']]] for o in case['occurrences']]
        assert coherent(case,physical,a)
        values=[];zero_counts=[]
        for q in case['outputs']:
            assert q['constant'] in (0,1)
            terms=[int(contents[a[o]][k+1]) for o,k in q['tokens']]
            zeros=1-q['constant']+sum(1-x for x in terms)
            value=int(zeros==0)
            distinct={tuple(t) for t in q['tokens']}
            assert value==int(q['constant']==1 and all(contents[a[o]][k+1]=='1' for o,k in distinct))
            values.append(value);zero_counts.append(zeros)
        rows.append(dict(assignment=list(a),outputs=values,zeros=zero_counts,total=sum(w*v for w,v in zip(case['output_weights'],values))))
    assert rows and any(tuple(x['assignment'])==original for x in rows)
    certificates=[]
    for i,q in enumerate(case['outputs']):
        restrictions={o:[c for c in case['allowed'][o] if all(contents[c][k+1]=='1' for oo,k in q['tokens'] if oo==o)] for o in range(n)}
        activators=[r['assignment'] for r in rows if q['constant']==1 and all(r['assignment'][o] in restrictions[o] for o in range(n))]
        assert activators==[r['assignment'] for r in rows if r['outputs'][i]]
        fixed_zero=q['constant']==0 or any(all(contents[r['assignment'][o]][k+1]=='0' for r in rows) for o,k in q['tokens'])
        zs=[r['zeros'][i] for r in rows];values=sorted(set(r['outputs'][i] for r in rows))
        certificates.append(dict(output=i,distinct_tokens=[list(t) for t in sorted(set(map(tuple,q['tokens'])))],
            allowed_for_activation={str(o):v for o,v in restrictions.items()},activating_assignments=activators,
            min_zeros=min(zs),max_zeros=max(zs),values=values,fixed_zero=fixed_zero,
            status='mobile' if len(values)>1 else 'fixed-one' if values==[1] else 'fixed-zero'))
    return dict(assignments=rows,domain_size=len(rows),certificates=certificates,total_values=sorted(set(r['total'] for r in rows)))


def fixtures():
    case=dict(contents=['(01)','(10)'],original=[0,1],allowed=[[0,1],[0,1]],occurrences=[dict(origin=o,copy=c,stratum=f'copy{c}') for o in range(2) for c in range(2)],outputs=[dict(constant=1,tokens=[[0,0],[1,0]])],output_weights=[1])
    r=evaluate(case);assert r['domain_size']==2 and r['certificates'][0]['values']==[0] and not r['certificates'][0]['fixed_zero']
    words=[case['contents'][case['original'][x['origin']]] for x in case['occurrences']]
    assert coherent(case,words,case['original']);words[1],words[3]=words[3],words[1]
    assert not coherent(case,words,case['original'])
    one=dict(case,outputs=[dict(constant=1,tokens=[[0,0],[0,1]])])
    assert evaluate(one)['certificates'][0]['values']==[0]
    return dict(status='passed',fixtures=4,scope='two-origin development only')
