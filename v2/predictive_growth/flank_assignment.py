"""B6el fixed character-aligned flank agreement; no data-dependent selection."""
from fractions import Fraction


def copies_match(base, windows):
    return all(w['text']==base[w['origin']] for w in windows)


def score(words, assignment, neighborhoods, width=85):
    assert len(assignment)==len(neighborhoods)
    rows=[]
    for i,(value,text) in enumerate(zip(assignment,neighborhoods)):
        core=words[value][1:-1]
        assert len(core)==width and set(core)<=set('01')
        assert len(text)==3*width+2 and set(text)<=set('01()')
        for side,flank in (('left',text[:width]),('right',text[-width:])):
            edges=[j for j,c in enumerate(flank) if c in '01']
            rows.append(dict(origin=i,side=side,positions=edges,
                matches=sum(core[j]==flank[j] for j in edges),edges=len(edges)))
    matches=sum(r['matches'] for r in rows);edges=sum(r['edges'] for r in rows)
    assert edges>0
    f=Fraction(matches,edges)
    return dict(assignment=assignment,rows=rows,matches=matches,edges=edges,
        fraction=[f.numerator,f.denominator],physical_matches=2*matches,physical_edges=2*edges)


def fixtures():
    w=['(01)','(10)'];ns=['01(01)01','10(10)10']
    a=score(w,[0,1],ns,2);b=score(w,[1,0],ns,2)
    assert a['fraction']==[1,1] and b['fraction']==[0,1]
    blind=['00(01)00','00(10)00']
    assert score(w,[0,1],blind,2)['fraction']==score(w,[1,0],blind,2)['fraction']
    masked=score(w,[0],['(1(01)0)'],2)
    assert masked['edges']==2 and masked['matches']==2
    tr=str.maketrans('01','10')
    assert score([s.translate(tr) for s in w],[0,1],[s.translate(tr) for s in ns],2)==a
    assert a['physical_matches']==2*a['matches'] and a['physical_edges']==2*a['edges']
    assert copies_match(ns,[dict(origin=0,text=ns[0]),dict(origin=1,text=ns[1])])
    assert not copies_match(ns,[dict(origin=0,text=ns[1])])
    return dict(status='passed',fixtures=6)
