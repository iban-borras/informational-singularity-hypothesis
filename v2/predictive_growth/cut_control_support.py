"""B6en finite full-leaf support and exact two-copy origin mapping."""
from itertools import combinations


def leaves(text,start):
    out=[]
    for i,c in enumerate(text):
        if c!='(':continue
        j=i+1
        while j<len(text) and text[j] in '01':j+=1
        if j>i+1 and j<len(text) and text[j]==')':
            out.append(dict(start=start+i,stop=start+j+1,word=text[i:j+1]))
    return out


def partials(a,z,chunks):
    return [dict(chunk=c['id'],start=c['start'],stop=c['stop'],missing_opening=c['start']>a,missing_closing=c['stop']<z) for c in chunks
        if max(a+1,c['start'])<min(z-1,c['stop']) and not (c['start']<=a and z<=c['stop'])]


def origins(physical,n):
    bank={};outside=[]
    for p in physical:
        a,z=p['start'],p['stop'];offset=next((o for o in (0,n+2) if o<=a<z<=o+n),None)
        if offset is None:outside.append(p);continue
        key=a-offset,z-offset
        if key not in bank:bank[key]=dict(origin=list(key),word=p['word'],observed_sites=[],target=False)
        assert bank[key]['word']==p['word'],'Contradictory copy contents'
        bank[key]['observed_sites'].append(p);bank[key]['target']|=bool(p['partial_images'])
    rows=[bank[k] for k in sorted(bank)]
    assert all(a['origin'][1]<=b['origin'][0] for a,b in zip(rows,rows[1:])),'Overlapping origin leaves'
    return rows,outside


def pairs(rows,guard=lambda:None):
    assert len(rows)<=8192,'Origin cap'
    out=[];attempts=0
    for i,j in combinations(range(len(rows)),2):
        attempts+=1
        if attempts%256==0:guard()
        assert attempts<=2000000,'Pair attempt cap'
        a,b=rows[i],rows[j];x,y=a['word'],b['word']
        if (a['target'] or b['target']) and x!=y and len(x)==len(y) and x.count('1')==y.count('1'):
            out.append([i,j]);assert len(out)<=100000,'Candidate cap'
    return out,attempts


def fixtures():
    assert leaves('10)(01)(1)(',100)==[dict(start=103,stop=107,word='(01)'),dict(start=107,stop=110,word='(1)')]
    chunks=[dict(id=0,start=0,stop=10),dict(id=1,start=8,stop=20)]
    assert not partials(2,5,chunks) and len(partials(8,12,chunks))==1
    def p(a,w,target=False):return dict(start=a,stop=a+len(w),word=w,partial_images=[{}] if target else [])
    rows,_=origins([p(1,'(01)',True),p(10,'(01)')],30);assert pairs(rows)[0]==[]
    rows,_=origins([p(1,'(01)',True),p(10,'(10)')],30);assert pairs(rows)[0]==[[0,1]]
    rows,_=origins([p(1,'(01)',True),p(33,'(01)')],30);assert len(rows)==1
    try:origins([p(1,'(01)'),p(33,'(10)')],30)
    except AssertionError:pass
    else:raise AssertionError('Copy conflict accepted')
    return dict(status='passed',fixtures=6)
