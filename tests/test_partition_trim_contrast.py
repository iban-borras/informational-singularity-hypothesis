from copy import deepcopy
from itertools import product

import pytest

from v2.predictive_growth import partition_trim_contrast as core, cut_windows as maps
from v2.predictive_growth import ordered_provenance_oracle as literal
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.copy_reactivation import PrunedLengths


def reference(text,R,M,O,T):
    """Literal dispatch/prune with independent input overlap and output trim."""
    tokens=literal.source(text,'x');out=[];schedule=[];outer=[];pos=0
    while pos<len(text):
        end=min(pos+R,len(text));stop=end;last=None
        if end-pos==R:
            depth=last=0
            for j,c in enumerate(text[pos:end],1):
                depth+=(c=='(')-(c==')')
                if not depth:last=j
            stop=pos+(last or R)
        outer.append([pos,end,stop,last]);a=pos;j=0
        while a<stop:
            z=min(a+M,stop);pruned=literal.prune(tokens[a:z],'P')
            drop=T if j and len(pruned)>T else 0
            chunk=dict(id=len(schedule),block=len(outer)-1,ordinal=j,start=a,stop=z)
            schedule.append((chunk,len(out),len(out)+len(pruned)-drop))
            out.extend(pruned[drop:]);a=z-O if z<stop else z;j+=1
        pos=stop
    return out,schedule,outer


def check(text,R,M,O,T,a=0,b=None):
    b=len(text) if b is None else b;w=dict(id='w',start=a,stop=b,text=text[a:b])
    output,schedule,outer=reference(text,R,M,O,T)
    assert core.chunks(outer,M,O)==[c for c,_,_ in schedule]
    g=word(text);source=Source(g.encode(16<<20));lengths=PrunedLengths(source);rows=[];expected={}
    for chunk,lo,hi in schedule:
        if not core.intersects(w,chunk):continue
        local=word(text[chunk['start']:chunk['stop']]);p=local.prune(local.root);n=local.summaries[p].chars
        original=maps.produce(g,local,w,chunk,p,0)
        changed=core.retrim(original,chunk,n,T)
        maps.verify(source,lengths,w,chunk,changed,n,T if chunk['ordinal'] and n>T else 0,T)
        rows.extend(changed)
        for offset,t in enumerate(output[lo:hi]):
            parents=[t] if t['kind']=='copied' else t['parents']
            if any(p['symbol'] in '01' and a<=p['char']<b for p in parents):expected[chunk['id'],offset]=t['symbol']
    assert maps.evaluate(w,rows,w['text'])['output_tokens']==expected
    result=core.compare(w,rows);original=''.join(t['symbol'] for t in output)
    for control in [dict(text=w['text'],**result['reference'])]+result['controls']:
        changed=text[:a]+control['text']+text[b:]
        out,_,_=reference(changed,R,M,O,T);out=''.join(t['symbol'] for t in out)
        if 'label' in control:
            assert sum(x!=y for x,y in zip(out,original))==control['changed_output_tokens']
            assert len(out)==len(original)
        sensitive=[]
        for i in range(a,b):
            if changed[i] not in '01':continue
            flipped=changed[:i]+str(1-int(changed[i]))+changed[i+1:]
            trial,_,_=reference(flipped,R,M,O,T)
            if ''.join(t['symbol'] for t in trial)!=out:sensitive.append(i-a)
        assert sensitive==control['sensitive_offsets']
    return result


@pytest.mark.parametrize('geometry',[(9,3,1),(4,3,2),(5,2,1)])
def test_exhaustive_factorial_against_literal(geometry):
    R,M,O=geometry
    for n in range(1,5):
        for chars in product('01()',repeat=n):
            text=''.join(chars)
            for m in (M,M+1):
                trimmed=check(text,R,m,O,O);untrimmed=check(text,R,m,O,0)
                core.trim_invariants(trimmed,untrimmed)


@pytest.mark.parametrize('text,a,b',[('((00101))011(11)000',3,15),('(111111111)',4,6),
    ('(101111)',2,5),('0(01)1(000)01',1,11),('((0))(()1)0101',2,10)])
def test_partial_windows_and_longer_shift(text,a,b):
    for R,M,O in [(20,10,3),(7,5,4),(30,20,1)]:
        for m in (M,M+3):
            left=check(text,R,m,O,O,a,b);right=check(text,R,m,O,0,a,b)
            core.trim_invariants(left,right)


def test_original_literal_and_transition_binding():
    for text in ['0(001)11101','((00101))011(11)000','(()((101','1111111111111111']:
        output,schedule,_=reference(text,7,4,1,1)
        old,old_schedule=literal.hybrid(literal.source(text,'x'),(7,4,1),'H')
        assert [t['symbol'] for t in output]==[t['symbol'] for t in old]
        assert [[c['start'],c['stop']] for c,_,_ in schedule]==[r[3:5] for r in old_schedule]
    left=check('0(001)11101',20,7,2,2);right=check('0(001)11101',20,7,2,0)
    c=core.contrast(left,right)
    assert sum(c['transitions'].values())==left['reference']['bits']
    assert not c['sensitivity_lost']


def test_trim_invariants_reject_corruption():
    left=check('0(001)11101',20,7,2,2);right=check('0(001)11101',20,7,2,0)
    for mode in ('lost','sensitivity','response','identity'):
        bad=deepcopy(right)
        if mode=='lost':bad['reference']['no_retained_image_bits']=1
        if mode=='sensitivity':bad['reference']['sensitive_offsets']=[]
        if mode=='response':bad['controls'][0]['changed_output_tokens']=-1
        if mode=='identity':bad['controls'][0]['text']='bad'
        with pytest.raises(ValueError):core.trim_invariants(left,bad)
