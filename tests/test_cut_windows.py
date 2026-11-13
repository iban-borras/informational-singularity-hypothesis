from copy import deepcopy
from itertools import product
import json

import pytest

from v2.predictive_growth import cut_windows as core, ordered_provenance_oracle as literal
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.copy_reactivation import PrunedLengths
from v2.predictive_growth import operation_state_graph as graph


def mapped(text,geometry,a=0,b=None):
    b=len(text) if b is None else b
    g=word(text);oracle=Source(g.encode(16<<20));lengths=PrunedLengths(oracle)
    output,schedule=literal.hybrid(literal.source(text,'x'),geometry,'H')
    window=dict(id='w',start=a,stop=b,text=text[a:b]);groups=[];chunks=[];block=-1;previous=None
    for i,(pos,end,stop,lo,hi,drop,out_a,out_b) in enumerate(schedule):
        if pos!=previous:block+=1;j=0;previous=pos
        chunk=dict(id=i,block=block,ordinal=j,start=lo,stop=hi);j+=1;chunks.append(chunk)
        if max(a,lo)>=min(b,hi):continue
        local=word(text[lo:hi]);pruned=local.prune(local.root);n=local.summaries[pruned].chars
        rows=core.produce(g,local,window,chunk,pruned,drop)
        core.verify(oracle,lengths,window,chunk,rows,n,drop,geometry[2]);groups.extend(rows)
    return window,groups,output,schedule,(g,oracle,lengths,chunks)


def check(text,geometry,a=0,b=None):
    window,groups,output,schedule,_=mapped(text,geometry,a,b)
    result=core.compare(window,groups)
    tokens=core.evaluate(window,groups,window['text'])['output_tokens']
    expected={}
    for i,row in enumerate(schedule):
        for offset,token in enumerate(output[row[6]:row[7]]):
            if token['kind']=='copied':
                hit=token['symbol'] in '01' and window['start']<=token['char']<window['stop']
            else:
                hit=any(p['symbol'] in '01' and window['start']<=p['char']<window['stop'] for p in token['parents'])
            if hit:expected[i,offset]=token['symbol']
    assert tokens==expected
    out=''.join(t['symbol'] for t in output)
    sensitive=[]
    for p in range(window['start'],window['stop']):
        if text[p] not in '01':continue
        changed=text[:p]+str(1-int(text[p]))+text[p+1:]
        y,_=literal.hybrid(literal.source(changed,'x'),geometry,'H')
        if ''.join(t['symbol'] for t in y)!=out:sensitive.append(p-window['start'])
    assert result['reference']['sensitive_offsets']==sensitive
    r=result['reference']
    assert r['retained_copy_bits']+r['retained_AND_only_bits']+r['no_retained_image_bits']==r['bits']
    for control in result['controls']:
        changed=text[:window['start']]+control['text']+text[window['stop']:]
        y,_=literal.hybrid(literal.source(changed,'x'),geometry,'H')
        assert len(y)==len(output)
        assert sum(u['symbol']!=v['symbol'] for u,v in zip(output,y))==control['changed_output_tokens']
        # A second full literal perturbation checks sensitivity at the control, not only at the source.
        expected_sensitive=[]
        for p in range(window['start'],window['stop']):
            if changed[p] not in '01':continue
            flip=changed[:p]+str(1-int(changed[p]))+changed[p+1:]
            z,_=literal.hybrid(literal.source(flip,'x'),geometry,'H')
            if [t['symbol'] for t in z]!=[t['symbol'] for t in y]:expected_sensitive.append(p-window['start'])
        assert control['sensitive_offsets']==expected_sensitive
    return result


@pytest.mark.parametrize('geometry',[(9,5,1),(4,3,2),(5,2,1)])
def test_all_small_words_against_literal_H(geometry):
    for n in range(1,5):
        for chars in product('01()',repeat=n):check(''.join(chars),geometry)


@pytest.mark.parametrize('text,a,b',[('((00101))011(11)000',3,15),('(111111111)',4,6),
    ('(101111)',2,5),('0(01)1(000)01',1,11),('((0))(()1)0101',2,10)])
def test_partial_window_outside_zeros_and_orphan_masks(text,a,b):
    for geometry in [(20,10,3),(7,5,4),(30,20,1)]:check(text,geometry,a,b)


def test_fixed_selector_no_content_dependence():
    schedule=dict(geometry=[30,10,2],input_chars=80,outer=[[0,30,30,0],[30,60,60,0],[60,80,80,None]],inner=[])
    for start,_,end,_ in schedule['outer']:
        a=start
        while a<end:
            b=min(a+10,end);schedule['inner'].append([a,b]);a=b-2 if b<end else b
    chosen=core.select(schedule,samples=3,half=1)
    assert chosen==core.select(deepcopy(schedule),samples=3,half=1)
    assert all(w['stop']-w['start']==2 for w in chosen['windows'])
    assert any('outer-0' in w['labels'] for w in chosen['windows'])
    bad=deepcopy(schedule);bad['inner'].pop()
    with pytest.raises(ValueError,match='enumeration'):core.select(bad,samples=3,half=1)


def test_corruption_and_exact_range_counts():
    window,groups,out,schedule,(_,source,lengths,chunks)=mapped('0(001)11101',(20,7,2))
    for c in chunks:
        rows=[r for r in groups if r['chunk']==c['id']]
        if not rows:continue
        n=lengths.length(c['start'],c['stop']);drop=2 if c['ordinal'] and n>2 else 0
        for field in ['pre_offset','drop','kept_from']:
            bad=deepcopy(rows);bad[0][field]+=1
            with pytest.raises(ValueError,match='map differs'):core.verify(source,lengths,window,c,bad,n,drop,2)
    assert core.oracle_counts(source,lengths.nav,2,5)==(3,1)


def test_homogeneous_and_empty_controls_retained():
    for text in ['(111)','000','((()))','1(0)11']:
        controls=core.controls(text)
        assert len(controls)==(8 if any(c in '01' for c in text) else 0)
        for c in controls:
            assert len(c['text'])==len(text) and c['text'].count('1')==text.count('1')
    assert all(r['text']=='(111)' for r in core.controls('(111)'))


def test_dispatch_separate_navigation():
    import hsi_v2_b_cut_windows as runner
    for text in ['((00101))011(11)000','(()((101','1111111111111111']:
        g=word(text);source=Source(g.encode(16<<20));lengths=PrunedLengths(source)
        _,raw=literal.hybrid(literal.source(text,'x'),(7,4,1),'H')
        rows=[]
        for pos,end,stop,*_ in raw:
            if rows and rows[-1][0]==pos:continue
            last=g.last_depth(g.sub(g.root,pos,end)) if end-pos==7 else None
            rows.append([pos,end,stop,last])
        runner.dispatch(g,lengths,dict(geometry=[7,4,1],input_chars=len(text),outer=rows),lambda:None)
