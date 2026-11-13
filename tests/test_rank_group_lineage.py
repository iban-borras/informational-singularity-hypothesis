from bisect import bisect_left,bisect_right
from itertools import product
import random
import re

import pytest

from v2.predictive_growth import rank_group_lineage as p
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.grammar_module_bank import word


def literal_prune(text, offset=0):
    atoms=[];cursor=0
    for m in re.finditer(r'\(([01]+)\)',text):
        atoms.extend((c,i+offset,i+offset+1,False) for i,c in enumerate(text[cursor:m.start()],cursor))
        atoms.append((str(int('0' not in m[1])),offset+m.start(),offset+m.end(),True));cursor=m.end()
    atoms.extend((c,i+offset,i+offset+1,False) for i,c in enumerate(text[cursor:],cursor))
    return atoms


def literal_h(text, geometry):
    outer,inner,overlap=geometry;pos=0;rows=[];output=[];chunk=0
    while pos<len(text):
        end=min(pos+outer,len(text));cut=end
        if end-pos==outer:
            depth=0;last=0
            for i,c in enumerate(text[pos:end],1):
                depth+=(c=='(')-(c==')')
                if depth==0:last=i
            cut=pos+(last or outer)
        local=pos;ordinal=0
        while local<cut:
            stop=min(local+inner,cut);atoms=literal_prune(text[local:stop],local)
            drop=overlap if ordinal and len(atoms)>overlap else 0
            for i,atom in enumerate(atoms):
                retained=i>=drop
                rows.append(dict(chunk=chunk,q=i,atom=atom,retained=retained,output=len(output) if retained else None))
                if retained:output.append(atom[0])
            local=stop-overlap if stop<cut else stop;ordinal+=1;chunk+=1
        pos=cut
    return ''.join(output),rows


def test_exhaustive_P_boundaries_and_brackets():
    for n in range(7):
        for letters in product('01()',repeat=n):
            text=''.join(letters);rope=Rope();root=rope.text(text)
            atoms=literal_prune(text);edges=[0]+[a[2] for a in atoms]
            assert [p.boundary(rope,root,q) for q in range(len(atoms)+1)]==edges
            for i in range(n+1):
                assert p.bracket(rope,root,i)==(bisect_right(edges,i)-1,bisect_left(edges,i))


def check_h(text,geometry,rng):
    rope=Rope();root=rope.text(text);g=word(text)
    plan=p.cuts.schedule(g,g.root,geometry)
    out,report=p.hybrid(rope,root,geometry,plan)
    expected,atoms=literal_h(text,geometry)
    assert rope.expand(out)==expected
    queries={(0,len(text))}
    queries.update(tuple(sorted(rng.sample(range(len(text)+1),2))) for _ in range(8))
    for start,stop in queries:
        rows=p.forward(rope,root,report,start,stop)
        chosen=[x for x in atoms if x['atom'][1]<stop and start<x['atom'][2]]
        actual=[]
        for r in rows:
            actual.extend((r['chunk'],q,r['retained'],r['kind']) for q in range(*r['pretrim']))
        assert actual==[(x['chunk'],x['q'],x['retained'],'inside' if start<=x['atom'][1] and x['atom'][2]<=stop else 'mixed') for x in chosen]
        for r in rows:
            ref=[x for x in chosen if x['chunk']==r['chunk'] and r['pretrim'][0]<=x['q']<r['pretrim'][1]]
            assert r['whole_parent_support']==[ref[0]['atom'][1],ref[-1]['atom'][2]]
            assert r['query_copied_chars']==sum(min(stop,x['atom'][2])-max(start,x['atom'][1]) for x in ref if not x['atom'][3])
            assert r['query_collapsed_chars']==sum(min(stop,x['atom'][2])-max(start,x['atom'][1]) for x in ref if x['atom'][3])
        survival=p.survival(rope,root,start,stop,rows)
        retained={i for x in chosen if x['retained'] for i in range(max(start,x['atom'][1]),min(stop,x['atom'][2]))}
        assert survival['unique_retained_origin_counts']['chars']==len(retained)
        assert survival['unique_lost_origin_counts']['chars']==stop-start-len(retained)
    retained=[x for x in atoms if x['retained']]
    if expected:
        for _ in range(8):
            start,stop=sorted(rng.sample(range(len(expected)+1),2))
            rows=p.backward(rope,root,report,start,stop)
            for r in rows:
                ref=retained[r['target'][0]:r['target'][1]]
                assert r['source']==[ref[0]['atom'][1],ref[-1]['atom'][2]]
        for i,c in enumerate(expected):
            if c in '()':
                assert p.inverse_endpoint(rope,root,report,i,c)['source']==retained[i]['atom'][1]
    for i,c in enumerate(text):
        if c not in '()':continue
        got=p.forward_endpoint(rope,root,report,i,c)
        ref=[x for x in atoms if x['atom'][1]<=i<x['atom'][2]]
        assert [(r['chunk'],r['output'],r['status']) for r in got]==[
            (x['chunk'],x['output'],('collapsed' if x['atom'][3] else 'copied')+('-retained' if x['retained'] else '-trimmed')) for x in ref]


def test_H_tags_arbitrary_syntax_overlap_trim_and_mixed_supports():
    rng=random.Random(61104)
    texts=['(000000000)','01(()1)(00)1)','('*12+'01'+')'*12,'(01)'*12,'()'*8,
           '((01)1)((1))','11111111111111111111',')((((1111']
    texts+=[''.join(rng.choice(['(01)','((1)0)','(()1)',')','(','01','11']) for _ in range(9)) for _ in range(60)]
    for text in texts:
        for geometry in ((23,7,2),(14,11,4)):
            check_h(text,geometry,rng)


def test_shared_huge_input_bounded_support_not_symbol_expansion():
    rope=Rope();bits=rope.literals['1']
    for _ in range(38):bits=rope.cat(bits,bits)
    root=rope.join([rope.literals['('],bits,rope.literals[')']])
    assert p.boundary(rope,root,1)==(1<<38)+2
    assert p.bracket(rope,root,100)==(0,1)
    q=p.support(rope,root,0,1)
    assert q['L']==1 and q['W']==1<<38 and q['copied_input_chars']==0


def test_reject_wrong_dispatch_and_invalid_coordinates():
    rope=Rope();root=rope.text('(01)')
    with pytest.raises(ValueError,match='domain'):p.boundary(rope,root,2)
    with pytest.raises(ValueError,match='domain'):p.bracket(rope,root,5)
    with pytest.raises(ValueError,match='plan'):p.hybrid(rope,root,(20,10,2),{})
    assert p.matched(rope,root,0,4)['matched']
    assert not p.matched(rope,root,0,3)['matched']


def test_full_producer_two_transitions_and_word_oracle(tmp_path):
    import json
    import hsi_v2_b_rank_group_lineage as runner
    texts=['((((01))))','(((0)))','((0))'];frames=[];offset=0
    for number,text in zip((2,3,4),texts):
        frames.append(dict(stage=f'frame_{number}',historical_H_power=number,start=offset,
                           stop=offset+len(text),chars=len(text)))
        offset+=len(text)
    g=word(''.join(texts));b=runner.Budget(tmp_path)
    result=runner.investigate(b,g,frames,[0,len(texts[1])],[],(1000,100,2))
    assert result['ancestor_pair']['rank']==4
    assert [r['rank'] for r in result['descendant_pairs']]==[2]
    assert result['survival']['unique_lost_origin_counts']['chars']==0
    assert result['survival']['occurrence_accounting']['retained']==dict(query_copied_chars=4,query_collapsed_chars=3,output_chars=5,mixed_output_chars=0)
    assert result['additional_global_P_calls']==8
    assert json.loads((tmp_path/'certificate.json').read_text())['ancestor_pair']['rank']==4
    rope=Rope();wrong=rope.text('1')
    with pytest.raises(ValueError):runner.exact_word(b,g,g.root,rope,wrong)
