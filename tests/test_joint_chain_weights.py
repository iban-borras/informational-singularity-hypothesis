from collections import Counter
import copy
from itertools import product
import random

import pytest

import hsi_v2_b_maximum_chains_readout as literal
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import joint_chain_weights as study


def payload(text): return engines.literal_graph(text).encode(128<<20)


def expected(text):
    profile, tree, census = literal.reconstruct(text)
    out = {}
    for path in census['paths']:
        for start in path['nodes']:
            n = tree[start]
            key = path['bottom_rank'],n['rank'],path['top_rank']-n['rank'],path['termination']
            v = out.setdefault(key,[0,0,0]); v[0]+=1; v[1]+=n['W']; v[2]+=n['Z']
    return study.cells(out)


def ck(ok,label): assert ok,label


def compare(text,raw=None):
    raw = payload(text) if raw is None else raw
    a = study.measure(raw); b = study.measure(raw,verify=True)
    assert a['cells']==b['cells']==expected(text)
    old = study.forest.measure(raw)
    study.bind(a['cells'],old,ck)
    return a['cells']


def test_exhaustive_5461_literal_fragments():
    for n in range(7):
        for text in product('01()',repeat=n): compare(''.join(text))


@pytest.mark.parametrize('text',['','(1)','('*32+'1'+')'*32,'((0)(1))','(()(0))',')((((0)1))(',
    '(((0)0)00)(((0)0)((0)0))(0)','(((0)0)0)(((0)0)((0)0)0)(0)'])
def test_empty_deep_tied_blocked_boundary_and_weight_cases(text): compare(text)


def test_equal_old_censuses_need_chain_bottom_to_separate_weights():
    a='(((0)0)00)(((0)0)((0)0))(0)'; b='(((0)0)0)(((0)0)((0)0)0)(0)'
    aa,bb=compare(a),compare(b)
    assert aa!=bb
    def coarse(rows):
        out={}
        for r in rows:
            v=out.setdefault((r['rank'],r['reach'],r['termination']),[0,0,0])
            for i,k in enumerate(('L','W','Z')):v[i]+=r[k]
        return out
    assert coarse(aa)==coarse(bb)
    for rows,weights in ((aa,(3,2)),(bb,(2,3))):
        selected={r['bottom']:r['W'] for r in rows if r['rank']==3}
        assert (selected[1],selected[3])==weights
    bad=copy.deepcopy(aa)
    for r in bad:
        if r['rank']==3:r['W']+=-1 if r['bottom']==1 else 1
    # Old marginals cannot detect this reassignment; independent joint assembly can.
    study.bind(bad,study.forest.measure(payload(a)),ck)
    assert bad!=expected(a) and bad!=study.measure(payload(a),verify=True)['cells']


def test_same_shared_group_gets_distinct_upward_contexts():
    rows=compare('((0)0)(((0)0))(((0)0)((0)0))')
    selected=[r for r in rows if r['rank']==2]
    assert {r['reach'] for r in selected}=={0,1}
    assert len({r['termination'] for r in selected})>=2


def test_random_reassociation():
    rng=random.Random(611022)
    for _ in range(45):
        text=''.join(rng.choices('01()',k=rng.randrange(10,160)))
        g=engines.literal_graph(''); root=0
        for char in text:
            leaf=g.add(1 if char=='(' else 2 if char==')' else 3,None if char in '()' else (1,int(char)))
            root=g.cat(root,leaf)
        g.root=root; compare(text,g.encode(128<<20))


def test_exponential_occurrences_and_shared_open_boundaries():
    unit='(((1)1)0)((0)(1))'; g=engines.literal_graph(unit)
    for _ in range(40):g.root=g.cat(g.root,g.root)
    a=study.measure(g.encode(128<<20)); b=study.measure(g.encode(128<<20),verify=True)
    assert a['cells']==b['cells']==[dict(r,**{k:r[k]*2**40 for k in ('L','W','Z')}) for r in expected(unit)]
    assert a['cost']['forest_nodes']<200
    g=engines.literal_graph('(')
    for _ in range(40):g.root=g.cat(g.root,g.root)
    assert study.measure(g.encode(128<<20))['cells']==[]


def test_intrinsic_joint_copies_protected_boundary_reach_not():
    word='((0)(1))(((0))'; a=compare(word); b=compare(word+')1'+word+')')
    def indexed(rows):return {(r['bottom'],r['rank'],r['reach'],r['termination']):r for r in rows}
    aa,bb=indexed(a),indexed(b)
    for key,row in aa.items():
        if row['termination'] in study.INTERNAL:
            assert all(bb[key][k]>=2*row[k] for k in ('L','W','Z'))
    assert any(row['termination'] not in study.INTERNAL and bb.get(key,{}).get('L',0)<2*row['L'] for key,row in aa.items())


def test_exact_conditional_means_and_empty_domains():
    a=study.analyze(compare('((0)000)(((0)0))'))
    full=a['domains']['full']; assert full['L']==3
    assert full['mean_W']['numerator']==7 and full['mean_W']['denominator']==3
    assert study.analyze([])['all_finite']['mean_W'] is None
    assert not a['within_cell_weight_distribution_identified']
    rank=next(r for r in full['ranks'] if r['rank']==2)
    assert rank['zero']['mean_W']['decimal']==4 and rank['positive']['mean_W']['decimal']==2


def test_limits_and_tampered_marginals():
    raw=payload('(((0)0)(1))')
    for verify in (False,True):
        for kw in ({'node_limit':2},{'context_limit':0},{'work_limit':1}):
            with pytest.raises(study.Limit):study.measure(raw,verify=verify,**kw)
    a=study.measure(raw)['cells']; old=study.forest.measure(raw)
    bad=copy.deepcopy(a);bad[0]['W']+=1
    with pytest.raises(AssertionError):study.bind(bad,old,ck)
    with pytest.raises(AssertionError):study.bind(a+a,old,ck)


def test_complete_pilot_checker_and_marginal_preserving_tamper(tmp_path):
    import json
    import hsi_v2_b_joint_chain_weights as runner
    import hsi_v2_b_joint_chain_weights_readout as checker
    raw=payload('(((0)0)00)(((0)0)((0)0))(0)')
    old=study.forest.measure(raw);reach=study.distribution(old['histogram'])
    b=runner.Budget(tmp_path);s=runner.pilot(b,raw,old,reach);b.save('summary.json',s)
    a=checker.check(tmp_path,b,raw,ck)
    assert a['method_agreement'] and a['shared_forest_parser']
    saved=json.loads((tmp_path/'B22_joint.json').read_text())
    for r in saved['cells']:
        if r['rank']==3:r['W']+=-1 if r['bottom']==1 else 1
    (tmp_path/'B22_joint.json').write_text(json.dumps(saved),encoding='utf-8')
    with pytest.raises(AssertionError,match='Every joint cell'):checker.check(tmp_path,b,raw,ck)
