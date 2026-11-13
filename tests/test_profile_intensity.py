from copy import deepcopy
from itertools import product
import json
import random

import pytest

import hsi_v2_b_profile_intensity as runner
import hsi_v2_b_profile_intensity_readout as check
from v2.predictive_growth import profile_intensity as study
from v2.predictive_growth.matched_global_passes import groups as simple_groups
from v2.predictive_growth.reduction_profile_oracle import census


def test_exhaustive_small_forests_literal_and_independent_census():
    for n in range(7):
        for letters in product('01()',repeat=n):
            text=''.join(letters);forest=study.forest(text);literal,events=check.literal(text)
            matched=[dict(start=k,stop=g['stop'],rank=g['rank']) for k,g in forest.items() if g['stop'] is not None]
            assert matched==simple_groups(text)
            assert {k:{v:g[v] for v in ('stop','rank','W','Z','value')} for k,g in forest.items() if g['rank'] is not None}==events
            oracle=census(text)
            assert [{k:r[k] for k in ('rank','L','W','Z')} for r in literal['ranks']]==oracle['ranks']
            assert literal['initial']==oracle['initial'] and literal['terminal']==oracle['terminal']


@pytest.mark.parametrize('text',['(0)(1)','(00(0))((00)0)',')((0)(1))((01)1)(',
                                  '(()(0))(1)','((0))((1))','((00)1)(0)','((1)(01))((0)0)'])
def test_disjoint_finite_swap_theorem_for_every_pair(text):
    groups=study.forest(text);keys=[k for k,g in groups.items() if g['rank'] is not None]
    for a in keys:
        for b in keys:
            if groups[a]['stop']>b:continue
            word,segments=study.permute(text,groups,[[a,b],[b,a]])
            after=study.forest(word);anc=study.ancestors(groups,[a,b])
            cert=study.certificate(groups,after,segments,len(text),anc)
            assert study.admission(text)==study.admission(word)
            assert cert['D']<=2*cert['M']<=2*cert['A']<=2*cert['T']
            _,events=check.literal(word)
            assert len(events)==cert['T']


def test_context_change_and_histogram_cancellation_both_detected():
    text='(00(0))((00)0)';g=study.forest(text)
    word,segments=study.permute(text,g,[[3,7],[7,3]])
    cert=study.certificate(g,study.forest(word),segments,len(text),study.ancestors(g,[3,7]))
    assert word=='(00((00)0))(0)' and cert['M']==1 and cert['D']==2
    # Swapping two whole branches transfers a deeper child between symmetric parents.
    text='((0))(((1)))';g=study.forest(text)
    word,segments=study.permute(text,g,[[1,6],[6,1]])
    cert=study.certificate(g,study.forest(word),segments,len(text),study.ancestors(g,[1,6]))
    assert cert['M']==2 and cert['D']==0 and cert['retained_change']==dict(numerator=0,denominator=1)


def test_alias_and_no_ancestor_are_explicit():
    text='(0)(0)';g=study.forest(text);word,segments=study.permute(text,g,[[0,3],[3,0]])
    cert=study.certificate(g,study.forest(word),segments,len(text),[])
    assert word==text and cert['A']==cert['M']==cert['D']==0
    assert cert['response'] is None and cert['retained_change'] is None


def test_selection_nested_deterministic_disjoint_and_fixed_cycles():
    text='(((00)1)(1))(0)(01)((0)1)'*80;g=study.forest(text)
    p=study.plan(text,g);assert p==study.plan(text,g)
    old=set()
    for c in p['cohorts']:
        selected=c['selected'];assert old<=set(selected);old=set(selected)
        assert all(g[a]['stop']<=b for a,b in zip(selected,selected[1:]))
        assert {g[k]['rank'] for k in selected}=={1,2}
        assert c['moved_chars']*c['nominal']['denominator']>=len(text)*c['nominal']['numerator']
    for case in p['cases']:
        a=case['assignments'];assert {x for x,y in a}=={y for x,y in a} and all(x!=y for x,y in a)


@pytest.mark.parametrize('bad', ['x','0'*(study.WIDTH+1),'('*400001],ids=['alphabet','width','open_count'])
def test_literal_bounds(bad):
    with pytest.raises(ValueError):study.forest(bad)


def test_invalid_selection_transport_and_missing_ancestor_refused():
    with pytest.raises(ValueError,match='Infeasible'):study.plan('(0)(1)',study.forest('(0)(1)'))
    text='(00(0))((00)0)';g=study.forest(text)
    with pytest.raises(ValueError):study.permute(text,g,[[0,3],[3,0]])
    with pytest.raises(ValueError):study.permute(text,g,[[3,3],[7,7]])
    word,segments=study.permute(text,g,[[3,7],[7,3]])
    with pytest.raises(ValueError,match='Protected'):study.certificate(g,study.forest(word),segments,len(text),[])
    damaged=deepcopy(segments);damaged[0][0]+=1
    with pytest.raises(ValueError):study.mapper(damaged,len(text))


def test_shared_literal_graph_exact_and_guarded():
    calls=[];text=')((0)1)(())('*100
    g=runner.literal_graph(text,lambda:calls.append(1));e=runner.profile.trace.Engine(g)
    assert e.text(g.root,len(text))==text and e.counts(g.root)==check.counts(text)
    assert calls and len(g.nodes)<len(text)


def test_complete_small_pilot_and_separate_checker(tmp_path):
    text=')'+'(((00)1)(1))(0)(01)((0)1)'*20+'('
    result=runner.pilot(runner.Budget(tmp_path),text)
    assert result['status']=='completed' and result['engine_cases']==20
    checks=[]
    def ck(ok,label):
        assert ok,label
        checks.append(label)
    outcomes=check.check_run(tmp_path,ck)
    assert len(outcomes)==9 and len(checks)>100
    p=tmp_path/'d2_s611080_certificate.json';saved=json.loads(p.read_text());saved['A']+=1;p.write_text(json.dumps(saved))
    with pytest.raises(AssertionError,match='certificate'):check.check_run(tmp_path,ck)
