from copy import deepcopy
from itertools import product
import json

import pytest

import hsi_v2_b_rank_redundancy as runner
import hsi_v2_b_rank_redundancy_readout as check
from v2.predictive_growth import rank_redundancy as study


def assert_check(ok,label):assert ok,label


def test_exhaustive_independent_source_ranks_and_roles():
    for length in range(6):
        for letters in product('01()',repeat=length):
            text=''.join(letters);g=study.prior.forest(text);_,other=check.source_tree(text)
            assert {k:{x:v[x] for x in other[k]} for k,v in g.items()}==other
            assert study.select(text,g)==check.independently_select(text,other)


@pytest.mark.parametrize('depth',[0,1,3,6])
def test_generic_paired_propagation_and_full_prediction(depth):
    text=study.fixture(depth);g=study.prior.forest(text);plan=study.select(text,g)
    _,other=check.source_tree(text);assert plan==check.independently_select(text,other)
    pair=next(p for p in plan['pairs'] if p['rank']==2);certs={}
    for role in ('unique','redundant'):
        word,segments=study.prior.permute(text,g,study.assignments(pair,role));after=study.prior.forest(word)
        prediction=study.predict(g,pair,role);p,_=check.literal.literal(word)
        assert prediction['ranks']==[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']]
        certs[role]=study.prior.certificate(g,after,segments,len(text),pair['ancestors_'+role])
        assert study.prior.admission(word)==study.prior.admission(text)
    result=study.propagation(g,pair,certs)
    assert result['beyond_immediate_parent']==depth and result['paired_changed']==depth+1


def test_competing_sibling_stops_propagation_above_parent():
    t='((0)1)';u='('+t+'1)';r='('+t+t+'1)';text='('+u+u+')('+r+u+')(0)'
    g=study.prior.forest(text);p=next(p for p in study.select(text,g)['pairs'] if p['rank']==2);certs={}
    for role in ('unique','redundant'):
        word,segments=study.prior.permute(text,g,study.assignments(p,role))
        certs[role]=study.prior.certificate(g,study.prior.forest(word),segments,len(text),p['ancestors_'+role])
    result=study.propagation(g,p,certs)
    assert result['beyond_immediate_parent']==0 and result['first_unchanged'] is not None


def test_no_match_and_search_ceiling_are_not_negative_responses():
    text='(((0)1)1)(0)';g=study.prior.forest(text);plan=study.select(text,g)
    assert not plan['pairs'] and plan['strata'][0]['status']=='no-redundant'
    text=study.fixture();g=study.prior.forest(text);plan=study.select(text,g,cap=0)
    assert plan['strata'][0]['status']=='search-censored' and plan['strata'][0]['triples_examined']==0
    _,other=check.source_tree(text);assert plan==check.independently_select(text,other,cap=0)


def test_same_value_donor_outside_parents_and_exact_target_identity():
    text=study.fixture().removesuffix('(0)')+'(1)';g=study.prior.forest(text);plan=study.select(text,g)
    assert not plan['pairs'] and plan['strata'][0]['status']=='no-match'
    text=study.fixture().replace('((0)1)((0)1)','((00)1)((00)1)');g=study.prior.forest(text)
    assert study.select(text,g)['strata'][0]['status']=='no-identical-target'


def test_equal_ancestor_cardinality_is_required():
    text=study.fixture();t='((0)1)';u='('+t+'1)';text=text.replace(u,'('+u+')',1)
    g=study.prior.forest(text);plan=study.select(text,g)
    assert not plan['pairs'] and plan['strata'][0]['status']=='no-match'
    assert plan['strata'][0]['donor_outside_parents']>0 and plan['strata'][0]['equal_A']==0


@pytest.mark.parametrize('text',[study.fixture(),study.fixture(3),'(((0)1)1)(0)'],ids=['zero-extra','cascade','infeasible'])
def test_small_producer_and_independent_readout(tmp_path,text):
    result=runner.pilot(runner.Budget(tmp_path),text);analysis=check.check_run(tmp_path,assert_check)
    assert result['status']==analysis['status']
    if result['admitted_pairs']:
        assert result['engine_cases']==2+4*result['admitted_pairs']
        assert result['beyond_parent']=={k:v['beyond_immediate_parent'] for k,v in analysis['pairs'].items()}
        path=tmp_path/'r2_unique_prediction.json';bad=json.loads(path.read_text());bad['ranks'][0]['W']+=1;path.write_text(json.dumps(bad))
        with pytest.raises(AssertionError,match='Predictions'):check.check_run(tmp_path,assert_check)
    else:
        path=tmp_path/'planning.json';bad=json.loads(path.read_text());bad['strata'][0]['status']='admitted';path.write_text(json.dumps(bad))
        with pytest.raises(AssertionError,match='catalogue'):check.check_run(tmp_path,assert_check)
