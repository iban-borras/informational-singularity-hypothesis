import copy
from fractions import Fraction
import pytest

import hsi_v2_b_joint_weight_controls as runner
import hsi_v2_b_joint_weight_controls_readout as checker
from v2.predictive_growth import joint_weight_controls as study


def encode(text): return runner.engines.literal_graph(text).encode(128<<20)
def ck(ok,label): assert ok,label


@pytest.mark.parametrize('rank',[2,4,6])
@pytest.mark.parametrize('stop',study.STOPS)
def test_matched_negative_zero_positive_words(rank,stop):
    baseline=None
    for assignment,sign in [(study.LENGTHS,1),(study.LENGTHS[::-1],-1),((3,1,15,7,0),0)]:
        text,slots=study.word(rank,stop,assignment);sig,cert=study.admit(text,slots,rank,stop,assignment)
        if baseline is None:baseline=sig
        assert sig==baseline
        result=study.describe(study.joint.measure(encode(text))['cells'])
        target=next(v for v in result['domains']['intrinsic']['ranks'] if v['rank']==rank)
        expected=Fraction(sign) if stop=='tied_maximum' else sign*Fraction(36,31)
        assert study.gap(target)==expected==study.expected_gap(stop,assignment)
        profile,tree,c=checker.literal.reconstruct(text)
        assert study.signature(text,tree,c,slots)==sig


@pytest.fixture(scope='module')
def family():
    return study.family(dict(label='test',rank=3,stop='subordinate',lengths=list(study.LENGTHS),assignments=120),encode)


@pytest.mark.parametrize('stop',study.STOPS)
def test_all_assignments_literal_checker(tmp_path,stop):
    data=study.family(dict(label='test',rank=3,stop=stop,lengths=list(study.LENGTHS),assignments=120),encode)
    summary=checker.verify_family(data,runner.Budget(tmp_path),ck)
    assert summary['distinct_words']==120 and summary['exact_enumeration']
    assert all(summary['target']['signs'][k]>0 for k in ('negative','zero','positive'))
    assert sum(summary['target']['signs'].values())==120
    assert summary['literal_P_calls']>120


@pytest.mark.parametrize('mutation',['cell','slot','signature','missing','assignment','source'])
def test_saved_tampering_rejected(tmp_path,family,mutation):
    data=copy.deepcopy(family)
    if mutation=='cell':data['cases'][0]['cells'][0]['W']+=1
    elif mutation=='slot':data['cases'][0]['slots'][0]['reach']+=1
    elif mutation=='signature':data['admission']['inventory'][0][-1]+=1
    elif mutation=='missing':data['cases'].pop()
    elif mutation=='assignment':data['cases'][0]['assignment'].reverse()
    else:data['cases'][0]['word']=data['cases'][0]['word'].replace('0','1',1)
    with pytest.raises((AssertionError,ValueError)):checker.verify_family(data,runner.Budget(tmp_path),ck)


def test_input_bounds_and_complete_plan():
    for args in [(1,'subordinate',study.LENGTHS),(17,'subordinate',study.LENGTHS),(2,'other',study.LENGTHS),(2,'subordinate',[0]*4),(2,'subordinate',[0,1,2,3,129])]:
        with pytest.raises(ValueError):study.word(*args)
    assert len(study.plan())==15 and sum(c['assignments'] for c in study.plan())==1800
