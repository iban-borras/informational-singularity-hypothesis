from copy import deepcopy
import pytest
from tests.test_undirected_depth_comparison import pilots,own
from v2.predictive_growth import undirected_depth_comparison as depth
from v2.predictive_growth import undirected_bank_replication as bank


def pair():
    a=pilots();b=pilots();b['22']=own(['1/4'],11,'1/2');b['23']=own(['1/2'],12,'3/4');b['24']=own(['1/4'],13,'1/2')
    return depth.build(a),depth.build(b)


def test_changed_centers_signs_and_exact_new_minus_old():
    old,new=pair();r=bank.compare(old,new);v=bank.verify(old,new,r)
    assert r['peak_agreement']==dict(original=True,mean=False,median=False)
    assert r['deviation_signs']['old']['mean']==[-1,1,0] and r['deviation_signs']['new']['mean']==[1,1,1]
    assert r['sign_pattern_agreement']==dict(mean=False,median=False)
    assert r['new_minus_old']['22']['original']=='1/4' and r['new_minus_old']['22']['mean']=='-1/2'
    assert r['new_minus_old']['22']['original_minus_mean']=='3/4'
    assert v['banks_checked']==2 and v['depths_checked']==3


def test_identical_banks_agree_without_claiming_independence():
    old,_=pair();r=bank.compare(old,deepcopy(old));bank.verify(old,old,r)
    assert all(r['peak_agreement'].values()) and all(r['sign_pattern_agreement'].values())
    assert all(v=='0' for row in r['new_minus_old'].values() for v in row.values())
    assert r['joint_peak_probability'] is None and r['pooled'] is r['inferential'] is False


@pytest.mark.parametrize('which',['old','new','both'])
def test_undefined_center_is_not_agreement(which):
    old,new=pair();p=pilots();p['24']=own([None],3,'1/2');empty=depth.build(p)
    if which in ('old','both'):old=empty
    if which in ('new','both'):new=empty
    r=bank.compare(old,new);bank.verify(old,new,r)
    assert r['peak_agreement']['mean'] is r['peak_agreement']['median'] is None
    assert r['sign_pattern_agreement']['mean'] is r['sign_pattern_agreement']['median'] is None
    assert r['new_minus_old']['24']['mean'] is None


@pytest.mark.parametrize('field',['status','order','pooled','inferential','joint'])
def test_wrong_bank_scope_rejected(field):
    old,new=pair()
    if field=='status':new['status']='incomplete'
    elif field=='order':new['depth_order'].reverse()
    elif field=='joint':new['joint_peak_probability']='1/2'
    else:new[field]=True
    with pytest.raises(ValueError):bank.compare(old,new)


@pytest.mark.parametrize('field',['direction','sign','zero','sign-agreement','peak-agreement','payload','pooled','joint','inferential'])
def test_corrupt_bank_comparison_rejected(field):
    old,new=pair();r=bank.compare(old,new)
    if field=='direction':r['new_minus_old']['22']['mean']='1/2'
    elif field=='sign':r['deviation_signs']['old']['mean'][0]=1
    elif field=='zero':r['deviation_signs']['old']['mean'][2]=-1
    elif field=='sign-agreement':r['sign_pattern_agreement']['mean']=True
    elif field=='peak-agreement':r['peak_agreement']['mean']=True
    elif field=='payload':r['banks']={'old':old,'new':old}
    elif field=='joint':r['joint_peak_probability']='1/2'
    else:r[field]=True
    with pytest.raises(ValueError):bank.verify(old,new,r)


@pytest.mark.parametrize('field',['offset','peak'])
def test_source_rows_must_match_reported_sign_quantities(field):
    old,new=pair()
    if field=='offset':new['original_minus_center']['22']['mean']='0'
    else:new['b23_strict_peak']['mean']=False
    r=bank.compare(old,new)
    with pytest.raises(ValueError):bank.verify(old,new,r)


def test_verifier_does_not_call_producer(monkeypatch):
    old,new=pair();r=bank.compare(old,new)
    def fail(*a,**k):raise AssertionError('Producer used')
    monkeypatch.setattr(bank,'compare',fail)
    assert bank.verify(old,new,r)['producer_reused'] is False


def test_same_engines_and_one_global_budget():
    import hsi_v2_b_undirected_bank_replication as r
    assert r.engine.build is r.previous.engine.build and r.engine.verify is r.previous.engine.verify
    assert r.study.build is r.previous.study.build and r.study.verify is r.previous.study.verify
    assert r.LIMITS['total_new_attempts']==3*r.LIMITS['attempts_per_new_depth']==24576
    assert set(r.LIMITS['seeds'])=={'22','23','24'} and len(set(r.LIMITS['seeds'].values()))==3
    for k in ('seconds','rss_bytes','output_bytes','workers'):assert r.LIMITS[k]==r.previous.LIMITS[k]
    assert r.AUTH.exists() and r.PLAN.exists() and r.BASE!=r.previous.BASE
