from fractions import Fraction as F
from itertools import permutations
from copy import deepcopy
import pytest
from tests.test_undirected_replication import batch
from tests.test_pair_denominator_relaxation import made
from v2.predictive_growth import undirected_depth_comparison as c
from v2.predictive_growth import undirected_redistributions as engine


def own(values,seed,original):
    p=batch(values,seed);p['original_score']=original;p['summary']=engine.summarize(p['records'],p['inventory_ids'],F(original),F(p['b24_threshold']));return p


def pilots():
    return {'22':own(['3/4','3/4'],1,'1/4'),'23':own(['1/4','1/4','3/4'],2,'3/4'),'24':own(['1/2','1/2'],3,'1/2')}


def test_own_originals_and_centers_are_not_conflated():
    p=pilots();r=c.build(p);v=c.verify(p,r)
    assert r['b23_strict_peak']==dict(original=True,mean=False,median=False)
    assert r['profiles']['original']==['1/4','3/4','1/2']
    assert r['profiles']['mean']==['3/4','5/12','1/2']
    assert r['consecutive_differences']['mean']==['-1/3','1/12']
    assert r['original_minus_center']['23']==dict(mean='1/3',median='1/2')
    assert r['rows']['22']['original_comparison']['empirical_percentile_interval']==['0','0']
    assert r['rows']['24']['original_comparison']['empirical_percentile_interval']==['0','1']
    assert v['records_checked']==7 and v['saved_bins_checked']==28
    assert r['joint_peak_probability'] is None and r['pooled'] is False


def test_mean_and_median_peaks_can_differ():
    p=pilots();p['22']=own(['1/2'],1,'1/4');p['23']=own(['1/4','1','1'],2,'3/4');p['24']=own(['3/4'],3,'1/2')
    r=c.build(p);c.verify(p,r)
    assert r['profiles']['mean']==['1/2','3/4','3/4']
    assert r['b23_strict_peak']['mean'] is False and r['b23_strict_peak']['median'] is True


@pytest.mark.parametrize('depth',['22','23','24'])
def test_missing_support_makes_center_profile_undefined(depth):
    p=pilots();p[depth]=own([None,None],p[depth]['seed'],p[depth]['original_score']);r=c.build(p);c.verify(p,r)
    assert r['b23_strict_peak']==dict(original=True,mean=None,median=None)
    assert r['original_minus_center'][depth]==dict(mean=None,median=None)
    assert r['rows'][depth]['original_comparison']['empirical_percentile_interval'] is None


@pytest.mark.parametrize('field',['depth','seed','inventory','anchor','status','count','directed'])
def test_wrong_batch_scope_rejected(field):
    p=pilots()
    if field=='depth':p.pop('24')
    elif field=='seed':p['24']['seed']=1
    elif field=='inventory':p['24']['inventory_ids'].reverse()
    elif field=='anchor':p['24']['b24_threshold']='0'
    elif field=='status':p['24']['status']='incomplete'
    elif field=='count':p['24']['planned_attempts']+=1
    else:p['24']['directed']=True
    with pytest.raises(ValueError):c.build(p)


@pytest.mark.parametrize('field',['order','row','original','profile','edge','peak','offset','pooled','joint','inferential'])
def test_corrupt_comparison_rejected(field):
    p=pilots();r=c.build(p)
    if field=='order':r['depth_order'].reverse()
    elif field=='row':r['rows']['22']['full_support']+=1
    elif field=='original':r['rows']['22']['original']='1/2'
    elif field=='profile':r['profiles']['mean'][0]='0'
    elif field=='edge':r['consecutive_differences']['mean'][0]='1/3'
    elif field=='peak':r['b23_strict_peak']['mean']=True
    elif field=='offset':r['original_minus_center']['23']['mean']='-1/3'
    elif field=='pooled':r['pooled']=True
    elif field=='joint':r['joint_peak_probability']='1/2'
    else:r['inferential']=True
    with pytest.raises(ValueError):c.verify(p,r)


@pytest.mark.parametrize('field',['score','lost','missing-bins'])
def test_corrupt_saved_record_rejected(field):
    p=pilots();r=c.build(p);record=p['22']['records'][0]
    if field=='score':record['score']='0'
    elif field=='lost':record['lost_support_inventory_ids']=[10]
    else:record['bins'].pop()
    with pytest.raises(ValueError):c.verify(p,r)


def test_verifier_does_not_reuse_summary_or_producer(monkeypatch):
    p=pilots();r=c.build(p)
    for x in p.values():x['summary']={}
    def fail(*a,**k):raise AssertionError('Producer called')
    monkeypatch.setattr(c,'build',fail);monkeypatch.setattr(c,'validate_scope',fail);monkeypatch.setattr(engine,'summarize',fail)
    assert c.verify(p,r)['verdict']=='verified-three-depth-marginal-comparison'


@pytest.mark.parametrize('weights',[(3,3,5,5,3),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_conservative_coverage_contains_every_small_physical_assignment(weights):
    data=made(weights);cert=engine.quotient.build(data);data['certified']=set();cover=c.coverage(data,cert)
    assert cover['missing_ids']==cover['participant_ids']
    for words in set(permutations(data['words'])):
        actual=engine.physical_recount(data,list(words))
        assert set(actual['additional_uncertified_ids'])<=set(cover['participant_ids'])
    data['certified']=set(cover['participant_ids']);assert c.coverage(data,cert)['missing_ids']==[]


def test_global_budget_and_frozen_engines():
    import hsi_v2_b_undirected_depth_comparison as r
    assert r.engine.build is r.previous.study.build and r.engine.verify is r.previous.study.verify
    assert r.LIMITS['total_new_attempts']==2*r.LIMITS['attempts_per_new_depth']==16384
    assert set(r.LIMITS['seeds'])=={'22','24'} and len(set(r.LIMITS['seeds'].values())|{202611040502})==3
    for key in ('seconds','rss_bytes','output_bytes','workers'):assert r.LIMITS[key]==r.previous.LIMITS[key]
    assert r.BASE!=r.previous.BASE and r.PLAN.exists() and r.AUTH.exists()
