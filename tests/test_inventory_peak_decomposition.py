from copy import deepcopy
from fractions import Fraction as F
import pytest
from v2.predictive_growth import inventory_peak_decomposition as s


def sample(rows,original=None):
    original=original or [[1,1],[1,1]];ids=[60,156];records=[]
    for j,bins in enumerate(rows):
        lost=[i for i,b in zip(ids,bins) if sum(b)==0]
        records.append(dict(index=j,bins=bins,lost_support_inventory_ids=lost,score=None if lost else str(sum((F(b[1],sum(b)) for b in bins),F())/2)))
    return dict(status='completed',inventory_ids=ids,planned_attempts=len(records),records=records,directed=False,top_up=False,original_inserted=False,
        original_score=str(sum((F(b[1],sum(b)) for b in original),F())/2))


def fixture():
    pilots={};originals={};reference={}
    rows={'old':{'22':[[[1,1],[1,3]],[[3,1],[9,1]],[[0,0],[0,1]]],'23':[[[0,1],[0,1]]],'24':[[[1,1],[0,1]]]},
          'new':{'22':[[[0,1],[1,1]]],'23':[[[1,1],[0,1]]],'24':[[[1,3],[1,1]]]}}
    for bank in s.BANKS:
        pilots[bank]={};originals[bank]={}
        for d in s.DEPTHS:
            originals[bank][d]=[[1,1],[1,1]];pilots[bank][d]=sample(rows[bank][d])
    return pilots,originals,refs(pilots)


def refs(pilots):
    result={}
    for bank,ps in pilots.items():
        rows={};offsets={}
        for d,p in ps.items():
            scores=[F(r['score']) for r in p['records'] if r['score'] is not None];mean=sum(scores,F())/len(scores) if scores else None
            rows[d]=dict(attempts=len(p['records']),full_support=len(scores),original=p['original_score'],mean=str(mean) if mean is not None else None)
            offsets[d]=dict(mean=str(F(p['original_score'])-mean) if mean is not None else None)
        result[bank]=dict(rows=rows,original_minus_center=offsets)
    return result


def test_mean_of_ratios_and_common_full_support_not_ratio_of_totals():
    p,o,ref=fixture();r=s.build(p,o);v=s.verify(p,o,ref,r)
    assert r['cells']['old']['22']['mean']==['3/8','17/40']
    assert r['cells']['old']['22']['support_indices']==[0,1]
    assert r['cells']['old']['22']['loss_counts']==[1,0]
    assert v['records_checked']==8 and v['saved_bins_checked']==32
    assert r['edges']['old']['23-22']['contributions']['mean']==['5/16','23/80']
    assert r['edges']['old']['24-23']['balance']['mean']['zero']==[156]
    assert r['edges']['old']['24-23']['balance']['mean']['negative_mass']=='-1/4'
    assert r['peak_supporters']['old']==[60] and r['common_peak_supporters']==[]


def test_multiplicity_retained():
    p,o,_=fixture();p['old']['22']=sample([[[1,0],[1,0]],[[0,1],[0,1]],[[0,1],[0,1]]]);r=s.build(p,o)
    assert r['cells']['old']['22']['mean']==['2/3','2/3'];s.verify(p,o,refs(p),r)


def test_empty_joint_support_is_undefined_not_zero():
    p,o,_=fixture();p['new']['23']=sample([[[0,0],[0,1]]]);r=s.build(p,o);s.verify(p,o,refs(p),r)
    assert r['cells']['new']['23']['mean']==[None,None] and r['peak_supporters']['new'] is None
    assert r['common_peak_supporters'] is None and r['edges']['new']['23-22']['balance']['mean'] is None
    assert r['sign_comparison']['23-22']['mean']['zero_or_undefined']==[60,156]


@pytest.mark.parametrize('bad',['mean','offset','original','indices','loss','edge','mass','supporters','common','signs','median','pooled','causal'])
def test_independent_verifier_rejects_corruption(bad):
    p,o,ref=fixture();r=s.build(p,o)
    if bad=='mean':r['cells']['old']['22']['mean']=['17/40','3/8'] # same aggregate, wrong inventory anatomy
    elif bad=='offset':r['cells']['old']['22']['deviation'][0]='0'
    elif bad=='original':r['cells']['old']['22']['original'][0]='0'
    elif bad=='indices':r['cells']['old']['22']['support_indices']=[0,2]
    elif bad=='loss':r['cells']['old']['22']['loss_counts']=[0,0]
    elif bad=='edge':r['edges']['old']['23-22']['contributions']['mean'].reverse()
    elif bad=='mass':r['edges']['old']['24-23']['balance']['mean']['negative_mass']='1/4'
    elif bad=='supporters':r['peak_supporters']['old']=[]
    elif bad=='common':r['common_peak_supporters']=[60]
    elif bad=='signs':r['sign_comparison']['23-22']['mean']['same_nonzero']=[]
    elif bad=='median':r['median_decomposed']=True
    else:r[bad]=True
    with pytest.raises(ValueError):s.verify(p,o,ref,r)


@pytest.mark.parametrize('bad',['score','lost','negative','boolean','record-order','inventory-order','incomplete','directed','original-zero'])
def test_malformed_inputs_fail(bad):
    p,o,_=fixture();q=p['old']['22']
    if bad=='score':q['records'][0]['score']='0'
    elif bad=='lost':q['records'][2]['lost_support_inventory_ids']=[]
    elif bad=='negative':q['records'][0]['bins'][0][0]=-1
    elif bad=='boolean':q['records'][0]['bins'][0][0]=True
    elif bad=='record-order':q['records'][1]['index']=0
    elif bad=='inventory-order':p['new']['23']['inventory_ids'].reverse()
    elif bad=='incomplete':q['planned_attempts']+=1
    elif bad=='directed':q['directed']=True
    else:o['old']['22'][0]=[0,0]
    with pytest.raises(ValueError):s.build(p,o)


def test_reference_mismatch_cannot_be_laundered():
    p,o,ref=fixture();r=s.build(p,o);ref['new']['rows']['22']['mean']='0'
    with pytest.raises(ValueError):s.verify(p,o,ref,r)


def test_verifier_never_calls_producer_or_sign_helper(monkeypatch):
    p,o,ref=fixture();r=s.build(p,o)
    def fail(*a,**k):raise AssertionError('Producer reused')
    monkeypatch.setattr(s,'build',fail);monkeypatch.setattr(s,'signs',fail)
    assert s.verify(p,o,ref,r)['producer_reused'] is False


def test_guard_is_honored():
    p,o,ref=fixture();r=s.build(p,o)
    def stop():raise MemoryError('limit')
    with pytest.raises(MemoryError):s.build(p,o,stop)
    with pytest.raises(MemoryError):s.verify(p,o,ref,r,stop)


def test_frozen_runner_has_no_new_draws_and_same_aggregate_limits():
    import hsi_v2_b_inventory_peak_decomposition as run
    assert run.LIMITS['saved_attempts']==49152 and run.LIMITS['new_attempts']==0
    assert len(run.CODE)==len(run.previous.CODE)+3
    for key in ('seconds','rss_bytes','output_bytes','workers'):assert run.LIMITS[key]==run.previous.LIMITS[key]
