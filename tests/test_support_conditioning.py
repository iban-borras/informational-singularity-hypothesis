from fractions import Fraction as F
import pytest
from tests.test_inventory_peak_decomposition import fixture,sample
from v2.predictive_growth import inventory_peak_decomposition as source
from v2.predictive_growth import support_conditioning as s


def case():
    p,o,_=fixture();return p,source.build(p,o)


def test_two_different_populations_exact_mean_identity():
    p,j=case();r=s.build(p,j);v=s.verify(p,j,r);cell=r['cells']['old']['22']
    assert cell['joint_support']==2 and cell['own_support']==[2,3]
    assert cell['own']==['3/8','37/60'] and cell['joint']==['3/8','17/40']
    assert cell['adjustment']==['0','-23/120']
    assert r['profiles']['old']['joint'][0]=='2/5' and r['profiles']['old']['own'][0]=='119/240'
    assert r['profiles']['old']['adjustment'][0]=='-23/240'
    assert v['records_checked']==8 and v['saved_bins_checked']==32
    for bank in s.BANKS:
        for edge in r['edges'][bank].values():assert F(edge['totals']['joint'])==F(edge['totals']['own'])+F(edge['totals']['adjustment'])


def test_disjoint_own_supports_do_not_invent_joint_score():
    p,o,_=fixture();p['new']['23']=sample([[[0,0],[0,1]],[[0,1],[0,0]]]);j=source.build(p,o);r=s.build(p,j);s.verify(p,j,r)
    assert r['profiles']['new']['own'][1]=='1' and r['profiles']['new']['joint'][1] is None
    assert r['profiles']['new']['adjustment'][1] is None and r['strict_b23_peak']['new']['joint'] is None


def test_missing_inventory_stays_undefined_without_imputation():
    p,o,_=fixture();p['new']['23']=sample([[[0,0],[0,1]]]);j=source.build(p,o);r=s.build(p,j);s.verify(p,j,r)
    assert r['cells']['new']['23']['own']==[None,'1']
    assert r['profiles']['new']['own'][1] is None and r['strict_b23_peak']['new']['own'] is None


def test_repetitions_and_variable_denominators_retained():
    p,o,_=fixture();p['old']['22']=sample([[[1,0],[0,0]],[[0,2],[0,1]],[[0,2],[0,1]]]);j=source.build(p,o);r=s.build(p,j);s.verify(p,j,r)
    assert r['cells']['old']['22']['own']==['2/3','1'] # not pooled 4/5 for the first inventory


def test_equal_neighbors_are_not_strict_peak():
    p,o,_=fixture()
    for bank in s.BANKS:
        for d in s.DEPTHS:p[bank][d]=sample([[[1,1],[1,1]]])
    j=source.build(p,o);r=s.build(p,j);s.verify(p,j,r)
    assert all(x is False for row in r['strict_b23_peak'].values() for x in row.values())


@pytest.mark.parametrize('bad',['own','joint','adjustment','counts','joint-count','profile','peak','edge','joint-score','imputation','pooled','causal','sign'])
def test_independent_verifier_rejects_corruption(bad):
    p,j=case();r=s.build(p,j);cell=r['cells']['old']['22']
    if bad in ('own','joint','adjustment'):cell[bad].reverse() # preserve total while altering inventory means
    elif bad=='counts':cell['own_support']=[3,2]
    elif bad=='joint-count':cell['joint_support']=3
    elif bad=='profile':r['profiles']['old']['own'][0]='0'
    elif bad=='peak':r['strict_b23_peak']['old']['own']=False
    elif bad=='edge':r['edges']['old']['23-22']['contributions']['own'].reverse()
    elif bad=='sign':r['edges']['old']['23-22']['totals']['own']='-1'
    elif bad=='joint-score':r['own_reference_is_joint_score']=True
    elif bad=='imputation':r['zero_imputed']=True
    else:r[bad]=True
    with pytest.raises(ValueError):s.verify(p,j,r)


@pytest.mark.parametrize('bad',['loss-label','score','joint-selection','joint-mean','directed','index','negative'])
def test_saved_evidence_must_agree(bad):
    p,j=case();r=s.build(p,j)
    if bad=='loss-label':p['old']['22']['records'][2]['lost_support_inventory_ids']=[]
    elif bad=='score':p['old']['22']['records'][0]['score']='0'
    elif bad=='joint-selection':j['cells']['old']['22']['support_indices']=[1,2]
    elif bad=='joint-mean':j['cells']['old']['22']['mean'].reverse()
    elif bad=='directed':p['new']['23']['directed']=True
    elif bad=='index':p['old']['22']['records'][1]['index']=0
    else:p['old']['22']['records'][0]['bins'][0][0]=-1
    with pytest.raises(ValueError):s.verify(p,j,r)


def test_verifier_does_not_call_build(monkeypatch):
    p,j=case();r=s.build(p,j)
    def fail(*a,**k):raise AssertionError('Producer called')
    monkeypatch.setattr(s,'build',fail);assert s.verify(p,j,r)['producer_reused'] is False


def test_resource_stop():
    p,j=case();r=s.build(p,j)
    def stop():raise MemoryError('cap')
    with pytest.raises(MemoryError):s.build(p,j,stop)
    with pytest.raises(MemoryError):s.verify(p,j,r,stop)


def test_runner_keeps_scope_and_budget():
    import hsi_v2_b_support_conditioning as r
    assert r.LIMITS['new_attempts']==0 and r.LIMITS['saved_attempts']==49152
    assert len(r.CODE)==len(r.previous.CODE)+3
    for k in ('seconds','rss_bytes','output_bytes','workers'):assert r.LIMITS[k]==r.previous.LIMITS[k]
