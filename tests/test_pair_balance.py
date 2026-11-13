from copy import deepcopy
from fractions import Fraction as F
import pytest
from v2.predictive_growth import pair_balance as s
from v2.predictive_growth import exact_rectangle_marginals as prior
from tests.test_exact_rectangle_marginals import fixture as source_fixture


def fixture():
    a,c=source_fixture();return prior.build(a,c),c


@pytest.mark.parametrize('rows',[[],[[0,0,8]],[[0,1,1]],[[1,0,1]],[[1,1,3]],[[0,1,1],[1,0,3],[2,8,2]],[[0,0,3],[1,5,7],[7,2,4]]])
def test_weighted_identity_and_degeneracy(rows):
    m=s.moments(rows);W=sum(w for a,b,w in rows if a+b)
    if not W:
        assert all(m[k] is None for k in ('score','pair_ratio','covariance','covariance_correction'))
        return
    values=[(a+b,F(b,a+b)) for a,b,w in rows if a+b for _ in range(w)]
    dbar=sum((F(d) for d,v in values),F())/len(values);sbar=sum((v for d,v in values),F())/len(values)
    cov=sum(((d-dbar)*(v-sbar) for d,v in values),F())/len(values)
    assert F(m['score'])==sbar and F(m['covariance'])==cov
    assert F(m['total_offset'])==F(m['ratio_offset'])+F(m['covariance_correction'])


def test_ratio_differs_from_mean_score():
    r=s.moments([[0,1,1],[1,0,3],[2,8,2]])
    assert r['score']=='13/30' and r['pair_ratio']=='17/24'
    assert r['covariance_correction']=='-11/40'


def test_all_balances_and_inherited_scores():
    m,c=fixture();r=s.build(m,c);p=s.verify(m,c,r)
    assert p['domain_rows_checked']==36 and p['exact_balance_certificates']==12 and p['records_checked']==540
    for cell in r['cells'].values():assert cell['means']['exact_own']['pair_ratio']=='1/2'


@pytest.mark.parametrize('what',['covariance','ratio','support','expected','profile','scope','parameters'])
def test_corruption_rejected(what):
    m,c=fixture();r=s.build(m,c);e=r['cells']['old:B22']['inventories'][0]
    if what=='covariance':e['domains']['sample_joint']['covariance']='1/7'
    elif what=='ratio':e['domains']['exact_own']['pair_ratio']='2/3'
    elif what=='support':e['domains']['sample_own']['support_weight']+=1
    elif what=='expected':e['expected_pair_count']='99'
    elif what=='profile':r['profiles']['old']['sample_joint']['score'][0]='1'
    elif what=='scope':r['pooled_across_inventories']=True
    else:e['parameters']=list(e['parameters']);e['parameters'][0]+=1
    with pytest.raises(ValueError):s.verify(m,c,r)


def test_independent_verifier(monkeypatch):
    m,c=fixture();r=s.build(m,c)
    def fail(*a,**kw):raise AssertionError('Producer reused')
    monkeypatch.setattr(s,'build',fail);monkeypatch.setattr(s,'moments',fail);monkeypatch.setattr(s,'mean',fail)
    s.verify(m,c,r)


@pytest.mark.parametrize('N',[0,1])
def test_no_possible_pairs(N):
    a,c=source_fixture()
    for model in a['models']:model.update(row_margins=[0,0,N],column_margins=[0,0,N])
    for cell in c['cells'].values():
        for row in cell['records']:row.update(bins=[[0,0],[0,0]],score=None,lost_support_inventory_ids=[101,202])
        cell['core_support']=0;cell['means']['core']=None
    m=prior.build(a,c);r=s.build(m,c);s.verify(m,c,r)
    e=r['cells']['old:B22']['inventories'][0]
    assert e['expected_pair_count']=='0' and e['domains']['exact_own']['pair_ratio'] is None
    assert all(v is None for v in r['cells']['old:B22']['means']['exact_own'].values())


def test_empty_joint_with_defined_own():
    a,c=source_fixture()
    for cell in c['cells'].values():
        rows=[r for r in cell['records'] if r['score'] is None]
        for j,r in enumerate(rows):r['index']=j
        cell.update(records=rows,attempts=len(rows),core_support=0,means=dict(core=None))
    m=prior.build(a,c);r=s.build(m,c);s.verify(m,c,r)
    assert r['cells']['old:B22']['means']['sample_joint']['pair_ratio'] is None
    assert any(e['domains']['sample_own']['pair_ratio'] is not None for e in r['cells']['old:B22']['inventories'])
    assert r['cells']['old:B22']['undefined']['sample_own']['pair_ratio']  # A missing marginal keeps the aggregate undefined.


def test_repetitions_preserve_moments_and_scale_mass():
    a=s.moments([[0,1,1],[1,0,3],[2,8,2]]);b=s.moments([[0,1,7],[1,0,21],[2,8,14]])
    assert {k:v for k,v in a.items() if 'weight' not in k}=={k:v for k,v in b.items() if 'weight' not in k}
    assert b['total_weight']==7*a['total_weight']


def test_source_bin_corruption():
    m,c=fixture();r=s.build(m,c);c['cells']['old:B22']['records'][0]['bins'][0][0]=-1
    with pytest.raises(ValueError):s.verify(m,c,r)


def test_guard_stop():
    m,c=fixture();r=s.build(m,c)
    def stop():raise MemoryError('ceiling')
    with pytest.raises(MemoryError):s.build(m,c,stop)
    with pytest.raises(MemoryError):s.verify(m,c,r,stop)


def test_runner_scope():
    import hsi_v2_b_pair_balance as r
    assert len(r.CODE)==len(r.previous.CODE)+3 and r.LIMITS['new_attempts']==0
