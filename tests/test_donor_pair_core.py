from copy import deepcopy
from fractions import Fraction as F
import pytest
from v2.predictive_growth import donor_pair_core as s
from v2.predictive_growth import coefficient_alignment as alignment


def bins(polys,table):
    return [[p['constant']+sum(k*table[g][c] for g,c,k in p['linear'])+sum(k*table[g][c]*table[h][d] for g,c,h,d,k in p['quadratic']) for p in pair] for pair in polys]


def attach(saved,tables):
    pilots={b:{} for b in s.BANKS};ids=[x['id'] for x in saved['inventories']]
    for c in saved['cells']:
        c['original_bins']=bins(c['polynomials'],c['original_table']);records=[]
        for j,t in enumerate(tables):
            bs=bins(c['polynomials'],t);lost=[i for i,pair in zip(ids,bs) if not sum(pair)]
            value=str(sum((F(b,a+b) for a,b in bs),F())/len(ids)) if not lost else None
            records.append(dict(index=j,table=deepcopy(t),bins=bs,lost_support_inventory_ids=lost,score=value))
        pilots[c['bank']][c['depth']]=dict(status='completed',inventory_ids=ids,planned_attempts=len(records),records=records,directed=False,top_up=False,original_inserted=False)
    return saved,alignment.build(saved),pilots


def fixture(tables=None,original=None):
    polys=[[dict(constant=0,linear=[],quadratic=[[0,0,1,1,1]]),dict(constant=0,linear=[],quadratic=[[0,1,1,0,1]])],
           [dict(constant=0,linear=[],quadratic=[[0,1,1,1,1]]),dict(constant=0,linear=[],quadratic=[[0,0,1,0,1]])]]
    cells=[]
    for b in s.BANKS:
        for d in s.DEPTHS:
            ps=deepcopy(polys)
            if (b,d) not in [('old','22'),('new','22'),('new','23')]:ps[1][0]['linear']=[[0,0,2]]
            cells.append(dict(bank=b,depth=d,contents=['a','b'],classes=[dict(path=[[2,3,1,True]],members=[0,1]),dict(path=[[2,4,3,False]],members=[2,3])],original_table=deepcopy(original or [[1,1],[1,1]]),polynomials=ps))
    saved=dict(status='completed',inventories=[dict(id=251),dict(id=412)],cells=cells)
    return attach(saved,tables or [[[1,1],[1,1]],[[1,1],[1,1]],[[2,0],[0,2]],[[0,2],[2,0]]])


def test_support_nesting_repetitions_and_score_selection_identity():
    saved,a,p=fixture();r=s.build(saved,a,p);v=s.verify(saved,a,p,r);c=r['cells']['old:B23']
    assert c['full_support']==3 and c['core_support']==2 and c['newly_lost_indices']==[2]
    assert c['means']['core']=='1/2' and c['means']['full']=='1/4'
    assert F(c['means']['score_change'])+F(c['means']['selection_change'])==F(c['means']['total_change'])
    assert c['original_comparison']==dict(below=0,equal=2,above=0,percentile_interval=['0','1'])
    assert v['records_checked']==24 and v['zero_linear_controls']==['old:B22','new:B22','new:B23']


def test_value_change_without_selection_change():
    saved,a,p=fixture([[[1,1],[1,1]]]);r=s.build(saved,a,p);s.verify(saved,a,p,r)
    assert r['cells']['old:B23']['means']['selection_change']=='0'
    assert r['cells']['old:B23']['means']['score_change']=='1/8'


def test_no_core_support_stays_undefined():
    saved,a,p=fixture([[[2,0],[0,2]]],original=[[2,0],[0,2]]);r=s.build(saved,a,p);s.verify(saved,a,p,r)
    c=r['cells']['old:B23'];assert c['full_support']==1 and c['core_support']==0
    assert c['means']['core'] is None and c['means']['original_core'] is None and c['original_comparison'] is None
    assert r['strict_b23_peak']['old']['core'] is None


def test_zero_linear_hard_controls():
    saved,a,p=fixture();r=s.build(saved,a,p);s.verify(saved,a,p,r)
    for label in ('old:B22','new:B22','new:B23'):
        c=r['cells'][label];assert c['full_support']==c['core_support']
        assert all(c['means'][k]=='0' for k in ('score_change','selection_change','total_change'))
        b,d=label.split(':B');assert [x['bins'] for x in c['records']]==[x['bins'] for x in p[b][d]['records']]


def test_permuted_source_coordinates():
    saved,_,_=fixture()
    c=saved['cells'][0];c['classes'].reverse()
    for pair in c['polynomials']:
        for poly in pair:
            poly['quadratic']=[[1-g,w,1-h,v,k] for g,w,h,v,k in poly['quadratic']]
    saved,a,p=attach(saved,[[[1,1],[1,1]],[[2,0],[0,2]]]);r=s.build(saved,a,p);s.verify(saved,a,p,r)
    assert r['cells']['old:B22']['means']['core']=='1/2'
    assert r['cells']['old:B22']['records'][1]['bins'][0]==[0,4]


@pytest.mark.parametrize('bad',['bin','score','loss','support','indices','mean','original','rank','profile','peak','edge','scope'])
def test_result_corruption_rejected(bad):
    saved,a,p=fixture();r=s.build(saved,a,p);c=r['cells']['old:B23']
    if bad=='bin':c['records'][0]['bins'][0].reverse();c['records'][0]['bins'][0][0]+=1
    elif bad=='score':c['records'][0]['score']='0'
    elif bad=='loss':c['records'][2]['lost_support_inventory_ids']=[]
    elif bad=='support':c['core_support']+=1
    elif bad=='indices':c['newly_lost_indices']=[3]
    elif bad=='mean':c['means']['core']='0'
    elif bad=='original':c['original_bins'][0][0]+=1
    elif bad=='rank':c['original_comparison']['equal']=1
    elif bad=='profile':r['profiles']['old']['core'][1]='0'
    elif bad=='peak':r['strict_b23_peak']['old']['core']=True
    elif bad=='edge':r['edges']['old']['23-22']['core']='1'
    else:r['physical_intervention']=True
    with pytest.raises(ValueError):s.verify(saved,a,p,r)


@pytest.mark.parametrize('bad',['margin','saved-bin','saved-score','saved-loss','directed','negative-L','nonshared-Q'])
def test_source_integrity(bad):
    saved,a,p=fixture();r=s.build(saved,a,p);row=p['old']['23']['records'][0]
    if bad=='margin':row['table'][0][0]+=1
    elif bad=='saved-bin':row['bins'][0][0]+=1
    elif bad=='saved-score':row['score']='0'
    elif bad=='saved-loss':row['lost_support_inventory_ids']=[251]
    elif bad=='directed':p['old']['23']['directed']=True
    elif bad=='negative-L':saved['cells'][1]['polynomials'][1][0]['linear'][0][-1]=-2
    else:a['models'][1]['polynomials'][0][0]['quadratic'][0][-1]=2
    with pytest.raises(ValueError):s.verify(saved,a,p,r)


def test_independent_verifier_and_budget(monkeypatch):
    saved,a,p=fixture();r=s.build(saved,a,p)
    def stop(*args,**kwargs):raise MemoryError('ceiling')
    with pytest.raises(MemoryError):s.build(saved,a,p,stop)
    with pytest.raises(MemoryError):s.verify(saved,a,p,r,stop)
    monkeypatch.setattr(s,'build',stop);monkeypatch.setattr(s,'score',stop);assert s.verify(saved,a,p,r)['producer_reused'] is False


def test_runner_scope():
    import hsi_v2_b_donor_pair_core as r
    assert len(r.CODE)==len(r.previous.CODE)+3 and r.LIMITS['new_attempts']==0 and r.LIMITS['saved_attempts']==49152


def cost_fixture():
    cells=[];ids=list(range(20));table=[[1]*8 for _ in range(5)]
    for b in s.BANKS:
        for d in s.DEPTHS:
            polys=[]
            for i in ids:
                g=i%5;h=(g+1)%5;c=i%8;e=(c+1)%8
                polys.append([dict(constant=0,linear=[[g,c,3]] if i==19 and (b,d) not in [('old','22'),('new','22'),('new','23')] else [],quadratic=[[g,c,h,e,1]]),dict(constant=0,linear=[],quadratic=[[g,e,h,c,1]])])
            cells.append(dict(bank=b,depth=d,contents=[str(i) for i in range(8)],classes=[dict(path=[[2,i+3,i+1,True]],members=list(range(8))) for i in range(5)],original_table=deepcopy(table),polynomials=polys))
    return attach(dict(status='completed',inventories=[dict(id=i) for i in ids],cells=cells),[table]*8192)
