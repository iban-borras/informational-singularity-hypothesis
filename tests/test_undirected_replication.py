from copy import deepcopy
from fractions import Fraction as F
import pytest
from v2.predictive_growth import undirected_replication as c
from v2.predictive_growth import undirected_redistributions as engine


def batch(values,seed):
    records=[]
    for j,value in enumerate(values):
        bins=[[0,0],[1,1]] if value is None else [[F(value).denominator-F(value).numerator,F(value).numerator]]*2
        records.append(dict(index=j,donor_content_indices=[j],table=[[j]],bins=bins,lost_support_inventory_ids=[10] if value is None else [],score=None if value is None else str(F(value))))
    return dict(status='completed',seed=seed,planned_attempts=len(records),inventory_ids=[10,20],donor_ids=['a'],original_score='3/4',b24_threshold='1/2',original_inserted=False,top_up=False,directed=False,records=records,summary=engine.summarize(records,[10,20],F(3,4),F(1,2)))


def pair():return batch(['1/4','1/2','3/4',None],1),batch(['1/4','3/4','3/4','1',None,None],2)


def test_separate_denominators_ties_boundaries_and_exact_differences():
    a,b=pair();r=c.build(a,b);v=c.verify(a,b,r)
    assert v['first_records']==4 and v['second_records']==6
    assert r['second_minus_first']==dict(support_fraction='-1/12',below_fraction='-5/12',equal_fraction='1/6',above_fraction='1/4',peak_fraction='5/12',mean='3/16')
    assert r['first']['original_comparison']['empirical_percentile_interval']==['2/3','1']
    assert r['second']['original_comparison']['empirical_percentile_interval']==['1/4','3/4']
    assert r['first']['original_above_median'] is True and r['second']['original_above_median'] is False
    assert r['first']['majority_retains_peak'] is False and r['second']['majority_retains_peak'] is True
    assert r['loss_by_inventory'][0]==dict(inventory_id=10,first_count=1,second_count=2,first_fraction='1/4',second_fraction='1/3',difference='1/12')
    assert r['pooled'] is r['inferential'] is False


@pytest.mark.parametrize('empty_both',[False,True])
def test_no_supported_scores_are_undefined(empty_both):
    a=batch([None,None] if empty_both else ['1/2'],1);b=batch([None]*3,2);r=c.build(a,b);c.verify(a,b,r)
    assert r['second']['full_support']==0 and r['second']['peak_count']==0
    for key in ('mean','minimum','quartiles','below_fraction','peak_fraction','original_above_median','majority_retains_peak'):assert r['second'][key] is None
    for key in ('below_fraction','equal_fraction','above_fraction','mean','peak_fraction'):assert r['second_minus_first'][key] is None


def test_duplicated_scores_keep_multiplicity():
    a=batch(['1/4','3/4','3/4','3/4'],1);b=batch(['1/4','3/4'],2);r=c.build(a,b);c.verify(a,b,r)
    assert r['first']['mean']=='5/8' and r['second']['mean']=='1/2'
    assert r['first']['equal_fraction']=='3/4' and r['second']['equal_fraction']=='1/2'


@pytest.mark.parametrize('field',['seed','inventory_ids','donor_ids','original_score','b24_threshold','status','planned_attempts','original_inserted','top_up','directed'])
def test_mismatched_scope_rejected(field):
    a,b=pair()
    if field=='seed':b[field]=a[field]
    elif field in ('inventory_ids','donor_ids'):b[field]=list(reversed(b[field]))+['changed']
    elif field in ('original_score','b24_threshold'):b[field]='0'
    elif field=='status':b[field]='incomplete'
    elif field=='planned_attempts':b[field]+=1
    else:b[field]=True
    with pytest.raises(ValueError):c.build(a,b)


@pytest.mark.parametrize('field',['pooled','inferential','original_score','b24_threshold','first','second','delta','loss-count','loss-denominator','loss-order'])
def test_corrupt_comparison_rejected(field):
    a,b=pair();r=c.build(a,b)
    if field in ('pooled','inferential'):r[field]=True
    elif field in ('original_score','b24_threshold'):r[field]='0'
    elif field in ('first','second'):r[field]['peak_fraction']='0'
    elif field=='delta':r['second_minus_first']['mean']='0'
    elif field=='loss-count':r['loss_by_inventory'][0]['second_count']+=1
    elif field=='loss-denominator':r['loss_by_inventory'][0]['second_fraction']='1/2'
    else:r['loss_by_inventory'].reverse()
    with pytest.raises(ValueError):c.verify(a,b,r)


@pytest.mark.parametrize('field',['score','loss','bins'])
def test_saved_bin_disagreement_rejected(field):
    a,b=pair();r=c.build(a,b)
    if field=='score':b['records'][0]['score']='0'
    elif field=='loss':b['records'][-1]['lost_support_inventory_ids']=[]
    else:b['records'][0]['bins'][0][1]+=1
    with pytest.raises(ValueError):c.verify(a,b,r)


def test_verifier_does_not_use_summary_or_producer(monkeypatch):
    a,b=pair();r=c.build(a,b);a['summary']={};b['summary']={}
    def fail(*a,**k):raise AssertionError('Producer used')
    monkeypatch.setattr(c,'row',fail);monkeypatch.setattr(c,'build',fail);monkeypatch.setattr(engine,'summarize',fail)
    assert c.verify(a,b,r)['verdict']=='verified-separate-batch-comparison'


def test_new_runner_keeps_engines_and_bounded_design():
    import hsi_v2_b_undirected_replication as r
    assert r.study is engine and r.study.build is r.previous.study.build and r.study.verify is r.previous.study.verify
    assert r.LIMITS['attempts']==8192 and r.LIMITS['seed']==202611040502
    assert r.LIMITS['seed']!=r.previous.LIMITS['seed']
    for key in ('seconds','rss_bytes','output_bytes','workers','new_source_queries','new_certificates','new_H_calls','global_P_calls'):assert r.LIMITS[key]==r.previous.LIMITS[key]
    assert r.BASE!=r.previous.BASE and r.PLAN.exists() and r.AUTH.exists()
