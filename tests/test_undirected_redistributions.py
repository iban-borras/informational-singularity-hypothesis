from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations
import pytest
from tests.test_assignment_control_feasibility import row,cell
from tests.test_pair_denominator_relaxation import made
from tests.test_triple_denominator_feasibility import direct
from v2.predictive_growth import undirected_redistributions as s


def fixture():
    c=cell([row(0,3,0),row(1,5,1)]);cert=s.quotient.build(c);return c,cert


def run(count=24,seed=8):
    c,cert=fixture();r=s.build(c,cert,count,seed,F(1),F(1,2));return c,cert,r


def test_all_attempts_retained_and_prefix_reproduced():
    c,cert,r=run();v=s.verify(c,cert,r,24,8,F(1),F(1,2))
    assert v['attempts_checked']==24 and v['bins_checked']==48
    assert r==s.build(c,cert,24,8,F(1),F(1,2))
    assert r['records'][:12]==s.build(c,cert,12,8,F(1),F(1,2))['records']
    assert len(r['records'])==24 and r['summary']['distinct_physical_assignments']==2
    assert r['original_inserted'] is r['top_up'] is r['directed'] is False


@pytest.mark.parametrize('identity',[False,True])
def test_fresh_original_copy_and_no_forced_original(monkeypatch,identity):
    class Fixed:
        def __init__(self,seed):pass
        def shuffle(self,x):
            if not identity:x.reverse()
    monkeypatch.setattr(s.random,'Random',Fixed)
    c,cert,r=run(4);v=s.verify(c,cert,r,4,8,F(1),F(1,2))
    assert v['full_support']==4
    q=r['summary']['conditional']['original_comparison']
    assert (q['below'],q['equal'],q['above'])==((0,4,0) if identity else (4,0,0))
    assert q['empirical_percentile_interval']==(['0','1'] if identity else ['1','1'])
    assert len({tuple(x['donor_content_indices']) for x in r['records']})==1


def test_no_supported_draws_remain_undefined_without_top_up(monkeypatch):
    class Reverse:
        def __init__(self,seed):pass
        def shuffle(self,x):x.reverse()
    monkeypatch.setattr(s.random,'Random',Reverse)
    c=cell([row(0,3,0),row(1,5,1),row(2,7,1)]);cert=s.quotient.build(c)
    r=s.build(c,cert,7,8,F(1),F(1,2));v=s.verify(c,cert,r,7,8,F(1),F(1,2))
    assert v['full_support']==0 and len(r['records'])==7
    assert all(x['score'] is None and x['lost_support_inventory_ids'] for x in r['records'])
    q=r['summary']['conditional'];assert q['score_distribution']==[]
    assert q['minimum'] is q['maximum'] is q['mean'] is q['quartiles'] is q['at_or_below_b24_fraction'] is None
    assert q['original_comparison']['empirical_percentile_interval'] is None


def test_physical_multiplicities_not_uniform_tables_and_duplicates_retained():
    records=[]
    for j,labels in enumerate(sorted(set(permutations([0,0,1,1,1])))):
        k=labels[:2].count(0)
        records.append(dict(index=j,donor_content_indices=list(labels),table=[[k,2-k],[2-k,1+k]],bins=[[2-k,k]],lost_support_inventory_ids=[],score=str(F(k,2))))
    q=s.summarize(records,[100],F(1),F(1,2));d=q['conditional']
    assert d['score_distribution']==[dict(score='0',count=3),dict(score='1/2',count=6),dict(score='1',count=1)]
    assert d['mean']=='2/5' and d['quartiles']==['0','1/2','1/2']
    assert q['distinct_physical_assignments']==10 and q['distinct_tables']==3
    twice=s.summarize(records+deepcopy(records),[100],F(1),F(1,2))
    assert twice['attempts']==20 and twice['distinct_physical_assignments']==10 and twice['distinct_tables']==3
    assert twice['conditional']['mean']=='2/5' and twice['conditional']['original_comparison']['below']==18


@pytest.mark.parametrize('weights',[(3,3,5,5,3),(3,3,3,5,5),(3,3,3,5,7),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_all_small_literal_permutations_include_support_losses(weights):
    c=made(weights);cert=s.quotient.build(c);groups=[g['members'] for g in cert['classes']]
    for words in sorted(set(permutations(c['words']))):
        words=list(words)
        check=s.physical_recount(c,words);raw=direct(c,words)
        assert check['bins']==raw
        assert check['lost_support_inventory_ids']==[i for i,p in zip(c['inventory_ids'],raw) if not sum(p)]
        table=s.quotient.project(words,groups,cert['contents'])
        assert s.quotient.evaluate(cert['polynomials'],table)==raw


@pytest.mark.parametrize('field',['seed','count','original','threshold','inserted','missing-record','order','labels','recipe','table','bins','lost','score'])
def test_corrupt_sample_rejected(field):
    c,cert,r=run();rec=r['records'][0]
    if field=='seed':r['seed']+=1
    elif field=='count':r['planned_attempts']+=1
    elif field=='original':r['original_score']='0'
    elif field=='threshold':r['b24_threshold']='0'
    elif field=='inserted':r['original_inserted']=True
    elif field=='missing-record':r['records'].pop()
    elif field=='order':rec['index']=5
    elif field=='labels':rec['donor_content_indices'][0]=True
    elif field=='recipe':rec['donor_content_indices'].reverse()
    elif field=='table':rec['table'][0][0]+=1
    elif field=='bins':rec['bins'][0][0]+=1
    elif field=='lost':rec['lost_support_inventory_ids']=[100]
    else:rec['score']='1/3'
    with pytest.raises(ValueError):s.verify(c,cert,r,24,8,F(1),F(1,2))


@pytest.mark.parametrize('field',['attempts','full_support','fraction','loss-hist','loss-inventory','loss-pattern','distinct','distribution','min','mean','quantiles','comparison','percentile','erased'])
def test_corrupt_statistics_rejected(field):
    c,cert,r=run();q=r['summary'];d=q['conditional']
    if field=='attempts':q['attempts']+=1
    elif field=='full_support':q['full_support']-=1
    elif field=='fraction':q['full_support_fraction']='1/2'
    elif field=='loss-hist':q['loss_count_histogram'][0]-=1
    elif field=='loss-inventory':q['loss_by_inventory'][0]['count']+=1
    elif field=='loss-pattern':q['loss_patterns'][0]['count']-=1
    elif field=='distinct':q['distinct_physical_assignments']=24
    elif field=='distribution':d['score_distribution'][0]['count']+=1
    elif field=='min':d['minimum']='1/3'
    elif field=='mean':d['mean']='1/3'
    elif field=='quantiles':d['quartiles']=['1/3']*3
    elif field=='comparison':d['original_comparison']['equal']+=1
    elif field=='percentile':d['original_comparison']['empirical_percentile_interval']=['0','0']
    else:d['at_or_below_b24']+=1
    with pytest.raises(ValueError):s.verify(c,cert,r,24,8,F(1),F(1,2))


def test_threshold_equality_counts_and_ties_are_explicit():
    records=[dict(index=i,donor_content_indices=[i],table=[[i]],bins=[[1,1]],lost_support_inventory_ids=[],score='1/2') for i in range(4)]
    d=s.summarize(records,[100],F(1,2),F(1,2))['conditional']
    assert d['at_or_below_b24']==4 and d['original_comparison']==dict(below=0,equal=4,above=0,empirical_percentile_interval=['0','1'])


def test_pending_certificates_do_not_remove_samples():
    c,cert,r=run();c['certified']=set();v=s.verify(c,cert,r,24,8,F(1),F(1,2))
    assert v['verdict']=='pilot-needs-certificates' and v['attempts_checked']==24 and v['full_support']==24


def test_verifier_independent_of_producer_and_aggregator(monkeypatch):
    c,cert,r=run()
    def fail(*a,**k):raise AssertionError('Producer called')
    monkeypatch.setattr(s,'build',fail);monkeypatch.setattr(s,'summarize',fail);monkeypatch.setattr(s.quotient,'evaluate',fail);monkeypatch.setattr(s.quotient,'project',fail)
    assert s.verify(c,cert,r,24,8,F(1),F(1,2))['verdict']=='verified-undirected-redistributions'


def test_guard_stops_without_partial_completed_pilot():
    c,cert,r=run()
    def stop():raise RuntimeError('budget stop')
    with pytest.raises(RuntimeError,match='budget stop'):s.build(c,cert,24,8,F(1),F(1,2),stop)
    with pytest.raises(RuntimeError,match='budget stop'):s.verify(c,cert,r,24,8,F(1),F(1,2),stop)
