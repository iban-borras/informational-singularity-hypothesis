from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations
import pytest
from tests.test_pair_denominator_relaxation import made
from tests.test_triple_denominator_feasibility import direct
from v2.predictive_growth import peak_erasure_feasibility as s


def toy():
    poly=lambda g:dict(constant=0,linear=[[g,0,1]],quadratic=[])
    return dict(inventory_ids=[100],polynomials=[[poly(1),poly(0)]],original_table=[[1,0],[0,1]],row_margins=[1,1],column_margins=[1,1])


def fixed(bins):
    return dict(inventory_ids=list(range(len(bins))),polynomials=[[dict(constant=v,linear=[],quadratic=[]) for v in pair] for pair in bins],
        original_table=[[1]],row_margins=[1],column_margins=[1])


def fixture(weights=(3,3,5,5,3)):
    c=made(weights);cert=s.quotient.build(c);s.quotient.verify(c,cert);return c,cert,s.prepare(c,cert)


def test_unit_moves_preserve_margins_and_have_both_directions():
    p=dict(row_margins=[4,4],column_margins=[4,4]);t=[[2,2],[2,2]]
    results=list(s.neighbours(t));assert len(results)==2 and [x[0][-1] for x in results]==[1,-1]
    assert results[0][1]==[[3,1],[1,3]] and results[1][1]==[[1,3],[3,1]]
    for _,other in results:s.valid_table(p,other)
    assert t==[[2,2],[2,2]]
    assert list(s.neighbours([[1,0],[0,1]]))==[([0,1,0,1,-1],[[0,1],[1,0]])]


def test_prefix_reproducible_without_modifying_original():
    c,cert,p=fixture();before=deepcopy(p);a=s.starts(p);b=s.starts(p)
    assert a==b and p==before and len(a)==32 and a[0]['seed'] is None
    assert [x['seed'] for x in a[1:]]==list(range(2026110401,2026110432))
    for row in a:s.valid_table(p,row['table'])


def test_directed_first_witness_and_unvisited_starts():
    p=toy();result=s.search(p,s.starts(p,4),F(0),seconds=2)
    assert result['status']=='candidate' and result['candidate']['score']=='0'
    assert result['work']['evaluations']==2 and result['work']['accepted_moves']==1
    assert result['starts'][0]['accepted'][0]['move']==[0,1,0,1,-1]
    assert result['unvisited_start_indices']==[1,2,3]
    assert result['negative_proof'] is result['global_optimum_proved'] is result['uniform_sampling'] is False


def test_exact_threshold_not_rounded_percentage():
    p=fixed([[5144,4856]]);initial=s.starts(p,1)
    assert s.search(p,initial,F(21211,43680),seconds=2)['status']=='inconclusive'
    assert s.search(p,initial,F('0.4856'),seconds=2)['status']=='candidate'


def test_zero_support_is_not_a_low_score_witness():
    p=fixed([[0,0],[1,0]]);r=s.search(p,s.starts(p,2),F(1),seconds=2)
    assert r['status']=='inconclusive' and r['candidate'] is None and r['best_supported'] is None
    assert r['starts'][0]['initial']['score'] is None and r['starts'][0]['initial']['partial_score']=='0'
    assert r['starts'][0]['initial']['lost_support_inventory_ids']==[0]


def test_partial_score_divides_by_full_inventory_count():
    p=fixed([[0,0],[1,1]]);m=s.measure(p,p['original_table'])
    assert m['partial_score']=='1/4' and m['score'] is None


def test_local_minimum_is_not_an_impossibility_proof():
    p=fixed([[0,1]]);r=s.search(p,s.starts(p,3),F(1,2),seconds=2)
    assert r['status']=='inconclusive' and r['stop_reason']=='prefix-exhausted'
    assert [x['reason'] for x in r['starts']]==['local-minimum']*3
    assert r['best_supported']['score']=='1' and not r['negative_proof']


@pytest.mark.parametrize('limit,value,reason',[('evaluation_limit',0,'evaluation-limit'),('evaluation_limit',1,'evaluation-limit'),('seconds',0,'producer-time-limit'),('max_moves',0,'prefix-exhausted')])
def test_limits_stay_inconclusive(limit,value,reason):
    p=toy();r=s.search(p,s.starts(p,1),F(0),**{limit:value})
    assert r['status']=='inconclusive' and r['stop_reason']==reason and not r['negative_proof']


def test_later_initial_witness_needs_no_local_moves():
    p=toy();initial=s.starts(p,1)+[dict(index=1,seed=7,table=[[0,1],[1,0]])]
    r=s.search(p,initial,F(0),max_moves=0,seconds=2)
    assert r['status']=='candidate' and r['work']['accepted_moves']==0 and r['work']['starts_entered']==2
    assert r['starts'][0]['reason']=='move-limit' and r['starts'][1]['reason']=='candidate-at-start'


def test_global_guard_failure_propagates():
    def fail():raise RuntimeError('global ceiling')
    p=toy()
    with pytest.raises(RuntimeError,match='global ceiling'):s.search(p,s.starts(p,1),F(0),guard=fail)


@pytest.mark.parametrize('weights',[(3,3,5,5,3),(3,3,3,5,5),(3,3,3,5,7),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_all_supported_small_permutations_physically_recounted(weights):
    c,cert,p=fixture(weights);groups=[g['members'] for g in cert['classes']];checked=0
    for words in sorted(set(permutations(c['words']))):
        physical=direct(c,words);table=s.quotient.project(words,groups,cert['contents']);m=s.measure(p,table)
        assert m['bins']==physical
        if all(map(sum,physical)):
            expected=sum((F(x[1],sum(x)) for x in physical),F())/len(physical)
            w=s.verify_candidate(c,cert,m,expected)
            assert w['status']=='verified-peak-erasing-assignment' and w['score']==str(expected) and w['target_minus_score']=='0'
            assert w['certificate']['after_bins']==physical and not w['certificate']['lost_support_inventory_ids'];checked+=1
            if expected>0:
                with pytest.raises(ValueError,match='threshold'):s.verify_candidate(c,cert,m,expected-F(1,100000))
        else:
            assert m['score'] is None
            with pytest.raises(ValueError,match='Full support'):s.verify_candidate(c,cert,m,F(1))
    assert checked>0


def test_search_witness_matches_direct_literal_recount():
    c,cert,p=fixture();target=sum((F(x[1],sum(x)) for x in c['expected']),F())/len(c['expected'])
    r=s.search(p,s.starts(p,8),target,seconds=2);assert r['candidate'] is not None
    w=s.verify_candidate(c,cert,r['candidate'],target);assert w['certificate']['after_bins']==direct(c,w['assignment'])


@pytest.mark.parametrize('change',['table-size','negative','fraction','bool','margins','bins','score','partial','lost'])
def test_candidate_corruptions_rejected(change):
    c,cert,p=fixture();m=s.measure(p,p['original_table'])
    if change=='table-size':m['table'].pop()
    elif change=='negative':m['table'][0][0]=-1
    elif change=='fraction':m['table'][0][0]=0.5
    elif change=='bool':m['table'][0][0]=True
    elif change=='margins':m['table'][0][0]+=1
    elif change=='bins':m['bins'][0][0]+=1
    elif change=='score':m['score']='0'
    elif change=='partial':m['partial_score']='0'
    else:m['lost_support_inventory_ids']=[100]
    with pytest.raises(ValueError):s.verify_candidate(c,cert,m,F(1))


def test_missing_certificates_are_not_a_verified_witness():
    c,cert,p=fixture();m=s.measure(p,p['original_table']);c['certified']=set()
    w=s.verify_candidate(c,cert,m,F(1))
    assert w['status']=='candidate-needs-certificates' and w['certificate']['additional_uncertified_ids']


def test_physical_recount_does_not_use_quotient_or_search(monkeypatch):
    c,cert,p=fixture()
    def fail(*args,**kwargs):raise AssertionError('Producer called')
    monkeypatch.setattr(s,'search',fail);monkeypatch.setattr(s,'measure',fail);monkeypatch.setattr(s.quotient,'evaluate',fail)
    assert s.verify_assignment(c,c['words'])['after_bins']==c['expected']
