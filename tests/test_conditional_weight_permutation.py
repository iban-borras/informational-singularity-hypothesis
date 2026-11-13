from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations,permutations,product
from math import factorial,prod
import json
import pytest
import hsi_v2_b_conditional_weight_permutation as runner
import hsi_v2_b_conditional_weight_permutation_readout as checker

study=runner.study


def rows(values,reaches,quarters=None):
    return [dict(id=str(i),quarter=0 if quarters is None else quarters[i],W=v,Z=v//2,R=r,blocks=['1'*(v//2),'0'*(v-v//2)]) for i,(v,r) in enumerate(zip(values,reaches))]


def certificate():
    reaches=[3,0,0,1,0,0,0,1,0,1,0,4,1,1,1,1];slots=[]
    for i,r in enumerate(reaches):
        block='1'*(i%3)+'0'*(i%4+1);slots.append(dict(id=f's{i:02d}',quarter=i//4,reach=r,termination='subordinate',blocks=[block,'0'],
            features=dict(rank=2,bottom=1,children=1,child_ones=0,value=0,W=len(block)+2,Z=block.count('1'))))
    return dict(status='certified-original-cohort',historical_exchange_executed=False,slots=slots)


@pytest.mark.parametrize('values,reaches',[
    ([1,2,2,4],[0,1,0,3]),([1,2,3,4,5,6],[0,0,1,1,3,4]),([2,2,4,4,5,5],[0,0,1,1,3,4]),
    ([1],[0]),([1,2,3,4],[2,2,2,2]),([3,3,3,3],[0,1,2,3])])
def test_exact_quotient_against_every_labelled_permutation_and_null_calibration(values,reaches):
    r=rows(values,reaches);result=study.enumerate_reaches(r);factor=result['cardinality']['reach_alias_factor']
    for k in ('W','Z'):
        raw=checker.raw_hist([x[k] for x in r],reaches);h=study.unpack(result['histograms'][k]);assert raw==Counter({s:c*factor for s,c in h.items()})
        d=study.describe(result['histograms'][k],r,k);mean,var=study.reference_moments(r,k);assert d['mean']==study.rational(mean) and d['variance']==study.rational(var)
        # Exact known-null fixture: enumerate every labelled draw and evaluate its scalar inclusive rank.
        total=sum(raw.values());cdf={s:Fraction(sum(c for t,c in raw.items() if t<=s),total) for s in raw}
        for alpha in {Fraction(0),Fraction(1,100),Fraction(1,20),Fraction(1,10),Fraction(1,2),Fraction(1),*cdf.values()}:
            assert Fraction(sum(c for s,c in raw.items() if cdf[s]<=alpha),total)<=alpha
        assert study.calibration(result['histograms'][k])['all_attainable_thresholds']==len(raw)


@pytest.mark.parametrize('values',[[1,2,3,4,5,6],[1,1,2,2,4,4,7,7]])
def test_generating_coefficients_against_full_permutations(values):
    k=(len(values)-2)//2;reaches=[0]*k+[1]*k+[3,4]
    result=checker.global_hist(values,reaches);raw=checker.raw_hist(values,reaches)
    assert raw==Counter({s:c*factorial(k)**2 for s,c in result.items()})


@pytest.mark.parametrize('values,k',[([0,0,1,2,2,4],3),([2,3,5],0),([2,3,5],3)])
def test_subset_coefficients_keep_duplicate_multiplicity(values,k):
    assert checker.subset_hist(values,k)==Counter(sum(values[i] for i in c) for c in combinations(range(len(values)),k))


def test_blocked_product_raw_permutations_and_exact_decomposition():
    r=rows([1,2,4,3,5,8],[0,1,2,1,1,3],[0,0,0,1,1,1]);parts=study.groups(r)
    q=[study.enumerate_reaches(x) for x in parts];h=study.unpack(study.convolve([x['histograms']['W'] for x in q]));factor=prod(x['cardinality']['reach_alias_factor'] for x in q)
    raw=Counter(sum(x*y for x,y in zip(a+b,[v['R'] for v in r])) for a,b in product(permutations([1,2,4]),permutations([3,5,8])))
    assert raw==Counter({s:c*factor for s,c in h.items()})
    d=study.decomposition(r,'W');assert d['observed']==42
    assert d['global_mean']==study.rational(Fraction(23*8,6)) and d['within_quarters_mean']==study.rational(Fraction(7*3+16*5,3))
    assert d['S']['original_minus_global']==study.rational(Fraction(42)-Fraction(92,3))


def test_content_aliases_are_not_uniform_distinct_scores():
    r=rows([1,1,2,3],[0,0,1,2]);m=study.cardinality(r)
    assignments=set(permutations(tuple(x['blocks']) for x in r));assert len(assignments)==m['distinct_content_assignments']==12
    h=checker.raw_hist([1,1,2,3],[0,0,1,2]);assert len(set(h.values()))>1 and m['content_alias_factor']==2


def test_inclusive_ties_and_constant_statistic_not_strict_tail():
    h=[dict(score=4,count=9)];p=study.position(h,4)
    assert p['strict_lower']['numerator']==0 and p['inclusive_lower']['numerator']==1 and p['tie_mass']['numerator']==1
    # Strict-tail zero would reject every draw at alpha=.05: it is deliberately not the calibrated scalar.
    assert 9>Fraction(1,20)*9


@pytest.mark.parametrize('bad',[[dict(score=1,count=0)],[dict(score=1,count=2),dict(score=1,count=3)],[dict(score=1,count=-1)]])
def test_invalid_histogram_rejected(bad):
    with pytest.raises(ValueError):study.unpack(bad)


@pytest.mark.parametrize('field',['id','quarter','blocks'])
def test_invalid_original_certificate_rejected(field):
    c=certificate();c['slots'][1][field]={'id':'s00','quarter':3,'blocks':['invalid','0']}[field]
    with pytest.raises(ValueError):study.extract(c)


def test_partition_limit_and_interruption_are_not_completed_negative():
    r=rows(list(range(1,10)),list(range(9)))
    with pytest.raises(study.Limit):study.enumerate_reaches(r+rows([10],[9]))
    def stop():raise study.Limit('fixture interruption')
    with pytest.raises(study.Limit):study.enumerate_reaches(rows([1,2,3],[0,1,2]),stop)


def test_sixteen_slot_producer_separate_checker_and_saved_corruption(tmp_path):
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run);summary=runner.pilot(b,certificate());assert summary['global_reach_partitions']==823680 and summary['within_quarters_reach_partitions']==576
    out=tmp_path/'check';out.mkdir();budget=runner.Budget(out);count=0
    def ck(ok,label):
        nonlocal count
        assert ok,label;count+=1
    result=checker.check(run,budget,ck);assert result['status']=='verified-every-exact-histogram-bin' and count>30
    path=run/'global.json';data=json.loads(path.read_text());data['histograms']['W'][0]['count']+=1;path.write_text(json.dumps(data))
    with pytest.raises(AssertionError,match='Every global bin'):checker.check(run,budget,ck)
