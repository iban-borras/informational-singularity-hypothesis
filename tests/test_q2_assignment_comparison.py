from copy import deepcopy
from fractions import Fraction as F
import pytest
import hsi_v2_b_q2_assignment_comparison as runner
from tests.test_q2_provenance_feasibility import fixture as source_fixture

s=runner.study


def fixture():
    m,c,b=source_fixture();f=runner.previous.study.prepare(m,c)
    prior={bank:s.dist.count_pairs(c[bank],b[bank],m[bank]) for bank in ('old','new')}
    matched,retained,saved=s.restrict(f,m,c,prior)
    counts={bank:s.dist.count_pairs(retained[bank],b[bank],matched[bank]) for bank in ('old','new')}
    comparison=s.compare(counts,prior,f['shared_inventory_ids'])
    return b,matched,counts,prior,saved,f['shared_inventory_ids'],comparison


def test_pipeline_uses_exact_predecessor_counts_and_all_cells():
    args=fixture();v=s.verify(*args)
    assert v['common_inventories']==1 and v['physical_pairs_checked']==15
    assert v['additional_identities']==144
    assert all(not x['both_banks'] for x in args[-1]['peak_valley'].values())
    assert len(args[-1]['views'])==4 and len(args[-1]['equal_weight_comparisons'])==4


@pytest.mark.parametrize('field',['shape','prior_shape','mean','restriction','flag','cross_delta','cross_tv','direction','inventory','count','saved','weight_scope'])
def test_verifier_rejects_corrupted_new_contrasts(field):
    b,m,c,p,saved,ids,result=fixture();r=result['views'][0]['modes']['equal'];cross=result['equal_weight_comparisons'][0]['by_depth']['22']
    if field=='shape':r['shape']='peak'
    elif field=='prior_shape':r['prior_shape']='peak'
    elif field=='mean':r['means'][0]['numerator']+=1
    elif field=='restriction':r['support_restriction_delta'][0]['numerator']+=1
    elif field=='flag':result['peak_valley']['equal']['both_banks']=True
    elif field=='cross_delta':cross['delta_mean_q']['numerator']+=1
    elif field=='cross_tv':cross['mean_conditional_tv']['numerator']+=1
    elif field=='direction':cross['increased']+=1
    elif field=='inventory':result['inventory_ids']=[]
    elif field=='count':c['old']['blocks'][0]['signatures'][0]['by_depth']['22']['aligned']+=1
    elif field=='saved':saved['old']['blocks'][0]['signatures'][0]['by_depth']['22']['anti']+=1
    else:result['common_physical_weights']='across all views'
    with pytest.raises((ValueError,KeyError,IndexError)):s.verify(b,m,c,p,saved,ids,result)


def raw_counts(spec):
    return dict(blocks=[dict(quarter=2,region=region,signatures=[dict(by_depth={d:dict(aligned=a,anti=n-a,total=n,q=s.dist.rational(F(a,n))) for d,(a,n) in zip(s.DEPTHS,row)}) for row in rows]) for region,rows in zip(('copy1','copy2'),spec)])


def test_peak_valley_in_both_banks_is_strict_and_checks_each_weight():
    raw=raw_counts([[[(0,2),(2,2),(1,2)]],[[(2,2),(0,2),(1,2)]]]);counts={bank:deepcopy(raw) for bank in ('old','new')}
    result=s.compare(counts,counts,[7])
    assert all(x==dict(old=True,new=True,both_banks=True) for x in result['peak_valley'].values())
    counts['new']['blocks'][0]['signatures'][0]['by_depth']['24'].update(aligned=2,anti=0,q=s.dist.rational(1))
    result=s.compare(counts,counts,[7]);assert all(x==dict(old=True,new=False,both_banks=False) for x in result['peak_valley'].values())
    assert result['views'][2]['modes']['equal']['shape']=='nondecreasing'


def test_repetitions_can_reverse_shape_without_changing_equal_trajectory():
    # Average of two conditional laws is a peak; changing multiplicities makes a valley.
    spec=[[[(9,10),(9,10),(9,10)],[(0,1),(1,10),(0,1)]],[[(1,1),(0,1),(1,1)],[(1,1),(0,1),(1,1)]]]
    counts={bank:raw_counts(spec) for bank in ('old','new')};result=s.compare(counts,counts,[1,2]);v=result['views'][0]
    assert v['modes']['equal']['shape']==v['modes']['common_physical']['shape']=='peak'
    assert v['modes']['own_physical']['shape']=='valley'
    assert result['peak_valley']['equal']['both_banks'] and not result['peak_valley']['own_physical']['both_banks']


def test_support_restriction_and_local_common_weights_are_explicit():
    spec=[[[(1,1),(1,1),(1,1)],[(0,1),(0,1),(0,1)]],[[(1,1),(1,1),(1,1)],[(0,1),(0,1),(0,1)]]]
    prior={bank:raw_counts(spec) for bank in ('old','new')};counts=deepcopy(prior)
    for block in counts['new']['blocks']:
        for d in s.DEPTHS:block['signatures'][0]['by_depth'][d].update(aligned=9,total=9)
    result=s.compare(counts,prior,[1,2])
    assert all(s.dist.exact(x)==F(1,2) for x in result['views'][2]['modes']['equal']['means'])
    assert all(s.dist.exact(x)==F(9,10) for x in result['views'][2]['modes']['common_physical']['means'])
    assert all(s.dist.exact(x)==F(1,2) for x in result['views'][0]['modes']['common_physical']['means'])
    for bank in counts:
        for block in counts[bank]['blocks']:block['signatures']=block['signatures'][:1]
    result=s.compare(counts,prior,[1]);assert result['views'][0]['prior_inventories']==2
    assert all(s.dist.exact(x)==F(1,2) for x in result['views'][0]['modes']['equal']['support_restriction_delta'])


def test_literal_identity_survives_local_reindexing_and_reordered_prior_signatures():
    m,c,b=source_fixture();f=runner.previous.study.prepare(m,c)
    for bank in ('old','new'):
        m[bank]['catalog']['words'].reverse();n=len(m[bank]['catalog']['words'])
        for block in m[bank]['blocks']:
            for sig in block['common_signatures']:sig['material_ids']=[n-1-i for i in sig['material_ids']]
        for group in c[bank]['by_depth'].values():
            for block in group['blocks']:
                for sig in block['signatures']:sig['material_ids']=[n-1-i for i in sig['material_ids']]
    prior={bank:s.dist.count_pairs(c[bank],b[bank],m[bank]) for bank in ('old','new')}
    for bank in prior:
        for block in prior[bank]['blocks']:block['signatures'].reverse()
    matched,retained,saved=s.restrict(f,m,c,prior);counts={bank:s.dist.count_pairs(retained[bank],b[bank],matched[bank]) for bank in ('old','new')}
    assert s.verify(b,matched,counts,prior,saved,f['shared_inventory_ids'],s.compare(counts,prior,f['shared_inventory_ids']))['physical_pairs_checked']==15


def test_adapter_rejects_a_changed_frozen_pair():
    m,c,b=source_fixture();f=deepcopy(runner.previous.study.prepare(m,c))
    prior={bank:s.dist.count_pairs(c[bank],b[bank],m[bank]) for bank in ('old','new')}
    f['cells'][0]['signatures'][0]['pairs'][0].reverse()
    with pytest.raises(ValueError,match='frozen B6ch pair'):s.restrict(f,m,c,prior)
