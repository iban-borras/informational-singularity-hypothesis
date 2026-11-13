from copy import deepcopy
from fractions import Fraction as F
import random
import pytest
import hsi_v2_b_inventory_contributions as runner

s=runner.study


def fixture(spec=None,new=None):
    spec=spec or [[(0,1),(1,1),(1,1)],[(1,1),(1,1),(0,1)]];new=spec if new is None else new
    ids=[101+i for i in range(len(spec))];counts={}
    for bank,items in (('old',spec),('new',new)):
        rows=[dict(signature_index=i,by_depth={d:dict(aligned=a,anti=n-a,total=n,q=s.dist.rational(F(a,n))) for d,(a,n) in zip(s.DEPTHS,item)}) for i,item in enumerate(items)]
        counts[bank]=dict(blocks=[dict(quarter=2,region='copy1',signatures=rows)])
    comparison=dict(inventory_ids=ids,analyses={bank:s.dist.summarize(c) for bank,c in counts.items()})
    identities=[dict(id=i,words=[f'{i}a',f'{i}b'],paths=[[[2,3,2,False]],[[2,3,1,True],[3,4,3,False]]]) for i in ids]
    return counts,comparison,identities


def test_aggregate_peak_without_any_individual_peak():
    args=fixture();result=s.build(*args);v=s.verify(*args,result)
    assert v['contributions_checked']==24 and v['sign_cells_checked']==54
    for bank in result['by_bank'].values():
        assert [r['shape'] for r in bank['rows']]==['nondecreasing','nonincreasing']
        steps=bank['summaries']['equal']['steps']
        assert s.dist.exact(steps['22-23']['net'])==F(1,2)
        assert s.dist.exact(steps['23-24']['net'])==-F(1,2)
        assert not bank['summaries']['equal']['groups']['peak']['ids']


def test_complete_cancellation_and_all_nine_sign_cells():
    args=fixture([[(0,1),(1,1),(0,1)],[(1,1),(0,1),(1,1)]]);r=s.build(*args);s.verify(*args,r)
    for step in r['by_bank']['old']['summaries']['equal']['steps'].values():
        assert s.dist.exact(step['positive'])==s.dist.exact(step['negative_magnitude'])==F(1,2)
        assert s.dist.exact(step['net'])==0 and s.dist.exact(step['gross'])==s.dist.exact(step['cancelled_fraction'])==1
    cells=r['between_banks']['equal']['22-23']['sign_matrix'];assert len(cells)==9 and sum(x['count'] for x in cells)==2


def test_pure_composition_has_zero_equal_mass_and_explicit_undefined_fraction():
    args=fixture([[(1,1),(9,9),(1,1)],[(0,9),(0,1),(0,9)]]);r=s.build(*args);s.verify(*args,r)
    for bank in r['by_bank'].values():
        equal=bank['summaries']['equal']['steps']['22-23'];physical=bank['summaries']['own_physical']['steps']['22-23']
        assert equal['cancelled_fraction'] is None and s.dist.exact(equal['gross'])==0 and len(equal['zero_ids'])==2
        assert s.dist.exact(physical['assignment'])==0 and s.dist.exact(physical['composition'])==s.dist.exact(physical['net'])==F(4,5)
        assert bank['summaries']['own_physical']['groups']['constant']['count']==2


def test_cross_bank_reversals_are_not_hidden_by_equal_net():
    old=[[(0,1),(1,1),(0,1)],[(1,1),(0,1),(1,1)]];args=fixture(old,list(reversed(old)))
    r=s.build(*args);s.verify(*args,r);b=r['between_banks']['equal']['22-23']
    assert s.dist.exact(b['net_difference'])==0 and s.dist.exact(b['absolute_difference'])==2
    assert {(c['old_sign'],c['new_sign']) for c in b['sign_matrix'] if c['count']}=={(-1,1),(1,-1)}


@pytest.mark.parametrize('field',['contribution','assignment','composition','weight','q','total','word','shape','id','positive','negative','zero','net','gross','cancel','group','group_ids','matrix','matrix_sum','delta','absolute','missing_mode'])
def test_separate_checker_rejects_altered_contributions_and_partitions(field):
    args=fixture();r=s.build(*args);row=r['by_bank']['old']['rows'][0];part=row['modes']['equal']['steps']['22-23'];summary=r['by_bank']['old']['summaries']['equal']['steps']['22-23'];between=r['between_banks']['equal']['22-23']
    if field in ('contribution','assignment','composition'):part[field]['numerator']+=1
    elif field=='weight':row['modes']['equal']['weights'][0]['numerator']+=1
    elif field=='q':row['q'][0]['numerator']+=1
    elif field=='total':row['totals'][0]+=1
    elif field=='word':row['words']=[]
    elif field=='shape':row['shape']='peak'
    elif field=='id':row['inventory_id']=-1
    elif field=='positive':summary['positive_ids']=[]
    elif field=='negative':summary['negative_ids']=[101]
    elif field=='zero':summary['zero_ids']=[]
    elif field in ('net','gross'):summary[field]['numerator']+=1
    elif field=='cancel':summary['cancelled_fraction']=None
    elif field=='group':r['by_bank']['old']['summaries']['equal']['groups']['peak']['count']+=1
    elif field=='group_ids':r['by_bank']['old']['summaries']['equal']['groups']['peak']['ids']=[101]
    elif field=='matrix':between['sign_matrix'].pop()
    elif field=='matrix_sum':between['sign_matrix'][0]['old_sum']['numerator']+=1
    elif field=='delta':between['deltas'][0]['delta']['numerator']+=1
    elif field=='absolute':between['absolute_difference']['numerator']+=1
    else:row['modes'].pop('own_physical')
    with pytest.raises((ValueError,KeyError,IndexError,TypeError)):s.verify(*args,r)


def test_frozen_aggregate_mismatch_stops_accounting():
    counts,comparison,identities=fixture();r=s.build(counts,comparison,identities);comparison=deepcopy(comparison)
    comparison['analyses']['old']['blocks'][0]['comparisons']['22-23']['modes']['equal']['delta_mean_q']['numerator']+=1
    with pytest.raises(ValueError,match='Frozen B6ci aggregate'):s.verify(counts,comparison,identities,r)


def test_checker_does_not_call_producer(monkeypatch):
    args=fixture();r=s.build(*args)
    def fail(*args,**kwargs):raise AssertionError('Producer called by checker')
    monkeypatch.setattr(s,'build',fail);assert s.verify(*args,r)['status']=='completed'


def test_invalid_integer_bins_or_unbound_probabilities_are_rejected():
    for field in ('aligned','anti','total','q'):
        counts,comparison,identities=fixture();r=s.build(counts,comparison,identities);counts=deepcopy(counts)
        entry=counts['old']['blocks'][0]['signatures'][0]['by_depth']['22']
        if field=='q':entry[field]=s.dist.rational(F(1,2))
        else:entry[field]=-1
        with pytest.raises(ValueError):s.verify(counts,comparison,identities,r)


def test_random_integer_measures_preserve_all_accounting_identities():
    rng=random.Random(20261103)
    for _ in range(25):
        n=rng.randrange(1,8);spec=[]
        for bank in range(2):
            rows=[]
            for i in range(n):
                row=[]
                for d in s.DEPTHS:
                    total=rng.randrange(1,31);row.append((rng.randrange(total+1),total))
                rows.append(row)
            spec.append(rows)
        args=fixture(*spec);r=s.build(*args);assert s.verify(*args,r)['contributions_checked']==12*n
