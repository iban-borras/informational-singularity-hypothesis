from copy import deepcopy
from fractions import Fraction as F
import random
import pytest
import hsi_v2_b_assignment_distributions as runner
from tests.test_common_support_bank import row

s=runner.study


def fixture():
    # Both orientations; B22 repeats the low/low class. One overlap excludes
    # a nominal antialigned type pair, so raw products alone would be wrong.
    banks={d:dict(rows=[row(0,3,0),row(1,5,1),row(2,3,1),row(3,5,0)]) for d in s.DEPTHS}
    banks['22']['rows'].append(row(4,3,0))
    banks['23']['rows'][3]['context']['stop_parent']=deepcopy(banks['23']['rows'][2]['context']['stop_parent'])
    for d,bank in banks.items():
        for r in bank['rows']:
            r['ancestry']=dict(anchor_depth=int(d),target=[r['source']['start'],r['source']['stop']],parent=[r['context']['stop_parent'][k] for k in ('start','stop')],route=[],unresolved_beyond_anchor=True)
    matched=s.support.match({d:b['rows'] for d,b in banks.items()})
    catalog=runner.previous.study.prepare(banks,matched,{d:{} for d in s.DEPTHS})
    return banks,matched,catalog


def test_exact_orientations_repetitions_and_parent_overlap():
    b,m,c=fixture();counts=s.count_pairs(c,b,m);a=s.summarize(counts);v=s.verify(b,m,counts,a)
    assert v['physical_pairs_checked']==6 and v['common_signatures']==1
    r=counts['blocks'][0]['signatures'][0]['by_depth']
    assert [s.exact(r[d]['q']) for d in s.DEPTHS]==[F(2,3),F(1),F(1,2)]
    assert r['23']['anti']==0
    assert a['blocks'][0]['trajectories']['peak']==1
    assert len(a['blocks'])==12 and sum(b['status']=='empty-support' for b in a['blocks'])==11


def test_pair_order_and_bank_order_do_not_change_orientation():
    b,m,c=fixture();base=s.count_pairs(c,b,m)
    for d in s.DEPTHS:
        b[d]['rows'].reverse();c['by_depth'][d]['rows'].reverse()
        for block in c['by_depth'][d]['blocks']:
            for sig in block['signatures']:
                sig['pairs'].reverse()
                for pair in sig['pairs']:pair.reverse()
    assert s.count_pairs(c,b,m)==base
    s.verify(b,m,base,s.summarize(base))


@pytest.mark.parametrize('mutation',['bin','q','total','signature','block','summary','tv','decomposition','weights','reaches','coverage'])
def test_checker_rejects_corruption(mutation):
    b,m,c=fixture();counts=s.count_pairs(c,b,m);a=s.summarize(counts);r=counts['blocks'][0]['signatures'][0]
    if mutation=='bin':r['by_depth']['22']['aligned']+=1
    elif mutation=='q':r['by_depth']['22']['q']['numerator']+=1
    elif mutation=='total':r['by_depth']['22']['total']+=1
    elif mutation=='signature':r['material_ids'].reverse()
    elif mutation=='block':counts['blocks'].pop()
    elif mutation=='summary':a['blocks'][0]['by_depth']['22']['modes']['equal']['mean_q']['numerator']+=1
    elif mutation=='tv':a['blocks'][0]['comparisons']['22-23']['modes']['equal']['joint_inventory_orientation_tv']['numerator']+=1
    elif mutation=='decomposition':a['blocks'][0]['comparisons']['22-23']['own_physical_decomposition']['composition']['numerator']+=1
    elif mutation=='weights':r['weights'][0]+=1
    elif mutation=='reaches':r['reaches'][0]+=1
    else:counts['common_signatures']+=1
    with pytest.raises((ValueError,KeyError,IndexError)):s.verify(b,m,counts,a)


def distributions(spec):
    rows=[]
    for triples in spec:
        rows.append(dict(by_depth={d:dict(aligned=a,anti=n-a,total=n,q=s.rational(F(a,n))) for d,(a,n) in zip(s.DEPTHS,triples)}))
    return dict(blocks=[dict(quarter=1,region='copy1',signatures=rows)])


def test_composition_alone_changes_physical_mean():
    c=distributions([[(1,1),(9,9),(1,1)],[(0,9),(0,1),(0,9)]])
    a=s.summarize(c)['blocks'][0];r=a['comparisons']['22-23']
    assert a['trajectories']['constant']==2
    assert s.exact(r['modes']['equal']['delta_mean_q'])==0
    assert s.exact(r['modes']['common_physical']['delta_mean_q'])==0
    assert s.exact(r['modes']['own_physical']['delta_mean_q'])==F(4,5)
    assert s.exact(r['own_physical_decomposition']['assignment'])==0
    assert s.exact(r['own_physical_decomposition']['composition'])==F(4,5)
    assert s.exact(r['own_physical_decomposition']['inventory_marginal_tv'])==F(4,5)


def test_cancellation_is_visible_in_tv_and_common_weights_are_fixed():
    c=distributions([[(0,1),(9,9),(0,1)],[(1,1),(0,1),(1,1)]])
    r=s.summarize(c)['blocks'][0]['comparisons']['22-23']
    assert s.exact(r['modes']['equal']['delta_mean_q'])==0
    assert s.exact(r['modes']['equal']['joint_inventory_orientation_tv'])==1
    assert s.exact(r['modes']['common_physical']['delta_mean_q'])==F(4,7)
    assert s.exact(r['modes']['common_physical']['joint_inventory_orientation_tv'])==1


@pytest.mark.parametrize('values,expected',[([0,0,0],'constant'),([0,0,1],'nondecreasing'),([0,1,1],'nondecreasing'),
    ([1,1,0],'nonincreasing'),([1,0,0],'nonincreasing'),([0,1,0],'peak'),([1,0,1],'valley')])
def test_trajectory_partition(values,expected):assert s.trajectory(values)==expected


def test_empty_domain_stays_empty():
    b={d:dict(rows=[]) for d in s.DEPTHS};m=s.support.match({d:[] for d in s.DEPTHS})
    c=runner.previous.study.prepare(b,m,{d:{} for d in s.DEPTHS});counts=s.count_pairs(c,b,m);a=s.summarize(counts)
    assert s.verify(b,m,counts,a)['physical_pairs_checked']==0
    assert all(r['status']=='empty-support' and r['by_depth']=={} for r in a['blocks'])


def test_random_finite_measures_against_explicit_histograms():
    rng=random.Random(614)
    for _ in range(80):
        spec=[]
        for i in range(rng.randrange(1,9)):
            triples=[]
            for d in s.DEPTHS:
                n=rng.randrange(1,20);triples.append((rng.randrange(n+1),n))
            spec.append(triples)
        c=distributions(spec);a=s.summarize(c)['blocks'][0];m=len(spec)
        for mode in s.MODES:
            measures={}
            for j,d in enumerate(s.DEPTHS):
                mass=[1]*m if mode=='equal' else [sum(n for _,n in r) for r in spec] if mode=='common_physical' else [r[j][1] for r in spec]
                measures[d]={(i,k):F(mass[i],sum(mass))*F(positive if k else n-positive,n)
                    for i,r in enumerate(spec) for positive,n in [r[j]] for k in (0,1)}
                assert sum(measures[d].values())==1
            for d,e in s.COMPARISONS:
                tv=sum(abs(measures[e][k]-v) for k,v in measures[d].items())/2
                diff=sum(measures[e][k]-v for k,v in measures[d].items() if k[1]==1)
                r=a['comparisons'][d+'-'+e]['modes'][mode]
                assert s.exact(r['joint_inventory_orientation_tv'])==tv
                assert s.exact(r['delta_mean_q'])==diff


def test_random_interval_joins_against_pair_enumeration():
    rng=random.Random(76291)
    for _ in range(30):
        banks={}
        for d in s.DEPTHS:
            rows=[row(i,rng.choice((3,5,7)),rng.randrange(3)) for i in range(20)]
            for r in rows:
                a=rng.randrange(90);r['context']['stop_parent']=dict(start=a,stop=a+rng.randrange(1,21));r['ancestry']={}
            banks[d]=dict(rows=rows)
        m=s.support.match({d:b['rows'] for d,b in banks.items()})
        c=runner.previous.study.prepare(banks,m,{d:{} for d in s.DEPTHS})
        counts=s.count_pairs(c,banks,m);s.verify(banks,m,counts,s.summarize(counts))


def test_duplicate_physical_pair_is_rejected():
    b,m,c=fixture();pairs=c['by_depth']['22']['blocks'][0]['signatures'][0]['pairs'];pairs.append(pairs[0])
    with pytest.raises(ValueError,match='Unique disjoint'):s.count_pairs(c,b,m)
