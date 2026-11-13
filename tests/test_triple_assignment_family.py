from collections import Counter
from copy import deepcopy
from itertools import combinations,permutations
import json
import pytest
from tests.test_pair_denominator_relaxation import made
from tests.test_triple_denominator_feasibility import direct
from tests.test_assignment_family_transfer import MemoryBudget
from v2.predictive_growth import triple_assignment_family as s


def build(weights=(3,3,3,5,5),removed=(100,101,102)):
    c=made(weights);cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert,removed)
    t=json.loads(json.dumps(s.enumerate_tables(p,seconds=2)));s.verify(c,cert,removed,t);f=s.family(p,t);s.verify_multiplicities(c,cert,t,f)
    return c,cert,p,t,f


@pytest.mark.parametrize('weights',[(3,3,3,5,5),(3,3,5,5,7),(3,3,3,5,7),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_all_triple_families_and_masses_match_raw_physical_permutations(weights):
    c=made(weights);cert=s.quotient.build(c);groups=[g['members'] for g in cert['classes']];literal=[]
    for words in set(permutations(c['words'])):
        bins=direct(c,words)
        if all(map(sum,bins)):
            point=tuple(sum(words[i]==word for i in group) for group in groups for word in cert['contents'])
            changed={i for i,a,b in zip(c['inventory_ids'],c['expected'],bins) if sum(a)!=sum(b)};literal.append((point,changed))
    for removed in combinations(c['inventory_ids'],3):
        p=s.prepare(c,cert,removed);t=s.enumerate_tables(p,seconds=2);s.verify(c,cert,removed,t);f=s.family(p,t);s.verify_multiplicities(c,cert,t,f)
        expected=Counter(point for point,changed in literal if changed<=set(removed))
        assert {tuple(sum(row['table'],[])):row['physical_multiplicity'] for row in f['tables']}==dict(expected)
        assert f['physical_assignment_count']==sum(expected.values()) and sum(row['original_table'] for row in f['tables'])==1
        for row in f['tables']:
            words=s.quotient.lift(c['words'],groups,cert['contents'],row['table']);q=s.verify_assignment(c,words,removed)
            assert q['status']=='verified-family-table' and q['after_bins']==row['bins']==direct(c,words)


def test_original_and_unchanged_proportion_tables_are_accepted():
    c,cert,p,t,f=build();q=s.verify_assignment(c,c['words'][:],(100,101,102))
    assert q['status']=='verified-family-table' and q['changed_ratio_inventory_ids']==[]
    assert s.enumerate_tables is s.pair_family.enumerate_tables and s.family is s.pair_family.family
    assert s.verify_multiplicities is s.pair_family.verify_multiplicities
    assert all(n['kind']!='association-invariant' for n in t['nodes'])


@pytest.mark.parametrize('change',['status','removed','bounds','nodes','steps','equation','lower','upper','fraction','pending','false-zero','old-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','solver','table-index','point','drop-table','extra-table','duplicate-table'])
def test_triple_coverage_checker_rejects_corruption(change):
    c,cert,p,t,f=build();root=t['nodes'][0];tight=next(n for n in t['nodes'] if n['steps']);leaf=next(n for n in t['nodes'] if n['kind']=='table')
    if change=='status':t['status']='incomplete'
    elif change=='removed':t['removed_inventories']=[100,101]
    elif change=='bounds':t['bounds'][0][1]+=1
    elif change=='nodes':t['work']['nodes']+=1
    elif change=='steps':t['work']['steps']+=1
    elif change=='equation':tight['steps'][0][0]=999
    elif change=='lower':tight['steps'][0][2]=99
    elif change=='upper':tight['steps'][0][3]=-1
    elif change=='fraction':tight['steps'][0][2]=0.5
    elif change=='pending':leaf['kind']='open'
    elif change=='false-zero':leaf['kind']='zero-support'
    elif change=='old-invariant':root['kind']='association-invariant'
    elif change=='missing-child':root['children'].pop()
    elif change=='duplicate-child':root['children'][1]=root['children'][0]
    elif change=='cycle':root['children'][0]=0
    elif change=='orphan':t['nodes'].append(deepcopy(leaf));t['work']['nodes']+=1
    elif change=='split-cut':root['middle']=99
    elif change=='solver':t['numerical_solver_used']=True
    elif change=='table-index':leaf['table_index']=999
    elif change=='point':t['tables'][leaf['table_index']][0]+=1
    elif change=='drop-table':t['tables'].pop()
    elif change=='extra-table':t['tables'].append(t['tables'][0][:])
    else:t['tables'][1]=t['tables'][0][:]
    with pytest.raises(ValueError):s.verify(c,cert,(100,101,102),t)


def test_checker_is_independent_of_enumerator_and_preparation(monkeypatch):
    c,cert,p,t,f=build()
    def fail(*args,**kwargs):raise AssertionError('Producer called')
    for name in ('prepare','enumerate_tables','family'):monkeypatch.setattr(s,name,fail)
    for name in ('prepare','enumerate_tables','family','signed_interval'):monkeypatch.setattr(s.pair_family,name,fail)
    for name in ('prepare','interval','isolate','narrowed'):monkeypatch.setattr(s.pair_family.prior,name,fail)
    assert s.verify(c,cert,(100,101,102),t)['table_leaves']==len(t['tables'])


def runner_cell():
    c,cert,p,t,f=build()
    return dict(bank='old',depth='22',data=c,certificate=cert,known_points=[p['original_point']])


def test_runner_verifies_every_table_and_known_inclusion():
    import hsi_v2_b_triple_assignment_family as runner
    b=MemoryBudget();c=runner_cell();result=runner.run_cell(b,c,(100,101,102))
    assert result['status']=='verified-complete-supported-family' and result['known_table_inclusion_verified']
    assert result['table_count']>=2 and len(result['physical_checks'])==result['table_count']
    c['known_points'].append([-1]*len(c['known_points'][0]));b=MemoryBudget()
    with pytest.raises(ValueError,match='previously known table'):runner.run_cell(b,c,(100,101,102))
    assert 'old_B22_family.json' not in b.files


def test_partial_family_never_normalized_and_next_cell_can_complete(monkeypatch):
    import hsi_v2_b_triple_assignment_family as runner
    c=runner_cell();b=MemoryBudget();monkeypatch.setitem(runner.LIMITS,'tables',1);result=runner.run_cell(b,c,(100,101,102))
    assert result['status']=='inconclusive-resource' and result['normalized'] is False and 'old_B22_family.json' not in b.files
    monkeypatch.setitem(runner.LIMITS,'tables',10000);c['depth']='23'
    assert runner.run_cell(b,c,(100,101,102))['status']=='verified-complete-supported-family'


def test_missing_physical_certificate_is_explicit():
    import hsi_v2_b_triple_assignment_family as runner
    c=runner_cell();c['data']['certified']=set();result=runner.run_cell(MemoryBudget(),c,(100,101,102))
    assert result['status']=='family-needs-certificates' and not result['all_tables_physically_verified']


def test_fixed_three_cell_scope_and_resource_allocation():
    import hsi_v2_b_triple_assignment_family as runner
    cells=[dict(bank='old',depth=depth,data=dict(inventory_ids=runner.INVENTORIES[:],expected=[[1,1]]*20,donors=list(range(n)),rows=[None]*pool),certificate=dict(classes=[{}]*5,contents=list(range(8)))) for depth,n,pool in [('24',54,101),('22',49,90),('23',51,96)]]
    assert [c['depth'] for c in runner.select_cells(cells)]==['22','23','24']
    assert runner.REMOVED==(60,156,412) and runner.LIMITS['producer_seconds']*3==600
    assert runner.LIMITS['seconds']==900 and runner.LIMITS['rss_bytes']==4<<30 and runner.LIMITS['output_bytes']==128<<20
    with pytest.raises(ValueError):runner.select_cells(cells[:-1])
    with pytest.raises(ValueError):runner.select_cells(cells+[cells[0]])
    cells[0]['data']['donors'].pop()
    with pytest.raises(ValueError):runner.select_cells(cells)
