from copy import deepcopy
from itertools import permutations
import json
import pytest
from tests.test_assignment_control_feasibility import row,cell,bins
from v2.predictive_growth import structural_equivalence as s


def four():return cell([row(0,3,0),row(1,3,0),row(2,5,1),row(3,5,1)])


def check(c):
    r=json.loads(json.dumps(s.build(c)));v=s.verify(c,r)
    assert v['polynomials_checked']==2*len(c['signatures']) and not v['producer_reused']
    return r


def test_two_classes_and_quotient_preserves_four_slot_counterexample():
    c=four();r=check(c);groups=[x['members'] for x in r['classes']]
    assert groups==[[0,1],[2,3]] and r['metrics']['physical_assignment_entries']==8 and r['metrics']['class_count_entries']==4
    assert r['metrics']['permutation_group_order']==4 and r['metrics']['original_orbit_size']==1 and r['metrics']['all_physical_content_assignments']==6
    table=list(reversed(r['original_table']));assignment=s.lift(c['words'],groups,r['contents'],table)
    assert assignment==c['words'][2:]+c['words'][:2] and s.evaluate(r['polynomials'],table)==[[4,0]] and c['expected']==[[0,4]]


def test_different_fixed_neighbours_prevent_path_only_merge():
    rows=[row(0,3,0),row(1,5,0),row(2,7,1)]
    rows[2]['source']=dict(start=25,stop=25+len(rows[2]['word']));rows[2]['context']['stop_parent']=dict(start=0,stop=80)
    c=cell(rows,donors=['r0','r1']);r=check(c)
    assert len(r['classes'])==2 and c['paths'][c['donors'][0]]==c['paths'][c['donors'][1]]
    assert r['adjacency'][c['donors'][0]]!=r['adjacency'][c['donors'][1]]


def test_same_reach_but_different_full_path_not_merged():
    rows=[row(0,3,0),row(1,3,0),row(2,5,1)]
    rows[1]['context']['path'][0]['parent']['rank']+=1;rows[1]['context']['path'][0]['other_max_rank']+=1
    c=cell(rows);r=check(c);assert len(r['classes'])==3 and r['adjacency'][0]==r['adjacency'][1]


def test_partition_ignores_current_contents():
    c=four();before=s.partition(c)
    c['words'].reverse()
    assert s.partition(c)==before


def test_duplicate_contents_make_orbit_sizes_nonuniform():
    c=cell([row(0,3,0),row(1,5,0),row(2,3,1),row(3,5,1)]);r=check(c);groups=[g['members'] for g in r['classes']]
    canonical={tuple(s.lift(c['words'],groups,r['contents'],s.project(list(a),groups,r['contents']))) for a in set(permutations(c['words']))}
    assert len(canonical)==3 and r['metrics']['original_orbit_size']==4
    assert r['metrics']['all_physical_content_assignments']/r['metrics']['permutation_group_order']!=len(canonical)


def mixed():
    rows=[row(0,3,0),row(1,5,0),row(2,3,1),row(3,5,1),row(4,3,2),row(5,5,3)]
    return cell(rows,donors=['r0','r1','r2','r3'])


def test_constant_linear_and_quadratic_parts_present():
    r=check(mixed());parts=[p for pair in r['polynomials'] for p in pair]
    assert any(p['constant'] for p in parts) and any(p['linear'] for p in parts) and any(p['quadratic'] for p in parts)


def test_all_small_assignments_project_lift_and_count_identically():
    c=cell([row(0,3,0),row(1,5,0),row(2,3,1),row(3,7,1),row(4,5,2),row(5,7,2),row(6,3,3)],donors=[f'r{i}' for i in range(6)])
    r=check(c);groups=[g['members'] for g in r['classes']];identities=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
    for perm in sorted(set(permutations(c['words'][:6]))):
        assignment=list(perm)+c['words'][6:];table=s.project(assignment,groups,r['contents']);canonical=s.lift(c['words'],groups,r['contents'],table)
        counts=[]
        for words in (assignment,canonical):
            rows=deepcopy(c['rows'])
            for row_,word in zip(rows,words):row_['word']=word;row_['features']['W']=c['weights'][word]
            counts.append(bins(rows,identities)[0])
        assert counts[0]==counts[1]==s.evaluate(r['polynomials'],table)


@pytest.mark.parametrize('change',['adjacency','merge','split','members','ids','path','contents','class-counts','table','canonical','constant','linear','quadratic','original','orbit','group-order','all-assignments','entries','scope'])
def test_checker_rejects_corrupted_certificate(change):
    c=mixed();r=s.build(c)
    if change=='adjacency':r['adjacency'][0]=[]
    elif change=='merge':r['classes'][0]['members'].extend(r['classes'].pop()['members'])
    elif change=='split':
        record=deepcopy(r['classes'][0]);i=r['classes'][0]['members'].pop();record['members']=[i];r['classes'].insert(1,record)
    elif change=='members':r['classes'][0]['members'].pop()
    elif change=='ids':r['row_ids'][0]='other'
    elif change=='path':r['classes'][0]['path'][0][0]+=1
    elif change=='contents':r['contents'].reverse()
    elif change=='class-counts':r['classes'][0]['content_counts'][0]+=1
    elif change=='table':r['original_table'][0]=r['original_table'][0][::-1]+[1]
    elif change=='canonical':r['canonical_assignment'][0]='wrong'
    elif change in ('constant','linear','quadratic'):
        p=next(p for pair in r['polynomials'] for p in pair if p[change])
        if change=='constant':p[change]+=1
        else:p[change][0][-1]+=1
    elif change=='original':r['original_bins'][0][0]+=1
    elif change=='orbit':r['metrics']['original_orbit_size']+=1
    elif change=='group-order':r['metrics']['permutation_group_order']+=1
    elif change=='all-assignments':r['metrics']['all_physical_content_assignments']+=1
    elif change=='entries':r['metrics']['class_count_entries']+=1
    else:r['solver_executed']=True
    with pytest.raises(ValueError):s.verify(c,r)


def test_checker_independent_of_construction(monkeypatch):
    c=mixed();r=s.build(c)
    def fail(*a,**k):raise AssertionError('producer reused')
    for name in ('build','partition','polynomials','project','lift','evaluate'):monkeypatch.setattr(s,name,fail)
    assert s.verify(c,r)['verdict']=='verified-structural-equivalence-quotient'


@pytest.mark.parametrize('bad',['capacity','multiplicity','fraction','shape'])
def test_lift_enforces_integer_margins(bad):
    c=four();r=s.build(c);groups=[g['members'] for g in r['classes']];table=deepcopy(r['original_table'])
    if bad=='capacity':table[0][0]+=1
    elif bad=='multiplicity':table[1]=table[0][:]
    elif bad=='fraction':table[0]=[1.5,0.5]
    else:table.pop()
    with pytest.raises(ValueError):s.lift(c['words'],groups,r['contents'],table)


def test_certificate_needs_all_donors_certified():
    c=four();r=s.build(c);c['certified'].remove('r0')
    with pytest.raises(ValueError,match='certified'):s.verify(c,r)


def test_adjacency_limit_and_overlapping_target_guard():
    c=four();r=s.build(c)
    with pytest.raises(ValueError,match='ceiling'):s.verify(c,r,entry_limit=1)
    c['rows'][1]['source']=deepcopy(c['rows'][0]['source'])
    with pytest.raises(ValueError,match='Disjoint'):s.build(c)
