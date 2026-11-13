from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
import pytest
from tests.test_assignment_control_feasibility import row,cell,bins
from tests.test_pair_denominator_relaxation import made,negative,useful,reusable
from v2.predictive_growth import compatible_assignment_family as s


def proportional():
    rows=[row(0,3,0),row(1,3,0),row(2,5,0),row(3,5,1),row(4,5,2)]
    rows[2]['context']['path'][-1]['parent']['rank']+=1;rows[2]['context']['path'][-1]['other_max_rank']+=1
    return cell(rows,donors=['r0','r1','r2'])


def build(c,pair):
    cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert,pair)
    proof=json.loads(json.dumps(s.enumerate_tables(p,seconds=3)));s.verify(c,cert,pair,proof)
    result=s.family(p,proof);s.verify_multiplicities(c,cert,proof,result);return cert,p,proof,result


def test_enumerates_multiple_tables_even_when_every_proportion_is_unchanged():
    c=proportional();pair=tuple(c['inventory_ids']);cert,p,t,r=build(c,pair)
    assert r['table_count']==2 and r['physical_assignment_count']==3
    assert sorted(x['physical_multiplicity'] for x in r['tables'])==[1,2]
    assert {x['physical_mass_fraction'] for x in r['tables']}=={'1/3','2/3'}
    assert all(x['aligned_proportions']==['1','1'] for x in r['tables'])
    assert sum(x['original_table'] for x in r['tables'])==1
    assert all(n['kind']!='association-invariant' for n in t['nodes'])


@pytest.mark.parametrize('factory,pair',[(proportional,(100,101)),(negative,(100,102)),(useful,(100,101)),(reusable,(100,101)),(lambda:made((3,5,7,3,5,7)),(100,101))])
def test_full_physical_enumeration_agrees_with_all_table_fibers(factory,pair):
    c=factory();cert,p,t,r=build(c,pair);groups=[x['members'] for x in cert['classes']];expected=Counter()
    identities=[dict(id=i,words=w,paths=paths) for i,(w,paths) in zip(c['inventory_ids'],c['signatures'])]
    for perm in set(permutations([c['words'][i] for i in c['donors']])):
        words=c['words'][:]
        for i,w in zip(c['donors'],perm):words[i]=w
        rows=deepcopy(c['rows'])
        for x,w in zip(rows,words):x['word']=w;x['features']['W']=c['weights'][w]
        physical,_=bins(rows,identities)
        if not all(sum(x)>0 for x in physical):continue
        if any(sum(a)!=sum(b) for i,a,b in zip(c['inventory_ids'],c['expected'],physical) if i not in pair):continue
        key=tuple(sum(words[i]==w for i in g) for g in groups for w in cert['contents']);expected[key]+=1
    actual={tuple(sum(x['table'],[])):x['physical_multiplicity'] for x in r['tables']}
    assert actual==dict(expected) and r['physical_assignment_count']==sum(expected.values())
    for record in r['tables']:
        words=s.quotient.lift(c['words'],groups,cert['contents'],record['table']);q=s.verify_assignment(c,words,pair)
        assert q['status']=='verified-family-table' and q['after_bins']==record['bins']


def test_zero_support_excluded_but_original_and_other_supported_points_retained():
    c=negative();pair=(100,102);cert,p,t,r=build(c,pair);q=s.verify(c,cert,pair,t)
    assert q['zero_support_boxes']==1 and r['table_count']==1 and r['tables'][0]['original_table']


def test_original_literal_assignment_is_valid_without_a_proportion_change():
    c=useful();pair=tuple(c['inventory_ids']);q=s.verify_assignment(c,c['words'][:],pair)
    assert q['status']=='verified-family-table' and q['changed_ratio_inventory_ids']==[] and q['moves']==[]


def test_missing_physical_certificate_not_silently_accepted():
    c=useful();pair=tuple(c['inventory_ids']);q=s.verify_assignment(c,c['words'][:],pair);missing=q['participants'][0];c['certified'].remove(missing)
    q=s.verify_assignment(c,c['words'][:],pair);assert q['status']=='family-table-needs-certificates' and q['additional_uncertified_ids']==[missing]


@pytest.mark.parametrize('change',['status','removed','bounds','nodes','steps','equation','lower','upper','fraction','variable','pending','false-zero','old-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','solver','table-index','point','drop-table','extra-table','duplicate-table'])
def test_checker_rejects_corrupt_coverage_and_catalog(change):
    c=proportional();pair=(100,101);cert,p,t,r=build(c,pair);root=t['nodes'][0];tight=next(n for n in t['nodes'] if n['steps']);leaf=next(n for n in t['nodes'] if n['kind']=='table')
    if change=='status':t['status']='incomplete'
    elif change=='removed':t['removed_inventories']=[101,100]
    elif change=='bounds':t['bounds'][0][1]+=1
    elif change=='nodes':t['work']['nodes']+=1
    elif change=='steps':t['work']['steps']+=1
    elif change=='equation':tight['steps'][0][0]=999
    elif change=='lower':tight['steps'][0][2]=99
    elif change=='upper':tight['steps'][0][3]=-1
    elif change=='fraction':tight['steps'][0][2]=0.5
    elif change=='variable':tight['steps'][0][1]=999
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
    elif change=='extra-table':t['tables'].append(deepcopy(t['tables'][0]))
    else:t['tables'][1]=t['tables'][0][:]
    with pytest.raises(ValueError):s.verify(c,cert,pair,t)


@pytest.mark.parametrize('change',['weight','sum','fraction','equal','original','table','id','count','inferential'])
def test_multiplicity_checker_rejects_corruption(change):
    c=proportional();cert,p,t,r=build(c,(100,101));a=r['tables'][0]
    if change=='weight':a['physical_multiplicity']+=1
    elif change=='sum':r['physical_assignment_count']+=1
    elif change=='fraction':a['physical_mass_fraction']='1'
    elif change=='equal':a['equal_table_fraction']='1'
    elif change=='original':a['original_table']=not a['original_table']
    elif change=='table':a['table'][0][0]+=1
    elif change=='id':a['table_id']=999
    elif change=='count':r['table_count']+=1
    else:r['inferential_null']=True
    with pytest.raises(ValueError):s.verify_multiplicities(c,cert,t,r)


def test_independent_checkers_do_not_reuse_producer_algorithms(monkeypatch):
    c=proportional();pair=(100,101);cert,p,t,r=build(c,pair)
    def fail(*a,**k):raise AssertionError('Producer algorithm called')
    for name in ('prepare','enumerate_tables','family','signed_interval','factorial'):monkeypatch.setattr(s,name,fail)
    for name in ('prepare','prove','interval','isolate','narrowed'):monkeypatch.setattr(s.prior,name,fail)
    assert s.verify(c,cert,pair,t)['table_leaves']==2
    assert s.verify_multiplicities(c,cert,t,r)['physical_assignment_count']==3


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':0},{'attempt_limit':0},{'depth_limit':0},{'table_limit':1},{'seconds':-1}])
def test_limits_leave_catalog_incomplete_and_forbid_normalization(kwargs):
    c=proportional();cert,p,_,_=build(c,(100,101));t=s.enumerate_tables(p,**kwargs)
    assert t['status']=='incomplete' and t['reason']
    with pytest.raises(ValueError):s.verify(c,cert,(100,101),t)
    with pytest.raises(ValueError,match='partial catalog'):s.family(p,t)


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':1},{'table_limit':1}])
def test_checker_resource_limits(kwargs):
    c=proportional();cert,p,t,r=build(c,(100,101))
    with pytest.raises(ValueError):s.verify(c,cert,(100,101),t,**kwargs)


def test_progress_and_fixed_runner_scope():
    import hsi_v2_b_compatible_assignment_family as runner
    c=proportional();cert=s.quotient.build(c);p=s.prepare(c,cert,(100,101));seen=[];replayed=[]
    t=s.enumerate_tables(p,notify=seen.append);s.verify(c,cert,(100,101),t,notify=lambda a,b:replayed.append((a,b)))
    assert seen==list(range(1,len(t['nodes'])+1)) and replayed[-1]==(len(t['nodes']),len(t['nodes']))
    assert runner.REMOVED==(60,412) and runner.LIMITS['seconds']==900 and runner.LIMITS['producer_seconds']==600
    assert runner.AUTH.exists() and runner.PLAN.exists() and runner.PREPARATION.exists()
