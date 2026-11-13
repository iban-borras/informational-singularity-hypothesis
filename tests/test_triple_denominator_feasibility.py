from copy import deepcopy
from itertools import combinations,permutations
import json
import pytest
from tests.test_pair_denominator_relaxation import made
from tests.test_denominator_relaxation import assignment
from tests.test_assignment_control_feasibility import bins as raw_bins
from tests.test_assignment_family_transfer import MemoryBudget
from v2.predictive_growth import triple_denominator_feasibility as s


def build(weights=(3,3,3,5,7),triple=(100,101,102)):
    c=made(weights);cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert,triple)
    return c,cert,p,json.loads(json.dumps(s.prove(p,seconds=2)))


def direct(c,words):
    rows=deepcopy(c['rows'])
    for row,word in zip(rows,words):row['word']=word;row['features']['W']=c['weights'][word]
    identities=[dict(id=i,words=words,paths=paths) for i,(words,paths) in zip(c['inventory_ids'],c['signatures'])]
    return raw_bins(rows,identities)[0]


@pytest.mark.parametrize('weights',[(3,3,3,5,5),(3,3,5,5,7),(3,3,3,5,7),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_every_synthetic_triple_matches_complete_raw_physical_permutations(weights):
    c=made(weights);cert=s.quotient.build(c);possible=[]
    for words in set(permutations(c['words'])):
        physical=direct(c,words)
        if all(map(sum,physical)) and any(sum(a)*b[1]-a[1]*sum(b) for a,b in zip(c['expected'],physical)):
            possible.append({i for i,a,b in zip(c['inventory_ids'],c['expected'],physical) if sum(a)!=sum(b)})
    for triple in combinations(c['inventory_ids'],3):
        p=s.prepare(c,cert,triple);t=s.prove(p,seconds=2);expected=any(x<=set(triple) for x in possible)
        assert (t['status']=='control-table')==expected
        if expected:
            w=assignment(c,cert,p,t['witness']);q=s.verify_assignment(c,w,triple)
            assert q['status']=='verified-supported-control' and q['after_bins']==direct(c,w)
        else:assert s.verify(c,cert,triple,t)['verdict']=='verified-no-supported-contrast'


def test_preparation_removes_exactly_three_constraints_and_preserves_inputs():
    c=made((3,3,3,5,7));cert=s.quotient.build(c);before=deepcopy((c,cert));base=s.prior.prepare(c,cert);triple=(100,101,102);p=s.prepare(c,cert,triple)
    assert p['equations']==[e for e in base['equations'] if e['label'][0]!='inventory' or e['label'][1] not in triple]
    assert len(p['released_totals'])==3 and (c,cert)==before and s.prove is s.pair.prove
    for bad in ([],[100],[100,101],[100,100,101],[102,100,101],[100,101,999],[100,101,102,103]):
        with pytest.raises(ValueError):s.prepare(c,cert,bad)


def test_control_need_not_change_every_released_denominator():
    c=made((3,5,7,3,5,7));cert=s.quotient.build(c);found=False
    for triple in combinations(c['inventory_ids'],3):
        p=s.prepare(c,cert,triple);t=s.prove(p,seconds=2)
        if t['status']=='control-table':
            q=s.verify_assignment(c,assignment(c,cert,p,t['witness']),triple)
            if len(q['changed_total_inventory_ids'])<3:found=True;break
    assert found


def test_retained_denominator_change_is_rejected():
    c=made((3,3,3,5,7));triple=(100,101,102);found=False
    for words in set(permutations(c['words'])):
        physical=direct(c,words)
        if sum(physical[-1])!=sum(c['expected'][-1]):
            with pytest.raises(ValueError,match='retained denominators'):s.verify_assignment(c,list(words),triple)
            found=True;break
    assert found


def test_support_loss_is_not_a_useful_control():
    c,cert,p,t=build();assert t['status']=='no-supported-contrast';q=s.verify(c,cert,(100,101,102),t)
    assert q['zero_support_boxes']>0 and t['lost_support_point'] is not None
    words=assignment(c,cert,p,t['lost_support_point']);loss=s.verify_assignment(c,words,(100,101,102),'support-loss');assert loss['lost_support_inventory_ids']
    with pytest.raises(ValueError,match='Full support'):s.verify_assignment(c,words,(100,101,102))


def test_missing_participant_certificate_is_not_accepted():
    c,cert,p,t=build((3,3,3,5,5));words=assignment(c,cert,p,t['witness']);q=s.verify_assignment(c,words,(100,101,102));c['certified'].remove(q['participants'][0])
    assert s.verify_assignment(c,words,(100,101,102))['status']=='supported-control-needs-certificates'


@pytest.mark.parametrize('change',['status','removed','bounds','nodes','steps','equation','lower','upper','fraction','variable','pending','false-zero','false-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','solver','witness'])
def test_negative_checker_rejects_corruption(change):
    c,cert,p,t=build();root=t['nodes'][0];tight=next(n for n in t['nodes'] if n['steps'])
    if change=='status':t['status']='incomplete'
    elif change=='removed':t['removed_inventories']=[100,101,103]
    elif change=='bounds':t['bounds'][0][1]+=1
    elif change=='nodes':t['work']['nodes']+=1
    elif change=='steps':t['work']['steps']+=1
    elif change=='equation':tight['steps'][0][0]=999
    elif change=='lower':tight['steps'][0][2]=99
    elif change=='upper':tight['steps'][0][3]=-1
    elif change=='fraction':tight['steps'][0][2]=0.5
    elif change=='variable':tight['steps'][0][1]=999
    elif change=='pending':root['kind']='open'
    elif change=='false-zero':root['kind']='zero-support'
    elif change=='false-invariant':root['kind']='association-invariant'
    elif change=='missing-child':root['children'].pop()
    elif change=='duplicate-child':root['children'][1]=root['children'][0]
    elif change=='cycle':root['children'][0]=0
    elif change=='orphan':t['nodes'].append(deepcopy(t['nodes'][-1]));t['work']['nodes']+=1
    elif change=='split-cut':root['middle']=99
    elif change=='solver':t['numerical_solver_used']=True
    else:t['witness']=[0]*len(p['bounds'])
    with pytest.raises(ValueError):s.verify(c,cert,(100,101,102),t)


def test_negative_checker_does_not_call_producer_arithmetic(monkeypatch):
    c,cert,p,t=build()
    def fail(*args,**kwargs):raise AssertionError('Producer called')
    for name in ('prepare','prove'):monkeypatch.setattr(s,name,fail)
    for name in ('prepare','prove','signed_interval'):monkeypatch.setattr(s.pair,name,fail)
    for name in ('prepare','prove','interval','isolate','narrowed'):monkeypatch.setattr(s.prior,name,fail)
    assert s.verify(c,cert,(100,101,102),t)['verdict']=='verified-no-supported-contrast'


@pytest.mark.parametrize('limit',[{'node_limit':1},{'step_limit':0},{'attempt_limit':0},{'depth_limit':0},{'seconds':-1}])
def test_limits_leave_case_inconclusive(limit):
    c,cert,p,_=build();t=s.prove(p,**limit);assert t['status']=='incomplete'
    with pytest.raises(ValueError):s.verify(c,cert,(100,101,102),t)


def test_runner_all_eighteen_extensions_and_common_control(monkeypatch):
    import hsi_v2_b_triple_denominator_feasibility as runner
    assert len(runner.THIRDS)==len(set(runner.TRIPLES))==18
    assert all(set(t)=={60,412,x} for t,x in zip(runner.TRIPLES,runner.THIRDS))
    assert runner.LIMITS['proof_seconds_per_trial']==30 and runner.LIMITS['seconds']==900
    c=made((3,3,3,5,5));c['inventory_ids']=[60,156,412];cert=s.quotient.build(c);p=s.prepare(c,cert,(60,156,412));t=s.prove(p)
    words=assignment(c,cert,p,t['witness']);q=s.verify_assignment(c,words,(60,156,412))
    cell=dict(bank='old',depth='23',data=c,certificate=cert)
    retained=[dict(depth=depth,cell=deepcopy(cell),assignment=words[:],baseline_bins=q['after_bins'],source_path='fixture',source_sha256='fixture') for depth in ('22','24')]
    b=MemoryBudget();result=runner.run_trial(b,cell,156,retained)
    assert result['status']=='verified-supported-control' and result['common_control_verified']
    assert len(b.files['old_B23_add_156_retained_controls.json'])==2
    monkeypatch.setitem(runner.LIMITS,'nodes',1);b=MemoryBudget();result=runner.run_trial(b,cell,156,retained)
    assert result['status']=='inconclusive-resource' and not result['common_control_verified']
    assert 'old_B23_add_156_witness.json' not in b.files


def test_checker_limits_and_progress():
    c,cert,p,t=build();seen=[]
    s.verify(c,cert,(100,101,102),t,notify=lambda a,b:seen.append((a,b)))
    assert seen[-1]==(len(t['nodes']),len(t['nodes']))
    for kwargs in ({'node_limit':1},{'step_limit':1}):
        with pytest.raises(ValueError):s.verify(c,cert,(100,101,102),t,**kwargs)
