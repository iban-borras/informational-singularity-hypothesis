from copy import deepcopy
from itertools import permutations,product
import json
import pytest
from tests.test_assignment_control_feasibility import row,cell
from tests.test_assignment_counterexample import four
from tests.test_exact_invariance import balanced,multiple
from tests.test_three_cycle_feasibility import focus
from v2.predictive_growth import denominator_relaxation as s


def branched():return cell([row(i,w,i//2) for i,w in enumerate((3,3,3,5,3))])


def two_moves():return cell([row(0,3,0),row(1,3,0),row(2,5,1)])


def fixed_case(loss=False):
    rows=[row(0,3,0),row(1,5,0),row(2,5,1)] if loss else [row(0,3,0),row(1,3,0),row(2,5,0),row(3,5,1)]
    p=rows[-2]['context']['path'][-1];p['parent']['rank']+=1;p['other_max_rank']+=1
    return focus(cell(rows,donors=[r['id'] for r in rows[:-1]]))


def build(c,removed=None):
    removed=c['inventory_ids'][0] if removed is None else removed
    cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert,removed);proof=json.loads(json.dumps(s.prove(p,seconds=5)))
    return removed,cert,p,proof


def assignment(c,cert,p,point):
    G,K=p['shape'];table=[point[g*K:(g+1)*K] for g in range(G)]
    return s.quotient.lift(c['words'],[x['members'] for x in cert['classes']],cert['contents'],table)


def test_two_slot_control_released_denominator_and_exact_ratios():
    c=two_moves();r,cert,p,proof=build(c);assert proof['status']=='control-table'
    q=s.verify_assignment(c,assignment(c,cert,p,proof['witness']),r)
    assert q['before_bins']==[[0,2]] and q['after_bins']==[[1,0]] and q['cross_products']==[-2]
    assert len(q['moves'])==2 and q['status']=='verified-supported-control' and not q['lost_support_inventory_ids']
    with pytest.raises(ValueError):s.verify(c,cert,r,proof)


def test_proportional_bin_changes_are_not_controls():
    c=fixed_case();r,cert,p,proof=build(c);checked=s.verify(c,cert,r,proof)
    words=c['words'][:];words[0],words[2]=words[2],words[0]
    table=s.quotient.project(words,[x['members'] for x in cert['classes']],cert['contents'])
    assert c['expected']==[[0,2]] and s.quotient.evaluate(cert['polynomials'],table)==[[0,1]]
    assert checked['verdict']=='verified-no-supported-contrast'
    with pytest.raises(ValueError,match='genuine proportion'):s.verify_assignment(c,words,r)


def test_zero_denominator_is_undefined_and_separately_verified():
    c=fixed_case(True);r,cert,p,proof=build(c);words=c['words'][:];words[0],words[1]=words[1],words[0]
    q=s.verify_assignment(c,words,r,'support-loss')
    assert q['after_bins']==[[0,0]] and q['cross_products']==[0] and not q['changed_ratio_inventory_ids']
    assert q['status']=='verified-support-loss' and q['lost_support_inventory_ids']==[r]
    with pytest.raises(ValueError):s.verify_assignment(c,words,r)
    assert proof['lost_support_point'] is None # Root may close without constructing a loss witness.


def test_complete_negative_tree_with_separate_support_loss_point():
    c=branched();r,cert,p,proof=build(c);q=s.verify(c,cert,r,proof)
    assert q['nodes']==3 and q['steps']==12 and q['branches']==1 and q['zero_support_boxes']==1 and q['invariant_leaves']==1
    assert q['support_loss_existence_not_inferred_from_boxes'] and proof['lost_support_point'] is not None
    loss=s.verify_assignment(c,assignment(c,cert,p,proof['lost_support_point']),r,'support-loss')
    assert loss['lost_support_inventory_ids']==[r]


@pytest.mark.parametrize('factory',[four,balanced,multiple,branched,two_moves,fixed_case,lambda:fixed_case(True)])
def test_all_small_permutations_match_each_individual_removal(factory):
    c=factory();cert=s.quotient.build(c);groups=[x['members'] for x in cert['classes']]
    for removed in c['inventory_ids']:
        p=s.prepare(c,cert,removed);proof=s.prove(p,seconds=5);useful=[]
        for perm in set(permutations([c['words'][i] for i in c['donors']])):
            words=c['words'][:]
            for i,w in zip(c['donors'],perm):words[i]=w
            table=s.quotient.project(words,groups,cert['contents']);bins=s.quotient.evaluate(cert['polynomials'],table)
            if any(sum(a)!=sum(b) for i,a,b in zip(c['inventory_ids'],c['expected'],bins) if i!=removed):continue
            if all(sum(b)>0 for b in bins) and any(sum(a)*b[1]-a[1]*sum(b) for a,b in zip(c['expected'],bins)):useful.append(words)
        assert (proof['status']=='control-table')==bool(useful)
        if useful:assert s.verify_assignment(c,assignment(c,cert,p,proof['witness']),removed)['status']=='verified-supported-control'
        else:assert s.verify(c,cert,removed,proof)['verdict']=='verified-no-supported-contrast'


def test_signed_intervals_enclose_every_integer_point():
    terms=[[3,[]],[-2,[0,1]],[5,[0]],[-7,[2]]]
    for box in ([[0,3],[0,2],[0,4]],[[1,2],[2,3],[1,3]]):
        low,high=s.signed_interval(terms,box)
        for x,y,z in product(*(range(lo,hi+1) for lo,hi in box)):
            value=3-2*x*y+5*x-7*z;assert low<=value<=high
            assert s.signed_interval(terms,[[x,x],[y,y],[z,z]])==[value,value]


def test_preparation_removes_only_selected_equation_and_keeps_original_immutable():
    c=branched();cert=s.quotient.build(c);before=deepcopy((c,cert));base=s.prior.prepare(c,cert)
    for r in c['inventory_ids']:
        p=s.prepare(c,cert,r)
        assert p['equations']==[e for e in base['equations'] if e['label']!=['inventory',r]]
        assert all(s.signed_interval(g,[[x,x] for x in p['original_point']])==[0,0] for g in p['goals'])
    assert (c,cert)==before


def test_missing_new_participant_certificate_remains_pending():
    c=cell([row(0,3,0),row(1,5,1),row(2,3,1),row(3,5,1)],donors=['r0','r1','r3'],certified=['r0','r1','r3'])
    words=c['words'][:];words[0],words[1]=words[1],words[0];q=s.verify_assignment(c,words,c['inventory_ids'][0])
    assert q['status']=='supported-control-needs-certificates' and q['additional_uncertified_ids']==['r2']


def test_retained_denominator_change_and_fixed_participant_change_rejected():
    c=cell([row(0,3,0),row(1,5,1),row(2,7,1)]);words=c['words'][:];words[0],words[1]=words[1],words[0]
    with pytest.raises(ValueError,match='retained denominators'):s.verify_assignment(c,words,c['inventory_ids'][0])
    c=fixed_case();words=c['words'][:];words[0],words[-1]=words[-1],words[0]
    with pytest.raises(ValueError,match='nondonors'):s.verify_assignment(c,words,c['inventory_ids'][0])


@pytest.mark.parametrize('change',['status','removed','bounds','nodes','steps','equation','lower','upper','fraction','variable','pending','false-zero','false-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','solver','witness'])
def test_independent_checker_rejects_corrupt_proofs(change):
    c=branched();r,cert,p,proof=build(c);root=proof['nodes'][0];tight=next(n for n in proof['nodes'] if n['steps'])
    if change=='status':proof['status']='incomplete'
    elif change=='removed':proof['removed_inventory']=999
    elif change=='bounds':proof['bounds'][0][1]+=1
    elif change=='nodes':proof['work']['nodes']+=1
    elif change=='steps':proof['work']['steps']+=1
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
    elif change=='orphan':proof['nodes'].append(deepcopy(proof['nodes'][-1]));proof['work']['nodes']+=1
    elif change=='split-cut':root['middle']=99
    elif change=='solver':proof['numerical_solver_used']=True
    else:proof['witness']=[0]*len(p['bounds'])
    with pytest.raises(ValueError):s.verify(c,cert,r,proof)


def test_checker_does_not_call_producer_arithmetic(monkeypatch):
    c=branched();r,cert,p,proof=build(c)
    def fail(*a,**k):raise AssertionError('Producer arithmetic called')
    for name in ('prepare','prove','signed_interval'):monkeypatch.setattr(s,name,fail)
    for name in ('prepare','prove','interval','isolate','narrowed'):monkeypatch.setattr(s.prior,name,fail)
    assert s.verify(c,cert,r,proof)['verdict']=='verified-no-supported-contrast'


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':0},{'attempt_limit':0},{'depth_limit':0},{'seconds':-1}])
def test_local_limits_are_inconclusive(kwargs):
    c=branched();r,cert,p,_=build(c);proof=s.prove(p,**kwargs)
    assert proof['status']=='incomplete' and proof['reason']
    with pytest.raises(ValueError):s.verify(c,cert,r,proof)


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':1}])
def test_verification_limits_reject_overbudget_proofs(kwargs):
    c=branched();r,cert,p,proof=build(c)
    with pytest.raises(ValueError):s.verify(c,cert,r,proof,**kwargs)


def test_progress_and_invalid_inventory():
    c=branched();r,cert,p,_=build(c);search=[];replay=[]
    proof=s.prove(p,notify=search.append);s.verify(c,cert,r,proof,notify=lambda a,b:replay.append((a,b)))
    assert search==[1,2,3] and replay[-1]==(3,3)
    with pytest.raises(ValueError):s.prepare(c,cert,999)
