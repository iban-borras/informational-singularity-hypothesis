from copy import deepcopy
from itertools import combinations,permutations
import json
import pytest
from tests.test_assignment_control_feasibility import row,cell
from tests.test_denominator_relaxation import assignment
from v2.predictive_growth import denominator_relaxation as old
from v2.predictive_growth import pair_denominator_relaxation as s


def made(weights):return cell([row(i,w,i//2) for i,w in enumerate(weights)])
def negative():return made((3,3,3,5,5))
def useful():return made((3,3,5,5,3))
def reusable():return made((3,3,3,5,7))


def build(c,pair):
    cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert,pair);t=json.loads(json.dumps(s.prove(p,seconds=2)))
    return cert,p,t


def test_two_changed_denominators_and_full_support_control():
    c=useful();pair=tuple(c['inventory_ids']);assert len(pair)==2
    cert,p,t=build(c,pair);assert t['status']=='control-table'
    v=s.verify_assignment(c,assignment(c,cert,p,t['witness']),pair)
    assert v['status']=='verified-supported-control' and v['changed_ratio_inventory_ids'] and not v['lost_support_inventory_ids']
    assert v['changed_total_inventory_ids']==list(pair)
    with pytest.raises(ValueError):s.verify(c,cert,pair,t)


def test_negative_tree_can_cover_zero_support_separately():
    c=negative();pair=(100,102);cert,p,t=build(c,pair);v=s.verify(c,cert,pair,t)
    assert v['nodes']==3 and v['steps']==14 and v['zero_support_boxes']==v['invariant_leaves']==1
    assert t['lost_support_point'] is not None
    w=s.verify_assignment(c,assignment(c,cert,p,t['lost_support_point']),pair,'support-loss')
    assert w['lost_support_inventory_ids'] and set(w['lost_support_inventory_ids'])<=set(pair)


@pytest.mark.parametrize('weights',[(3,3,3,5,5),(3,3,5,5,3),(3,3,3,5,7),(3,5,3,5,7),(3,5,7,3,5,7)])
def test_complete_synthetic_permutations_for_every_pair(weights):
    c=made(weights);cert=s.quotient.build(c);groups=[x['members'] for x in cert['classes']]
    candidates=[]
    for words in set(permutations(c['words'])):
        tab=s.quotient.project(words,groups,cert['contents']);bins=s.quotient.evaluate(cert['polynomials'],tab)
        changed={i for i,a,b in zip(c['inventory_ids'],c['expected'],bins) if sum(a)!=sum(b)}
        if all(map(sum,bins)) and any(sum(a)*b[1]-a[1]*sum(b) for a,b in zip(c['expected'],bins)):candidates.append(changed)
    for pair in combinations(c['inventory_ids'],2):
        p=s.prepare(c,cert,pair);t=s.prove(p,seconds=2);possible=any(x<=set(pair) for x in candidates)
        assert (t['status']=='control-table')==possible
        if possible:assert s.verify_assignment(c,assignment(c,cert,p,t['witness']),pair)['status']=='verified-supported-control'
        else:assert s.verify(c,cert,pair,t)['verdict']=='verified-no-supported-contrast'


@pytest.mark.parametrize('which',[0,1])
def test_support_loss_in_either_released_inventory_never_counts_as_control(which):
    c=cell([row(0,3,0),row(1,5,1),row(2,7,1)]);pair=tuple(c['inventory_ids']);assert len(pair)==2
    words=c['words'][:];j=1+which;words[0],words[j]=words[j],words[0]
    q=s.verify_assignment(c,words,pair,'support-loss');assert q['lost_support_inventory_ids']==[pair[1-which]]
    with pytest.raises(ValueError,match='Full support'):s.verify_assignment(c,words,pair)


def test_proportional_changes_of_both_denominators_not_useful():
    rows=[row(0,3,0),row(1,3,0),row(2,5,0),row(3,5,1),row(4,5,2)]
    rows[2]['context']['path'][-1]['parent']['rank']+=1;rows[2]['context']['path'][-1]['other_max_rank']+=1
    c=cell(rows,donors=['r0','r1','r2']);pair=tuple(c['inventory_ids']);assert len(pair)==2
    cert,p,t=build(c,pair);assert s.verify(c,cert,pair,t)['verdict']=='verified-no-supported-contrast'
    words=c['words'][:];words[0],words[2]=words[2],words[0]
    tab=s.quotient.project(words,[x['members'] for x in cert['classes']],cert['contents'])
    assert c['expected']==[[0,2],[0,2]] and s.quotient.evaluate(cert['polynomials'],tab)==[[0,1],[0,1]]
    with pytest.raises(ValueError,match='genuine proportion'):s.verify_assignment(c,words,pair)


def test_removes_exactly_two_equations_and_rejects_bad_pairs():
    c=reusable();cert=s.quotient.build(c);base=s.prior.prepare(c,cert);before=deepcopy((c,cert));pair=(100,101);p=s.prepare(c,cert,pair)
    assert p['equations']==[e for e in base['equations'] if e['label'][0]!='inventory' or e['label'][1] not in pair]
    assert len(p['released_totals'])==2 and (c,cert)==before
    for bad in ([],[100],[100,100],[101,100],[100,999],[100,101,102]):
        with pytest.raises(ValueError):s.prepare(c,cert,bad)


def test_retained_denominator_change_rejected():
    c=made((3,3,5,5,7));pair=(c['inventory_ids'][0],c['inventory_ids'][-1]);words=c['words'][:];words[0],words[-1]=words[-1],words[0]
    with pytest.raises(ValueError,match='retained denominators'):s.verify_assignment(c,words,pair)


def test_new_participant_certificate_requirement_remains_explicit():
    c=useful();pair=tuple(c['inventory_ids']);cert,p,t=build(c,pair);words=assignment(c,cert,p,t['witness']);v=s.verify_assignment(c,words,pair)
    missing=v['participants'][0];c['certified'].remove(missing);q=s.verify_assignment(c,words,pair)
    assert q['status']=='supported-control-needs-certificates' and q['additional_uncertified_ids']==[missing]


def test_reuse_remaps_equations_and_preserves_source_proof():
    c=reusable();cert=s.quotient.build(c);op=old.prepare(c,cert,101);ot=old.prove(op);snapshot=deepcopy((op,ot));pair=(100,101);p=s.prepare(c,cert,pair)
    t=s.reuse(p,op,ot);assert t is not None and (op,ot)==snapshot
    assert t['work']['bound_attempts']==0 and t['reused_from_inventory']==101
    assert t['nodes'][0]['steps']!=ot['nodes'][0]['steps'] # At least one equation index shifts.
    assert s.verify(c,cert,pair,t)['verdict']=='verified-no-supported-contrast'


def test_reuse_declines_removed_equations_and_support_zero_leaf():
    c=reusable();cert=s.quotient.build(c);op=old.prepare(c,cert,101);ot=old.prove(op)
    cited={op['equations'][x[0]]['label'][1] for n in ot['nodes'] for x in n['steps'] if op['equations'][x[0]]['label'][0]=='inventory'}
    assert cited
    pair=tuple(sorted((101,min(cited))));assert s.reuse(s.prepare(c,cert,pair),op,ot) is None
    ot['nodes'][0]['kind']='zero-support';assert s.reuse(s.prepare(c,cert,(100,101)),op,ot) is None


def test_reuse_binding_corruption_rejected():
    c=reusable();cert=s.quotient.build(c);op=old.prepare(c,cert,101);ot=old.prove(op);p=s.prepare(c,cert,(100,101));p['bounds'][0][1]+=1
    with pytest.raises(ValueError):s.reuse(p,op,ot)


@pytest.mark.parametrize('change',['status','removed','bounds','nodes','steps','equation','lower','upper','fraction','variable','pending','false-zero','false-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','solver','witness'])
def test_negative_checker_rejects_corrupt_proofs(change):
    c=negative();pair=(100,102);cert,p,t=build(c,pair);root=t['nodes'][0];tight=next(n for n in t['nodes'] if n['steps'])
    if change=='status':t['status']='incomplete'
    elif change=='removed':t['removed_inventories']=[100,101]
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
    with pytest.raises(ValueError):s.verify(c,cert,pair,t)


def test_checker_independent_of_producer_arithmetic(monkeypatch):
    c=negative();pair=(100,102);cert,p,t=build(c,pair)
    def fail(*a,**k):raise AssertionError('Producer arithmetic reused')
    for name in ('prepare','prove','reuse','signed_interval'):monkeypatch.setattr(s,name,fail)
    for name in ('prepare','prove','interval','isolate','narrowed'):monkeypatch.setattr(s.prior,name,fail)
    assert s.verify(c,cert,pair,t)['verdict']=='verified-no-supported-contrast'


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':0},{'attempt_limit':0},{'depth_limit':0},{'seconds':-1}])
def test_local_limits_stay_inconclusive(kwargs):
    c=negative();pair=(100,102);cert,p,_=build(c,pair);t=s.prove(p,**kwargs);assert t['status']=='incomplete'
    with pytest.raises(ValueError):s.verify(c,cert,pair,t)


def test_resource_byte_accounting_without_directory_rescan(tmp_path,monkeypatch):
    import hsi_v2_b_pair_denominator_relaxation as runner
    b=runner.Budget(tmp_path);b.save('data.json',dict(values=[1,2,3]));b.guard()
    assert b.bytes==sum(p.stat().st_size for p in tmp_path.iterdir())
    def fail(*a):raise AssertionError('Directory rescan per proof step')
    monkeypatch.setattr(type(tmp_path),'iterdir',fail);b.guard();b.bytes=runner.LIMITS['output_bytes']
    with pytest.raises(s.Limit):b.guard()


def test_fixed_scope_and_authority_paths():
    import hsi_v2_b_pair_denominator_relaxation as runner
    assert len(runner.PAIRS)==190 and len(set(runner.PAIRS))==190 and runner.PAIRS==sorted(runner.PAIRS)
    assert runner.AUTH.exists() and runner.PLAN.exists() and runner.PREPARATION.exists()
    assert runner.LIMITS['proof_seconds_per_trial']==3 and runner.LIMITS['seconds']==900
