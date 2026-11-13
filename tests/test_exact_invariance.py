from copy import deepcopy
from itertools import permutations,product
import json
import pytest
from tests.test_assignment_control_feasibility import row,cell
from tests.test_assignment_counterexample import four
from tests.test_three_cycle_feasibility import focus
from v2.predictive_growth import exact_invariance as s
from v2.predictive_growth import assignment_counterexample as physical


def balanced():return cell([row(0,3,0),row(1,5,0),row(2,3,1),row(3,5,1)])


def multiple():return focus(cell([row(0,3,0),row(1,3,0),row(2,5,1),row(3,7,2),row(4,9,3)]))


def build(c):
    cert=s.quotient.build(c);s.quotient.verify(c,cert);p=s.prepare(c,cert);proof=json.loads(json.dumps(s.prove(p,seconds=5)))
    return cert,p,proof


def test_exact_invariant_tree_closes_all_branches():
    c=balanced();cert,p,proof=build(c);checked=s.verify(c,cert,proof)
    assert checked['nodes']==5 and checked['branches']==2 and checked['contradiction_leaves']==2 and checked['invariant_leaves']==1
    assert checked['steps']==12 and not checked['producer_reused'] and not checked['numerical_solver_used']


def test_invariant_boxes_can_contain_multiple_distinct_tables():
    c=multiple();cert,p,proof=build(c);checked=s.verify(c,cert,proof);tables=set()
    for words in set(permutations(c['words'])):
        table=s.quotient.project(list(words),[x['members'] for x in cert['classes']],cert['contents']);point=sum(table,[])
        if all(s.interval(e['terms'],[[x,x] for x in point])==[e['target']]*2 for e in p['equations']):tables.add(tuple(point))
    assert len(tables)>1 and checked['invariant_boxes_with_free_counts']>0


def test_real_counterexample_is_not_misreported_as_invariant():
    c=four();cert,p,proof=build(c);assert proof['status']=='counterexample-table'
    G,K=p['shape'];table=[proof['witness'][g*K:(g+1)*K] for g in range(G)]
    words=s.quotient.lift(c['words'],[x['members'] for x in cert['classes']],cert['contents'],table)
    assert physical.verify_assignment(c,words)['after_bins']==[[4,0]]
    with pytest.raises(ValueError):s.verify(c,cert,proof)


@pytest.mark.parametrize('factory',[four,balanced,multiple,lambda:cell([row(0,3,0),row(1,3,0),row(2,5,1)])])
def test_complete_synthetic_permutations_agree_with_verdict(factory):
    c=factory();cert,p,proof=build(c);changed=False
    for words in set(permutations(c['words'])):
        table=s.quotient.project(list(words),[x['members'] for x in cert['classes']],cert['contents']);values=s.quotient.evaluate(cert['polynomials'],table)
        if all(sum(a)==sum(b) for a,b in zip(values,c['expected'])) and values!=c['expected']:changed=True
    assert (proof['status']=='counterexample-table')==changed
    if not changed:assert s.verify(c,cert,proof)['verdict']=='verified-exact-invariance'


def test_every_interval_tightening_preserves_exhaustive_integer_solutions():
    terms=[[1,[]],[3,[0,1]],[2,[0]],[5,[2]]];checked=0
    for box in ([[0,3],[0,3],[0,3]],[[1,2],[0,2],[1,3]],[[0,1],[2,3],[0,1]]):
        for target in range(40):
            equation=dict(terms=terms,target=target)
            points=[p for p in product(*(range(lo,hi+1) for lo,hi in box)) if 1+3*p[0]*p[1]+2*p[0]+5*p[2]==target]
            for v in range(3):
                lo,hi=s.narrowed(equation,v,box)
                assert all(lo<=p[v]<=hi for p in points);checked+=1
    assert checked==360


def test_integer_division_detects_hole_in_continuous_range():
    e=dict(terms=[[2,[0]]],target=1);box=[[0,1]]
    assert s.interval(e['terms'],box)==[0,2] and s.narrowed(e,0,box)==(1,0)


def test_integer_contradiction_leaf_replay():
    c=balanced();cert,p,proof=build(c);leaf=next(n for n in proof['nodes'] if n['kind']=='contradiction')
    leaf.update(kind='integer-contradiction',variable=0,cut=0)
    assert s.verify(c,cert,proof)['verdict']=='verified-exact-invariance'


@pytest.mark.parametrize('change',['status','bounds','original','node-count','step-count','equation','lower','upper','fraction','variable','pending','false-invariant','missing-child','duplicate-child','cycle','orphan','split-cut','integer-cut','solver','witness'])
def test_checker_rejects_corrupt_proofs(change):
    c=balanced();cert,p,proof=build(c)
    branch=proof['nodes'][0];leaf=next(n for n in proof['nodes'] if n['kind']=='contradiction');tight=next(n for n in proof['nodes'] if n['steps'])
    if change=='status':proof['status']='incomplete'
    elif change=='bounds':proof['bounds'][0][1]-=1
    elif change=='original':proof['original'][0]+=1
    elif change=='node-count':proof['work']['nodes']+=1
    elif change=='step-count':proof['work']['steps']+=1
    elif change=='equation':tight['steps'][0][0]=999
    elif change=='lower':tight['steps'][0][2]=2
    elif change=='upper':tight['steps'][0][3]=0
    elif change=='fraction':tight['steps'][0][2]=1.5
    elif change=='variable':tight['steps'][0][1]=999
    elif change=='pending':leaf['kind']='open'
    elif change=='false-invariant':leaf['kind']='invariant'
    elif change=='missing-child':branch['children'].pop()
    elif change=='duplicate-child':branch['children'][1]=branch['children'][0]
    elif change=='cycle':branch['children'][0]=0
    elif change=='orphan':proof['nodes'].append(deepcopy(leaf));proof['work']['nodes']+=1
    elif change=='split-cut':branch['middle']=3
    elif change=='integer-cut':leaf.update(kind='integer-contradiction',variable=0,cut=999)
    elif change=='solver':proof['numerical_solver_used']=True
    else:proof['witness']=[0]*4
    with pytest.raises(ValueError):s.verify(c,cert,proof)


def test_checker_never_calls_producer_arithmetic(monkeypatch):
    c=balanced();cert,p,proof=build(c)
    def fail(*a,**k):raise AssertionError('Producer used by checker')
    for name in ('prepare','interval','isolate','narrowed','prove'):monkeypatch.setattr(s,name,fail)
    assert s.verify(c,cert,proof)['verdict']=='verified-exact-invariance'


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':0},{'attempt_limit':0},{'depth_limit':0},{'seconds':-1}])
def test_local_limits_preserve_incomplete_status(kwargs):
    c=balanced();cert=s.quotient.build(c);p=s.prepare(c,cert);proof=s.prove(p,**kwargs)
    assert proof['status']=='incomplete' and proof['reason']
    with pytest.raises(ValueError):s.verify(c,cert,proof)


@pytest.mark.parametrize('kwargs',[{'node_limit':1},{'step_limit':1}])
def test_verification_limits_reject_overbudget_tree(kwargs):
    c=balanced();cert,p,proof=build(c)
    with pytest.raises(ValueError):s.verify(c,cert,proof,**kwargs)


@pytest.mark.parametrize('bad',['coefficient','square','target'])
def test_invalid_polynomial_or_original_binding_rejected(bad):
    c=balanced();cert=s.quotient.build(c)
    if bad=='coefficient':cert['polynomials'][0][0]['quadratic'][0][-1]=-1
    elif bad=='square':
        term=cert['polynomials'][0][0]['quadratic'][0];term[2:4]=term[:2]
    else:c['expected'][0][0]+=1
    with pytest.raises(ValueError):s.prepare(c,cert)


def test_progress_reports_proof_and_checker_nodes():
    c=balanced();cert=s.quotient.build(c);p=s.prepare(c,cert);search=[];replay=[]
    proof=s.prove(p,notify=search.append);s.verify(c,cert,proof,notify=lambda a,b:replay.append((a,b)))
    assert search==list(range(1,6)) and replay[-1]==(5,5)
