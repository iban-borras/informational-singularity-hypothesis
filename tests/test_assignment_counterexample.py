from collections import Counter
from copy import deepcopy
from itertools import permutations
import math
import pytest
from tests.test_assignment_control_feasibility import row,cell,bins
from tests.test_three_cycle_feasibility import focus
from v2.predictive_growth import assignment_counterexample as s
import hsi_v2_b_assignment_counterexample as runner


def four():return cell([row(0,3,0),row(1,3,0),row(2,5,1),row(3,5,1)])


def reversed_four(c):return [c['words'][2],c['words'][3],c['words'][0],c['words'][1]]


def test_model_base_and_exact_four_slot_counterexample():
    c=four();model=s.compile_model(c);original=s.encode(model,c['words'])
    assert s.model_bins(model,original)==[[0,4]] and s.violations(model,original)==['different-association']
    changed=reversed_four(c);vector=s.encode(model,changed);certificate=s.verify_assignment(c,changed)
    assert not s.violations(model,vector) and s.model_bins(model,vector)==[[4,0]]
    assert certificate['status']=='verified-counterexample' and len(certificate['moves'])==4
    assert not certificate['solver_reused'] and certificate['before_bins']==[[0,4]]


def test_solver_proposal_is_checked_exactly():
    c=four();model=s.compile_model(c);model['limits']['solver_seconds']=5
    result=s.solve(model);assert result['status']==0 and not result['is_exact_infeasibility_proof']
    certificate=s.verify_assignment(c,s.decode(c,model,result));assert certificate['after_bins']==[[4,0]]
    assert result['options']['threads']==1 and result['options']['random_seed']==0


def test_no_candidate_stays_inconclusive_not_a_proof():
    c=cell([row(0,3,0),row(1,3,0),row(2,5,1)]);model=s.compile_model(c);model['limits']['solver_seconds']=5
    result=s.solve(model);assert result['status']==2 and s.decode(c,model,result) is None
    assert not result['is_exact_infeasibility_proof']


def test_compiled_model_equivalent_to_bruteforce_all_small_assignments():
    rows=[row(0,3,0),row(1,3,1),row(2,5,0),row(3,5,1),row(4,7,2)]
    rows[0]['context']['stop_parent']=rows[1]['context']['stop_parent']=dict(start=0,stop=180)
    c=cell(rows);model=s.compile_model(c);ids=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
    for assignment in sorted(set(permutations(c['words']))):
        changed=deepcopy(rows)
        for r,w in zip(changed,assignment):r['word']=w;r['features']['W']=c['weights'][w]
        counts,_=bins(changed,ids);vector=s.encode(model,assignment)
        assert s.model_bins(model,vector)==counts
        expected=all(sum(a)==sum(b) for a,b in zip(c['expected'],counts)) and c['expected']!=counts
        assert (not s.violations(model,vector))==expected


@pytest.mark.parametrize('xy',[(0,0),(0,1),(1,0),(1,1)])
def test_product_rows_force_binary_and(xy):
    model=s.compile_model(four());j=next(i for i,label in enumerate(model['variables']) if label[0]=='product');_,a,b=model['variables'][j]
    rows=[r for r in model['constraints'] if r['label'].startswith('and-') and any(i==j for i,c in r['terms'])]
    for z in (0,1):
        v=[0]*len(model['variables']);v[a],v[b]=xy;v[j]=z
        ok=True
        for r in rows:
            t=sum(c*v[i] for i,c in r['terms']);ok&=(r['lower'] is None or t>=r['lower']) and (r['upper'] is None or t<=r['upper'])
        assert ok==(z==xy[0]*xy[1])


def pending():
    rows=[row(0,3,0),row(1,5,1),row(2,7,0),row(3,3,1),row(4,5,1)]
    c=focus(cell(rows,donors=['r0','r1','r2'],certified=['r0','r1','r2','r4']));assignment=c['words'][:]
    assignment[0],assignment[1],assignment[2]=assignment[2],assignment[0],assignment[1]
    return c,assignment


def test_unchanged_outside_participant_requires_certificate():
    c,assignment=pending();model=s.compile_model(c);v=s.encode(model,assignment)
    assert not s.violations(model,v)
    certificate=s.verify_assignment(c,assignment)
    assert certificate['status']=='witness-needs-certificates' and certificate['additional_uncertified_ids']==['r3']
    assert certificate['after_bins']==[[2,0]]


def test_checker_does_not_use_compiler_or_solver(monkeypatch):
    c=four()
    def fail(*a,**k):raise AssertionError('solver/compiler reused')
    monkeypatch.setattr(s,'compile_model',fail);monkeypatch.setattr(s,'solve',fail);monkeypatch.setattr(s,'model_bins',fail)
    assert s.verify_assignment(c,reversed_four(c))['status']=='verified-counterexample'


@pytest.mark.parametrize('bad',['multiplicity','nondonor','denominator','unchanged','weight','child','overlap','length'])
def test_exact_checker_rejects_invalid_witness(bad):
    c=four();assignment=reversed_four(c)
    if bad=='multiplicity':assignment[0]=c['words'][0]
    elif bad=='nondonor':c['donors'].remove(0)
    elif bad=='denominator':assignment=c['words'][:];assignment[0],assignment[2]=assignment[2],assignment[0]
    elif bad=='unchanged':assignment=c['words'][:]
    elif bad=='weight':c['rows'][0]['features']['W']+=1
    elif bad=='child':c['words'][0]=c['rows'][0]['word']='(00(1))';assignment=c['words'][2:]+c['words'][:2]
    elif bad=='overlap':c['rows'][1]['source']=deepcopy(c['rows'][0]['source'])
    else:assignment.pop()
    with pytest.raises(ValueError):s.verify_assignment(c,assignment)


@pytest.mark.parametrize('bad',['nan','fractional','double','none','short'])
def test_decode_not_silent_rounding(bad):
    c=four();model=s.compile_model(c);v=list(map(float,s.encode(model,reversed_four(c))));indices=model['x'][0]
    if bad=='nan':v[indices[0]]=math.nan
    elif bad=='fractional':v[indices[0]]=0.5
    elif bad=='double':v[indices[0]]=v[indices[1]]=1
    elif bad=='none':v[indices[0]]=v[indices[1]]=0
    else:v.pop()
    with pytest.raises(ValueError):s.decode(c,model,dict(x=v))


def test_small_solver_tolerance_followed_by_exact_counting():
    c=four();model=s.compile_model(c);v=[x+1e-8 for x in s.encode(model,reversed_four(c))]
    assert s.verify_assignment(c,s.decode(c,model,dict(x=v)))['after_bins']==[[4,0]]


@pytest.mark.parametrize('limit',['variables','rows','coefficients'])
def test_model_limits(limit):
    kwargs={'var_limit':1} if limit=='variables' else {'row_limit':1} if limit=='rows' else {'nz_limit':1}
    with pytest.raises(s.Limit):s.compile_model(four(),**kwargs)


def test_subprocess_smoke_and_human_logging(tmp_path,capsys):
    c=four();model=s.compile_model(c);model['limits']['solver_seconds']=5;b=runner.Budget(tmp_path);b.begin('synthetic integer search; ETA unknown',1)
    result=runner.search(b,model,'smoke');certificate=s.verify_assignment(c,s.decode(c,model,result));b.progress(1,1)
    assert certificate['status']=='verified-counterexample' and b.child is None
    assert (tmp_path/'smoke_search.json').exists() and 'ETA' in capsys.readouterr().out


def test_owned_child_timeout_is_unresolved(tmp_path,monkeypatch):
    model=s.compile_model(four());b=runner.Budget(tmp_path);b.begin('synthetic timeout',1)
    monkeypatch.setitem(runner.LIMITS,'child_wall_seconds',-1)
    result=runner.search(b,model,'timeout')
    assert result['x'] is None and result['status']==1 and not result['is_exact_infeasibility_proof'] and b.child is None
