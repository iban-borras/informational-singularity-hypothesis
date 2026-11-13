from copy import deepcopy
from itertools import permutations
import json,math
import pytest
from tests.test_assignment_control_feasibility import row,cell,bins
from tests.test_assignment_counterexample import four,reversed_four,pending
from tests.test_structural_equivalence import mixed
from v2.predictive_growth import count_table_search as s
import hsi_v2_b_count_table_search as runner


def build(c):
    cert=s.quotient.build(c);s.quotient.verify(c,cert)
    return cert,json.loads(json.dumps(s.compile_model(c,cert)))


def table_for(model,assignment):return s.quotient.project(assignment,model['classes'],model['contents'])


def test_count_model_retains_four_slot_counterexample():
    c=four();cert,m=build(c);v=s.encode(m,cert['original_table'])
    assert s.model_bins(m,v)==[[0,4]] and s.violations(m,v)==['different-association']
    t=table_for(m,reversed_four(c));w=s.verify_candidate(c,cert,m,t)
    assert w['certificate']['status']=='verified-counterexample' and w['certificate']['after_bins']==[[4,0]]
    assert len(w['certificate']['moves'])==4 and len(m['y'])==2 and max(m['upper'])==2


def test_solver_proposal_and_exact_lift():
    c=four();cert,m=build(c);m['limits']['solver_seconds']=5
    reply=s.solve(m);assert reply['status']==0 and not reply['is_exact_infeasibility_proof']
    w=s.verify_candidate(c,cert,m,s.decode(m,reply));assert w['certificate']['after_bins']==[[4,0]]
    assert reply['options']['threads']==1 and reply['options']['random_seed']==0


def test_numeric_infeasible_is_not_exact_proof():
    c=cell([row(0,3,0),row(1,3,0),row(2,5,1)]);cert,m=build(c);m['limits']['solver_seconds']=5
    reply=s.solve(m);assert reply['status']==2 and s.decode(m,reply) is None
    assert not reply['is_exact_infeasibility_proof']


def test_all_small_physical_assignments_match_product_model():
    c=cell([row(0,3,0),row(1,5,0),row(2,3,1),row(3,7,1),row(4,5,2),row(5,7,2),row(6,3,3)],donors=[f'r{i}' for i in range(6)])
    cert,m=build(c);ids=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])];checked=0
    for perm in sorted(set(permutations(c['words'][:6]))):
        words=list(perm)+c['words'][6:];t=table_for(m,words);vector=s.encode(m,t);rows=deepcopy(c['rows'])
        for r,w in zip(rows,words):r['word']=w;r['features']['W']=c['weights'][w]
        counts,_=bins(rows,ids)
        assert counts==s.model_bins(m,vector)==s.quotient.evaluate(cert['polynomials'],t)
        expected=all(sum(a)==sum(b) for a,b in zip(c['expected'],counts)) and counts!=c['expected']
        assert (not s.violations(m,vector))==expected;checked+=1
    assert checked==90


def test_constant_and_fixed_linear_terms_survive_compilation():
    c=mixed();cert,m=build(c);assert any(p['constant'] for pair in m['bins'] for p in pair)
    for perm in set(permutations(c['words'][:4])):
        t=table_for(m,list(perm)+c['words'][4:])
        assert s.model_bins(m,s.encode(m,t))==s.quotient.evaluate(cert['polynomials'],t)


def test_all_bounded_gates_force_exact_integer_product():
    c=cell([row(i,3 if i<3 else 5,0 if i<3 else 1) for i in range(6)]);cert,m=build(c);checked=0
    assert max(m['upper'])==3
    for z,(kind,v,bit) in enumerate(m['variables']):
        if kind!='gated':continue
        rows=[r for r in m['constraints'] if r['label'].startswith('product-') and any(i==z for i,a in r['terms'])]
        assert len(rows)==3
        for b in (0,1):
            for y in range(m['upper'][v]+1):
                for proposed in range(m['upper'][z]+1):
                    vector=[0]*len(m['variables']);vector[bit]=b;vector[v]=y;vector[z]=proposed
                    valid=all((r['lower'] is None or sum(a*vector[i] for i,a in r['terms'])>=r['lower']) and (r['upper'] is None or sum(a*vector[i] for i,a in r['terms'])<=r['upper']) for r in rows)
                    assert valid==(proposed==b*y);checked+=1
    assert checked>100


@pytest.mark.parametrize('bound',[1,2,3,4,5])
def test_binary_expansion_encodes_every_bounded_count(bound):
    c=cell([row(i,3 if i<bound else 5,0 if i<bound else 1) for i in range(2*bound)]);cert,m=build(c)
    for r in [r for r in m['constraints'] if r['label']=='binary-expansion']:
        u=next(i for i,a in r['terms'] if a==1);indices=[(i,m['variables'][i][2]) for i,a in r['terms'] if i!=u]
        for n in range(m['upper'][u]+1):
            assert sum((1<<k)*((n>>k)&1) for i,k in indices)==n
        assert m['upper'][u]<=2**len(indices)-1


def test_pending_fixed_participant_keeps_certificate_boundary():
    c,words=pending();cert,m=build(c);w=s.verify_candidate(c,cert,m,table_for(m,words))
    assert w['certificate']['status']=='witness-needs-certificates' and w['certificate']['additional_uncertified_ids']==['r3']


def test_candidate_check_does_not_call_solver_or_compiler(monkeypatch):
    c=four();cert,m=build(c);t=table_for(m,reversed_four(c))
    def fail(*a,**k):raise AssertionError('Search reused during verification')
    monkeypatch.setattr(s,'solve',fail);monkeypatch.setattr(s,'compile_model',fail)
    assert s.verify_candidate(c,cert,m,t)['certificate']['status']=='verified-counterexample'


@pytest.mark.parametrize('bad',['nan','inf','fraction','negative','above-bound','short'])
def test_decode_rejects_malformed_numeric_counts(bad):
    c=four();cert,m=build(c);v=list(map(float,s.encode(m,table_for(m,reversed_four(c)))));j=m['y'][0][0]
    if bad=='nan':v[j]=math.nan
    elif bad=='inf':v[j]=math.inf
    elif bad=='fraction':v[j]=0.5
    elif bad=='negative':v[j]=-1
    elif bad=='above-bound':v[j]=m['upper'][j]+1
    else:v.pop()
    with pytest.raises(ValueError):s.decode(m,dict(x=v))


def test_near_integer_counts_get_exact_reconstruction():
    c=four();cert,m=build(c);v=[float(x)+1e-8 for x in s.encode(m,table_for(m,reversed_four(c)))]
    # Numeric auxiliaries are never trusted: exact ones are reconstructed from y.
    for i,label in enumerate(m['variables']):
        if label[0]!='count':v[i]=0.123
    assert s.verify_candidate(c,cert,m,s.decode(m,dict(x=v)))['certificate']['after_bins']==[[4,0]]


@pytest.mark.parametrize('bad',['row','column','unchanged','quotient','model'])
def test_exact_candidate_check_rejects_invalid_table_or_equations(bad):
    c=four();cert,m=build(c);t=table_for(m,reversed_four(c))
    if bad=='row':t[0][0]+=1
    elif bad=='column':t[1]=t[0][:]
    elif bad=='unchanged':t=cert['original_table']
    elif bad=='quotient':cert['polynomials'][0][0]['constant']+=1
    else:m['bins'][0][0]['constant']+=1
    with pytest.raises(ValueError):s.verify_candidate(c,cert,m,t)


@pytest.mark.parametrize('bad',['bound','fraction','length'])
def test_exact_vector_bounds_and_integrality(bad):
    c=four();cert,m=build(c);v=s.encode(m,table_for(m,reversed_four(c)))
    if bad=='bound':v[0]=m['upper'][0]+1
    elif bad=='fraction':v[0]=0.5
    else:v.pop()
    assert s.violations(m,v)


@pytest.mark.parametrize('limit',['variables','rows','coefficients'])
def test_model_ceilings(limit):
    c=four();cert=s.quotient.build(c);kwargs={'var_limit':1} if limit=='variables' else {'row_limit':1} if limit=='rows' else {'nz_limit':1}
    with pytest.raises(s.Limit):s.compile_model(c,cert,**kwargs)


def test_subprocess_smoke_and_human_log(tmp_path,capsys):
    c=four();cert,m=build(c);m['limits']['solver_seconds']=5;b=runner.Budget(tmp_path);b.begin('synthetic count-table search; ETA unavailable',1)
    reply=runner.search(b,m,'smoke');w=s.verify_candidate(c,cert,m,s.decode(m,reply));b.progress(1,1)
    assert w['certificate']['status']=='verified-counterexample' and b.child is None
    assert (tmp_path/'smoke_search.json').exists() and 'ETA' in capsys.readouterr().out


def test_owned_subprocess_timeout_is_inconclusive(tmp_path,monkeypatch):
    cert,m=build(four());b=runner.Budget(tmp_path);b.begin('synthetic timeout',1)
    monkeypatch.setitem(runner.LIMITS,'child_wall_seconds',-1);reply=runner.search(b,m,'timeout')
    assert reply['status']==1 and reply['x'] is None and not reply['is_exact_infeasibility_proof'] and b.child is None
