from copy import deepcopy
from itertools import combinations
import random
import re
import pytest
from v2.predictive_growth import assignment_control_feasibility as s


def row(i,W=3,R=0):
    trace=[dict(child=dict(rank=2+k),parent=dict(rank=3+k),other_max_rank=1,unique=True) for k in range(R)]
    trace.append(dict(child=dict(rank=2+R),parent=dict(rank=4+R),other_max_rank=3+R,unique=False))
    w='('+'0'*(W-1)+'(0))';a=100*i+10
    return dict(id=f'r{i}',word=w,quarter=1,provenance=dict(region='copy1'),source=dict(start=a,stop=a+len(w)),
        features=dict(rank=2,bottom=1,children=1,child_ones=0,value=0,W=W,Z=0),
        context=dict(reach=R,path=trace,stop_parent=dict(start=a-2,stop=a+40)))


def key(a,b):return (tuple(sorted((a['word'],b['word']))),tuple(sorted((s.support.path(a),s.support.path(b)))))


def bins(rows,identities):
    out=[[0,0] for i in identities];used=set();keys=[(tuple(i['words']),tuple(i['paths'])) for i in identities]
    for a,b in combinations(rows,2):
        x,y=a['context']['stop_parent'],b['context']['stop_parent']
        if max(x['start'],y['start'])<min(x['stop'],y['stop']):continue
        k=key(a,b)
        if k not in keys:continue
        sign=(a['features']['W']-b['features']['W'])*(a['context']['reach']-b['context']['reach'])
        assert sign
        out[keys.index(k)][int(sign>0)]+=1;used.update((a['id'],b['id']))
    return out,used


def cell(rows,donors=None,certified=None):
    keys=sorted({key(a,b) for a,b in combinations(rows,2) if a['features']['W']!=b['features']['W'] and a['context']['reach']!=b['context']['reach'] and s.support.disjoint(a,b)})
    identities=[dict(id=100+i,words=w,paths=p) for i,(w,p) in enumerate(keys)]
    expected,_=bins(rows,identities)
    cert={r['id']:deepcopy(r) for r in rows if certified is None or r['id'] in certified}
    return s.bind(rows,donors if donors is not None else [r['id'] for r in rows],cert,identities,expected)


def check(c):
    result=s.enumerate_swaps(c);v=s.verify(c,result)
    assert v['trials_checked']==len(result['trials']) and not v['producer_reused']
    return result


def test_useful_exchange_preserves_denominator_and_reverses_assignment():
    r=check(cell([row(0,3,0),row(1,5,1)]))
    assert r['counts']['feasible-certified-context']==1 and r['first_certified']==0
    assert r['original_bins']==[[0,1]] and r['trials'][0]['after_bins']==[[1,0]]


def test_physical_repetition_not_deduplicated_and_same_content_recorded():
    r=check(cell([row(0,3,0),row(1,3,0),row(2,5,1)]))
    assert r['original_bins']==[[0,2]] and r['expected_trials']==3
    assert r['counts']['same-content']==1 and r['counts']['changes-inventory-pair-totals']==2


def test_new_participants_outside_original_support_need_certificate():
    rows=[row(0,3,0),row(1,5,1),row(2,3,1),row(3,5,1)]
    c=cell(rows,donors=['r0','r1','r3'],certified=['r0','r1','r3']);r=check(c)
    assert bins(rows,[dict(id=100,words=c['signatures'][0][0],paths=c['signatures'][0][1])])[1]=={'r0','r1','r3'}
    first=r['trials'][0];assert first['status']=='feasible-needs-certificates' and first['additional_uncertified_ids']==['r2']
    assert first['after_bins']==[[2,0]] and r['first_pending']==0
    full=check(cell(rows,donors=['r0','r1','r3']))
    assert full['trials'][0]['status']=='feasible-certified-context'


def test_multiple_shared_inventories_enforce_all_totals():
    c=cell([row(0,3,0),row(1,5,1),row(2,7,1)]);r=check(c)
    assert len(c['signatures'])==2
    affected=next(i for i,(words,paths) in zip(c['inventory_ids'],c['signatures']) if words==tuple(sorted((row(0,3)['word'],row(2,7)['word']))))
    assert r['trials'][0]['status']=='changes-inventory-pair-totals' and r['trials'][0]['changed_total_ids']==[affected]
    assert r['counts']['assignment-unchanged']==1


def test_overlapping_parents_do_not_forbid_disjoint_donor_targets():
    rows=[row(0,3,0),row(1,5,0),row(2,5,1)]
    rows[0]['context']['stop_parent']=rows[1]['context']['stop_parent']=dict(start=0,stop=180)
    r=check(cell(rows));assert r['trials'][0]['status']=='assignment-unchanged'
    assert r['counts']['overlapping-targets']==0


def test_overlapping_targets_excluded_and_touching_parent_intervals_allowed():
    rows=[row(0,3,0),row(1,5,0),row(2,5,1)]
    rows[1]['source']=dict(start=12,stop=12+len(rows[1]['word']))
    rows[1]['context']['stop_parent']=deepcopy(rows[0]['context']['stop_parent'])
    r=check(cell(rows));assert r['trials'][0]['status']=='overlapping-targets'
    rows=[row(0,3,0),row(1,5,1)];rows[0]['context']['stop_parent']['stop']=rows[1]['context']['stop_parent']['start']
    assert check(cell(rows))['original_bins']==[[0,1]]


def test_checker_independent_of_producer(monkeypatch):
    c=cell([row(0,3,0),row(1,5,1)]);r=s.enumerate_swaps(c)
    monkeypatch.setattr(s,'enumerate_swaps',lambda *a,**k:(_ for _ in ()).throw(AssertionError('producer reused')))
    assert s.verify(c,r)['verdict']=='verified-cell-transposition-feasibility'


@pytest.mark.parametrize('field',['after_bins','status','count','changed','missing','first','trials','base','pool','donors'])
def test_checker_rejects_corruptions(field):
    c=cell([row(0,3,0),row(1,5,1)]);r=s.enumerate_swaps(c);t=r['trials'][0]
    if field=='after_bins':t['after_bins'][0][0]+=1
    elif field=='status':t['status']='assignment-unchanged'
    elif field=='count':r['counts']['same-content']+=1
    elif field=='changed':t['changed_inventory_ids']=[]
    elif field=='missing':t['additional_uncertified_ids']=['r99']
    elif field=='first':r['first_certified']=None
    elif field=='trials':r['trials']=[]
    elif field=='base':r['original_bins'][0][0]+=1
    elif field=='pool':r['pool_groups']+=1
    else:t['donors'].reverse()
    with pytest.raises(ValueError):s.verify(c,r)


@pytest.mark.parametrize('change',['child','weight','ones','parent','path','certificate','pool','skeleton','baseline'])
def test_input_or_literal_validation(change):
    rows=[row(0,3,0),row(1,5,1)];c=cell(rows)
    if change=='child':rows[0]['word']=rows[0]['word'].replace('(0)','(1)')
    elif change=='weight':rows[0]['features']['W']+=1
    elif change=='ones':rows[0]['features']['Z']+=1
    elif change=='parent':rows[0]['context']['stop_parent']['start']=12
    elif change=='path':rows[0]['context']['path'][0]['unique']=True
    elif change=='certificate':c['rows'][0]['features']['Z']+=1
    elif change=='pool':rows[0]['quarter']=0
    elif change=='skeleton':rows[0]['word']='(00)(0)'
    else:c['expected'][0][1]+=1
    with pytest.raises(ValueError):
        if change=='certificate':s.bind(c['rows'],['r0','r1'],{r['id']:r for r in [row(0,3,0),row(1,5,1)]},[dict(id=100,words=c['signatures'][0][0],paths=c['signatures'][0][1])],c['expected'])
        elif change=='baseline':s.enumerate_swaps(c)
        else:check(cell(rows))


@pytest.mark.parametrize('limit',['trials','edges','types'])
def test_limits_stop_without_partial_verdict(limit):
    c=cell([row(0,3,0),row(1,5,1)])
    with pytest.raises((s.Limit,ValueError)):
        if limit=='trials':s.enumerate_swaps(c,trial_limit=0)
        elif limit=='edges':s.enumerate_swaps(c,update_limit=0)
        else:s.verify(c,s.enumerate_swaps(c),type_limit=0)


def test_bruteforce_recount_small_deterministic_random_pools():
    rng=random.Random(71031)
    for trial in range(20):
        rows=[row(i,rng.choice([3,5,7]),rng.randrange(3)) for i in range(9)]
        for i in range(0,8,2):
            if rng.randrange(2):rows[i]['context']['stop_parent']=rows[i+1]['context']['stop_parent']=dict(start=100*i,stop=100*i+180)
        c=cell(rows);r=check(c);identities=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
        for record in r['trials']:
            changed=deepcopy(rows);a,b=(int(x[1:]) for x in record['donors'])
            changed[a]['word'],changed[b]['word']=changed[b]['word'],changed[a]['word']
            changed[a]['features'],changed[b]['features']=changed[b]['features'],changed[a]['features']
            after,_=bins(changed,identities)
            if record['status'].startswith('feasible-'):assert record['after_bins']==after and all(sum(x)==sum(y) for x,y in zip(r['original_bins'],after))
            elif record['status']=='changes-inventory-pair-totals':assert record['changed_total_ids']==[identities[i]['id'] for i,(x,y) in enumerate(zip(r['original_bins'],after)) if sum(x)!=sum(y)]
            else:assert after==r['original_bins']


def test_two_pass_local_invariance_with_different_child_lengths_and_shared_parent():
    def P(text):return re.sub(r'\(([01]+)\)',lambda m:'1' if set(m[1])=={'1'} else '0',text)
    a='(11(000)1)';b='(0(10))';outer='1('+a+'11'+b+')0'
    swapped='1('+b+'11'+a+')0'
    assert len(outer)==len(swapped) and P(P(outer))==P(P(swapped))=='1(0110)0'
