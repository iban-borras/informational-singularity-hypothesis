from collections import Counter
from copy import deepcopy
from itertools import combinations
from math import comb
import random
import re
import pytest
from tests.test_assignment_control_feasibility import row,cell,bins
from v2.predictive_growth import three_cycle_feasibility as s


def check(c):
    r=s.enumerate_cycles(c);v=s.verify(c,r)
    assert v['trials_checked']==2*comb(len(c['donors']),3) and not v['producer_reused']
    return r


def focus(c,a=3,b=5):
    wanted=tuple(sorted((row(0,a)['word'],row(0,b)['word'])))
    keep=[i for i,(words,paths) in enumerate(c['signatures']) if words==wanted]
    for k in ('signatures','inventory_ids','expected'):c[k]=[c[k][i] for i in keep]
    return c


def useful():return focus(cell([row(0,3,0),row(1,5,1),row(2,7,0)]))


def test_both_directions_have_defined_distinct_images_and_outcomes():
    c=useful();r=check(c)
    assert [t['direction'] for t in r['trials']]==[1,-1]
    assert r['trials'][0]['after_bins']==[[1,0]] and r['trials'][0]['status']=='feasible-certified-context'
    assert r['trials'][1]['status']=='changes-inventory-pair-totals'
    assert r['first_certified']==0 and r['counts_by_distinct_contents']['3']['feasible-certified-context']==1


def test_exact_complete_census_size():
    assert [2*comb(n,3) for n in (49,51,54,49,45,50)]==[36848,41650,49608,36848,28380,39200]
    assert sum(2*comb(n,3) for n in (49,51,54,49,45,50))==232534


def test_repeated_contents_keep_physical_multiplicities_and_both_directions():
    r=check(cell([row(0,3,0),row(1,3,0),row(2,3,0),row(3,5,1)]))
    assert r['expected_trials']==8 and r['counts']['same-content']==2
    assert sum(r['counts_by_distinct_contents']['2'].values())==6
    assert sum(r['counts_by_distinct_contents']['3'].values())==0


def test_two_content_cycles_equal_the_corresponding_b6ck_transposition():
    c=cell([row(0,3,0),row(1,3,1),row(2,5,0),row(3,5,1),row(4,5,2)])
    r=check(c);prior=s.previous.enumerate_swaps(c);lookup={tuple(x['donors']):x for x in prior['trials']}
    for t in r['trials']:
        if t['distinct_contents']!=2:continue
        locations=[int(i[1:]) for i in t['donors']];changed=[]
        for j,dest in enumerate(locations):
            source=locations[(j-t['direction'])%3]
            if c['words'][source]!=c['words'][dest]:changed.append(c['rows'][dest]['id'])
        p=lookup[tuple(changed)]
        assert {k:v for k,v in t.items() if k not in ('donors','direction','distinct_contents')}=={k:v for k,v in p.items() if k!='donors'}


def test_new_participants_after_cycle_are_counted_and_certificate_need_explicit():
    rows=[row(0,3,0),row(1,5,1),row(2,7,0),row(3,3,1),row(4,5,1)]
    c=focus(cell(rows,donors=['r0','r1','r2'],certified=['r0','r1','r2','r4']));r=check(c)
    t=r['trials'][0];assert t['after_bins']==[[2,0]] and t['additional_uncertified_ids']==['r3']
    assert t['status']=='feasible-needs-certificates' and r['first_pending']==0
    assert check(focus(cell(rows,donors=['r0','r1','r2'])))['trials'][0]['status']=='feasible-certified-context'


def test_overlapping_targets_excluded_but_overlapping_stop_parents_permitted():
    rows=[row(0,3,0),row(1,5,1),row(2,7,0)]
    rows[2]['source']=dict(start=12,stop=12+len(rows[2]['word']));rows[2]['context']['stop_parent']=deepcopy(rows[0]['context']['stop_parent'])
    r=check(focus(cell(rows)));assert r['counts']['overlapping-targets']==2
    rows=[row(0,3,0),row(1,7,0),row(2,5,1)]
    rows[0]['context']['stop_parent']=rows[1]['context']['stop_parent']=dict(start=0,stop=180)
    r=check(focus(cell(rows)));assert r['counts']['overlapping-targets']==0 and r['counts']['feasible-certified-context']==1


def test_joint_inventory_constraints_can_reject_a_cycle_accepted_for_one_inventory():
    c=cell([row(0,3,0),row(1,5,1),row(2,7,0)])
    assert check(c)['counts']['feasible-certified-context']==0
    assert check(focus(c))['counts']['feasible-certified-context']==1


def test_source_order_deterministic():
    rows=[row(0,3,0),row(1,5,1),row(2,7,0),row(3,3,1)]
    assert check(cell(rows))==check(cell(list(reversed(rows))))


@pytest.mark.parametrize('field',['direction','distinct','bins','missing','changed','status','count','cross-tab','first','trials','order','base','domain'])
def test_checker_rejects_cycle_corruptions(field):
    c=useful();r=s.enumerate_cycles(c);t=r['trials'][0]
    if field=='direction':t['direction']=-1
    elif field=='distinct':t['distinct_contents']=2
    elif field=='bins':t['after_bins'][0][0]+=1
    elif field=='missing':t['additional_uncertified_ids']=['x']
    elif field=='changed':t['changed_inventory_ids']=[]
    elif field=='status':t['status']='assignment-unchanged'
    elif field=='count':r['counts']['same-content']+=1
    elif field=='cross-tab':r['counts_by_distinct_contents']['3']['same-content']+=1
    elif field=='first':r['first_certified']=None
    elif field=='trials':r['trials'].pop()
    elif field=='order':r['trials'].reverse()
    elif field=='base':r['original_bins'][0][1]+=1
    else:r['donor_groups']+=1
    with pytest.raises(ValueError):s.verify(c,r)


def test_checker_does_not_call_cycle_or_swap_producer(monkeypatch):
    c=useful();r=s.enumerate_cycles(c)
    def fail(*a,**k):raise AssertionError('producer reused')
    monkeypatch.setattr(s,'enumerate_cycles',fail);monkeypatch.setattr(s.previous,'enumerate_swaps',fail)
    assert s.verify(c,r)['verdict']=='verified-cell-three-cycle-feasibility'


@pytest.mark.parametrize('field',['shape','zero','W','Z'])
def test_literal_checker_guards(field):
    c=useful();r=s.enumerate_cycles(c);a=c['rows'][0]
    if field=='shape':a['word']='00'
    elif field=='zero':a['word']=a['word'].replace('(0)','(1)')
    else:a['features'][field]+=1
    with pytest.raises(ValueError):s.verify(c,r)


@pytest.mark.parametrize('limit',['trial','updates','types'])
def test_hard_resource_limits(limit):
    c=useful()
    with pytest.raises((s.Limit,ValueError)):
        if limit=='trial':s.enumerate_cycles(c,trial_limit=1)
        elif limit=='updates':s.enumerate_cycles(c,update_limit=0)
        else:s.verify(c,s.enumerate_cycles(c),type_limit=0)


def test_random_small_pools_against_full_pair_enumeration():
    rng=random.Random(61103)
    for repeat in range(18):
        rows=[row(i,rng.choice([3,5,7]),rng.randrange(3)) for i in range(8)]
        for i in (0,2,4):
            if rng.randrange(2):rows[i]['context']['stop_parent']=rows[i+1]['context']['stop_parent']=dict(start=100*i,stop=100*i+180)
        c=cell(rows);r=check(c);identities=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
        for t in r['trials']:
            changed=deepcopy(rows);u,v,w=[int(i[1:]) for i in t['donors']]
            destinations=(v,w,u) if t['direction']==1 else (w,u,v)
            for source,dest in zip((u,v,w),destinations):
                changed[dest]['word']=rows[source]['word'];changed[dest]['features']=deepcopy(rows[source]['features'])
            assert Counter(x['word'] for x in changed)==Counter(x['word'] for x in rows)
            after,_=bins(changed,identities)
            if t['status'].startswith('feasible-'):assert t['after_bins']==after and all(sum(a)==sum(b) for a,b in zip(c['expected'],after))
            elif t['status']=='changes-inventory-pair-totals':assert t['changed_total_ids']==[i['id'] for i,a,b in zip(identities,c['expected'],after) if sum(a)!=sum(b)]
            else:assert after==c['expected']


def test_three_local_targets_collapse_identically_after_two_passes():
    def P(text):return re.sub(r'\(([01]+)\)',lambda m:'1' if set(m[1])=={'1'} else '0',text)
    words=['(11(000)1)','(0(10))','((01)1111)'];base='1('+'1'.join(words)+')0'
    for permuted in (words[-1:]+words[:-1],words[1:]+words[:1]):
        source='1('+'1'.join(permuted)+')0'
        assert len(source)==len(base) and P(P(source))==P(P(base))=='1(01010)0'
