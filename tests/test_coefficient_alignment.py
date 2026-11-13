from copy import deepcopy
from collections import Counter
from fractions import Fraction
from itertools import permutations
import pytest
from v2.predictive_growth import coefficient_alignment as s


def refresh(cell):
    t=cell['original_table']
    cell['original_bins']=[[p['constant']+sum(k*t[g][c] for g,c,k in p['linear'])+sum(k*t[g][c]*t[h][d] for g,c,h,d,k in p['quadratic']) for p in pair] for pair in cell['polynomials']]
    for i,g in enumerate(cell['classes']):g['members']=list(range(sum(t[i])))


def fixture():
    cell=dict(bank='old',depth='22',contents=['a','b'],classes=[dict(path=[[2,3,1,True]],members=[0,1]),dict(path=[[2,4,3,False]],members=[2,3])],original_table=[[1,1],[1,1]],
              polynomials=[[dict(constant=2,linear=[[0,0,3]],quadratic=[[0,0,1,1,2]]),dict(constant=0,linear=[],quadratic=[[0,1,1,0,1]])]])
    refresh(cell);other=deepcopy(cell);other['bank']='new'
    return dict(status='completed',inventories=[dict(id=251)],cells=[cell,other])


def test_identity_and_all_basis_points():
    data=fixture();r=s.build(data);v=s.verify(data,r)
    assert r['alignable'] and r['comparisons'][0]['formally_equal']
    assert v['formal_bin_evaluations']==44 and v['polynomials_checked']==4


def test_class_and_content_permutations_do_not_change_formula():
    data=fixture();c=data['cells'][1];c['classes'].reverse();c['contents'].reverse();c['original_table']=[row[::-1] for row in c['original_table'][::-1]]
    for pair in c['polynomials']:
        for p in pair:
            p['linear']=[[1-g,1-w,k] for g,w,k in p['linear']]
            p['quadratic']=[[1-g,1-w,1-h,1-v,k] for g,w,h,v,k in p['quadratic']]
    refresh(c);r=s.build(data);s.verify(data,r);assert r['comparisons'][0]['formally_equal']


def test_same_formula_different_margins_and_original_bins():
    data=fixture();data['cells'][1]['original_table']=[[2,1],[0,1]];refresh(data['cells'][1]);r=s.build(data);s.verify(data,r)
    c=r['comparisons'][0];assert c['formally_equal'] and not c['row_margins_equal'] and c['column_margins_equal']


def test_repeated_terms_aggregate_exactly():
    data=fixture();data['cells'][1]['polynomials'][0][0]['linear']=[[0,0,1],[0,0,2],[0,1,0]]
    r=s.build(data);s.verify(data,r);assert r['comparisons'][0]['formally_equal']


@pytest.mark.parametrize('component',['constant','linear','quadratic'])
def test_changed_context_is_reported(component):
    data=fixture();p=data['cells'][1]['polynomials'][0][0]
    if component=='constant':p[component]+=1
    else:p[component][0][-1]+=1
    refresh(data['cells'][1]);r=s.build(data);s.verify(data,r)
    assert r['comparisons'][0]['differences']==[dict(inventory_id=251,bin=0,components=[component])]


@pytest.mark.parametrize('reason',['duplicate-path','different-path','duplicate-content','different-content'])
def test_no_forced_alignment(reason):
    data=fixture();c=data['cells'][1]
    if reason=='duplicate-path':c['classes'][1]['path']=c['classes'][0]['path']
    elif reason=='different-path':c['classes'][1]['path']=[[2,5,4,False]]
    elif reason=='duplicate-content':c['contents']=['a','a']
    else:c['contents']=['a','c']
    r=s.build(data);v=s.verify(data,r);assert not r['alignable'] and v['verdict']=='verified-alignment-not-viable'


@pytest.mark.parametrize('bad',['coefficient','margin','bins','comparison','metadata','scope','same-class-product'])
def test_corruption_rejected(bad):
    data=fixture();r=s.build(data)
    if bad=='coefficient':r['models'][0]['polynomials'][0][0]['quadratic'][0][-1]+=1
    elif bad=='margin':r['models'][0]['row_margins'][0]+=1
    elif bad=='bins':r['models'][0]['original_bins'][0][0]+=1
    elif bad=='comparison':r['comparisons'][0]['formally_equal']=False
    elif bad=='metadata':r['metadata'][0]['label']='wrong'
    elif bad=='scope':r['formal_basis_is_physical']=True
    else:data['cells'][0]['polynomials'][0][0]['quadratic'][0][2]=0
    with pytest.raises(ValueError):s.verify(data,r)


def test_independent_verifier_and_resource_stop(monkeypatch):
    data=fixture();r=s.build(data)
    def stop(*args,**kwargs):raise MemoryError('ceiling')
    with pytest.raises(MemoryError):s.build(data,stop)
    with pytest.raises(MemoryError):s.verify(data,r,stop)
    monkeypatch.setattr(s,'build',stop);assert s.verify(data,r)['producer_reused'] is False


@pytest.mark.parametrize('tokens,rows',[('aabb',[2,2]),('aaabb',[2,1,2]),('abc',[1,2]),('aaaa',[1,3])])
def test_orbit_probability_against_all_distinct_physical_assignments(tokens,rows):
    assignments=set(permutations(tokens));contents=sorted(set(tokens));columns=[tokens.count(x) for x in contents];hist=Counter()
    for word in assignments:
        offset=0;table=[]
        for size in rows:
            table.append(tuple(word[offset:offset+size].count(c) for c in contents));offset+=size
        hist[tuple(table)]+=1
    probabilities=[]
    for table,count in hist.items():
        p=s.table_probability([list(row) for row in table],rows,columns);assert p==Fraction(count,len(assignments));probabilities.append(p)
    assert sum(probabilities)==1


def test_incompatible_table_is_not_a_probability():
    with pytest.raises(ValueError):s.table_probability([[2,0],[0,2]],[1,3],[2,2])


def test_runner_scope():
    import hsi_v2_b_coefficient_alignment as r
    assert len(r.CODE)==len(r.previous.CODE)+3 and r.LIMITS['new_attempts']==0 and r.LIMITS['formal_bin_evaluations']==197040


def cost_fixture():
    data=fixture();data['inventories']=[dict(id=i) for i in range(20)];cells=[]
    for bank in ('old','new'):
        for depth in ('22','23','24'):
            c=dict(bank=bank,depth=depth,contents=[str(i) for i in range(8)],classes=[dict(path=[[2,i+3,i+1,True]],members=list(range(8))) for i in range(5)],original_table=[[1]*8 for _ in range(5)])
            pair=[dict(constant=3,linear=[[g,w,1] for g in range(5) for w in range(8)],quadratic=[[g,w,h,v,1] for g in range(5) for h in range(g+1,5) for w in range(8) for v in range(8)]),dict(constant=1,linear=[],quadratic=[])]
            c['polynomials']=[deepcopy(pair) for _ in range(20)];refresh(c);cells.append(c)
    data['cells']=cells;return data
