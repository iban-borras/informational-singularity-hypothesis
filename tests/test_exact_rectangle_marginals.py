from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations
import pytest
from v2.predictive_growth import exact_rectangle_marginals as s


def physical(N,rg,rh,mc,md):
    bins=Counter()
    for cs in combinations(range(N),mc):
        for ds in combinations([i for i in range(N) if i not in cs],md):
            a=sum(i<rg for i in cs);c=sum(rg<=i<rg+rh for i in cs)
            b=sum(i<rg for i in ds);d=sum(rg<=i<rg+rh for i in ds)
            bins[a*d,b*c]+=1
    return bins


@pytest.mark.parametrize('p',[(6,2,3,2,2),(7,1,4,1,3),(8,3,2,3,2),(4,2,2,2,2),(5,0,3,2,1),(5,2,3,0,2),(5,2,2,1,0),(0,0,0,0,0),(6,1,1,1,1),(6,3,3,1,5)])
def test_literal_assignments_with_repetitions(p):
    law=s.distribution(*p);actual={(a,b):F(w,law['denominator']) for a,b,w in law['weights']}
    raw=physical(*p);total=sum(raw.values());expect={k:F(v,total) for k,v in raw.items()}
    assert actual==expect
    alt,den=s.column_distribution(*p)
    assert actual=={k:F(v,den) for k,v in alt.items()}
    supported=sum(w for (a,b),w in raw.items() if a+b)
    mu=sum((F(b,a+b)*w for (a,b),w in raw.items() if a+b),F())/supported if supported else None
    assert law['mean']==(str(mu) if mu is not None else None)
    assert F(law['support_probability'])==F(supported,total)


def fixture():
    ids=[101,202];models=[];cells={};rows=[2,3,1];cols=[2,2,2]
    polys=[[dict(quadratic=[[0,4,1]]),dict(quadratic=[[1,3,1]])],[dict(quadratic=[[4,8,1]]),dict(quadratic=[[5,7,1]])]]
    records=[]
    for cs in combinations(range(6),2):
        for ds in combinations([i for i in range(6) if i not in cs],2):
            values=[0 if i in cs else 1 if i in ds else 2 for i in range(6)]
            table=[[values[a:b].count(c) for c in range(3)] for a,b in [(0,2),(2,5),(5,6)]];flat=sum(table,[])
            bs=[[flat[p['quadratic'][0][0]]*flat[p['quadratic'][0][1]] for p in pair] for pair in polys]
            lost=[i for i,(a,b) in zip(ids,bs) if a+b==0];score=sum((F(b,a+b) for a,b in bs),F())/2 if not lost else None
            records.append(dict(index=len(records),bins=bs,score=str(score) if score is not None else None,lost_support_inventory_ids=lost))
    for bank in s.BANKS:
        for depth in s.DEPTHS:
            label=f'{bank}:B{depth}';models.append(dict(label=label,row_margins=rows,column_margins=cols,polynomials=deepcopy(polys)))
            good=[F(r['score']) for r in records if r['score'] is not None]
            cells[label]=dict(attempts=len(records),records=deepcopy(records),core_support=len(good),means=dict(core=str(sum(good,F())/len(good))))
    return dict(inventory_ids=ids,models=models),dict(inventory_ids=ids,cells=cells)


def test_sample_balances_and_all_profiles():
    a,c=fixture();r=s.build(a,c);p=s.verify(a,c,r)
    assert p['marginals_checked']==12 and p['records_checked']==540
    for cell in r['cells'].values():
        v=cell['means'];assert F(v['total_difference'])==F(v['conditioning_contrast'])+F(v['sampling_discrepancy'])
        assert F(v['sampling_discrepancy'])==0  # Full physical census, including repeats.
    assert all(not x for b in r['strict_b23_peak'].values() for x in b.values())


def test_zero_support_undefined_sample():
    a,c=fixture()
    for cell in c['cells'].values():
        for r in cell['records']:r.update(bins=[[0,0],[0,0]],score=None,lost_support_inventory_ids=[101,202])
        cell['core_support']=0;cell['means']['core']=None
    r=s.build(a,c);s.verify(a,c,r)
    assert r['cells']['old:B22']['means']['sample_marginal'] is None
    assert r['cells']['old:B22']['means']['exact_marginal'] is not None
    assert r['strict_b23_peak']['old']['joint'] is None


@pytest.mark.parametrize('mutation',['weights','support','mean','coordinates','own_support','total_difference','profile','scope'])
def test_corruption_rejected(mutation):
    a,c=fixture();r=s.build(a,c);cell=r['cells']['old:B22'];entry=cell['inventories'][0]
    if mutation=='weights':
        w=entry['distribution']['weights'];w[0][2]+=1;w[-1][2]-=1
    elif mutation=='support':entry['distribution']['support_probability']='1'
    elif mutation=='mean':entry['distribution']['mean']='1/7'
    elif mutation=='coordinates':entry['coordinates'][0]=2
    elif mutation=='own_support':entry['own_support']+=1
    elif mutation=='total_difference':cell['means']['total_difference']='1'
    elif mutation=='profile':r['profiles']['old']['joint'][0]='1'
    else:r['independent_inventories']=True
    with pytest.raises(ValueError):s.verify(a,c,r)


def test_independent_verifier(monkeypatch):
    a,c=fixture();r=s.build(a,c)
    def fail(*args,**kw):raise AssertionError('producer reused')
    for name in ('build','distribution','rectangle','average','differences','strings'):monkeypatch.setattr(s,name,fail)
    s.verify(a,c,r)


def test_orientation_is_relevant():
    a,c=fixture();r=s.build(a,c)
    a['models'][0]['polynomials'][0].reverse()
    with pytest.raises(ValueError):s.verify(a,c,r)


@pytest.mark.parametrize('p',[(-1,0,0,0,0),(5,4,2,1,1),(5,2,2,3,3),(5,1.5,2,1,1)])
def test_bad_margins(p):
    with pytest.raises(ValueError):s.distribution(*p)


def test_equal_content_margins_symmetry():
    law=s.distribution(8,2,5,3,3)
    assert law['mean']=='1/2'
    weights={(a,b):w for a,b,w in law['weights']}
    assert all(weights[b,a]==w for (a,b),w in weights.items())


def test_guard_stop():
    def stop():raise RuntimeError('ceiling')
    with pytest.raises(RuntimeError):s.distribution(6,2,3,2,2,stop)


def test_source_record_mutation():
    a,c=fixture();r=s.build(a,c);c['cells']['old:B22']['records'][0]['score']='1'
    with pytest.raises(ValueError):s.verify(a,c,r)


def test_permuted_content_coordinates():
    a,c=fixture();mapping=[2,0,1]
    for m in a['models']:
        for pair in m['polynomials']:
            for p in pair:
                u,v,k=p['quadratic'][0]
                p['quadratic']=[[u//3*3+mapping[u%3],v//3*3+mapping[v%3],k]]
    r=s.build(a,c);s.verify(a,c,r)
    assert r['cells']['old:B22']['inventories'][0]['coordinates']==[0,1,2,0]


def test_exact_empty_support_undefined():
    a,c=fixture()
    for m in a['models']:m['column_margins']=[0,0,6]
    for cell in c['cells'].values():
        for r in cell['records']:r.update(bins=[[0,0],[0,0]],score=None,lost_support_inventory_ids=[101,202])
        cell['core_support']=0;cell['means']['core']=None
    r=s.build(a,c);s.verify(a,c,r)
    assert all(v is None for v in r['cells']['old:B22']['means'].values())


def test_negative_class_coordinate_rejected():
    a,c=fixture();r=s.build(a,c)
    a['models'][0]['polynomials'][0]=[dict(quadratic=[[-3,4,1]]),dict(quadratic=[[-2,3,1]])]
    with pytest.raises(ValueError,match='Independent crossed-bin coordinates'):s.verify(a,c,r)


@pytest.mark.parametrize('error,status',[(OSError('late summary write'),'stopped-invalid'),(MemoryError('late resource ceiling'),'stopped-resource')])
def test_runner_late_save_failure(monkeypatch,tmp_path,error,status):
    import json,time
    import hsi_v2_b_exact_rectangle_marginals as runner
    validation=tmp_path/'validation.json';validation.write_text(json.dumps(dict(status='passed',code={},plan_sha256='H',authority_sha256='H',auditor_verdict='APPROVE',evidence={},prior_compute_seconds=0)))
    plan=tmp_path/'plan.md';plan.write_text('fixture');auth=tmp_path/'auth.md';auth.write_text('fixture')
    monkeypatch.setattr(runner,'BASE',tmp_path);monkeypatch.setattr(runner,'PLAN',plan);monkeypatch.setattr(runner,'AUTH',auth);monkeypatch.setattr(runner,'VALIDATION',validation)
    monkeypatch.setattr(runner,'sha',lambda p:'H');monkeypatch.setattr(runner,'code',lambda:{})
    monkeypatch.setattr(runner,'inputs',lambda b:(None,None))
    monkeypatch.setattr(runner.study,'build',lambda *a:dict(profiles={},strict_b23_peak={}))
    monkeypatch.setattr(runner.study,'verify',lambda *a:dict(records_checked=49152,marginals_checked=120,verdict='fixture'))
    class FakeBudget:
        def __init__(self,folder):self.folder=folder;self.start=time.monotonic();self.peak=0;self.inputs={}
        def begin(self,*a):pass
        def guard(self):pass
        def progress(self,*a):pass
        def save(self,name,value):
            if name=='summary.json':raise error
            (self.folder/name).write_text(json.dumps(value))
    monkeypatch.setattr(runner,'Budget',FakeBudget)
    output=tmp_path/'run';monkeypatch.setattr(runner.sys,'argv',['fixture','--execute','--root-dir',str(output),'--plan-sha256','H','--validation-sha256','H'])
    with pytest.raises(type(error)):runner.main()
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']==status and manifest['failure'] is not None
