from copy import deepcopy
import json

import pytest

import hsi_v2_b_fixed_predictor_robustness as run
from v2.predictive_growth import fixed_predictor_robustness as study
from v2.predictive_growth.grammar_module_bank import word


def fixture():
    families={f'a{i:02d}':f for i,f in enumerate(study.FAMILIES*3)}
    rows=[dict(control=c,label=c+'_'+p,split='evaluation',policy=p,target=100,
        predictions={m:90. if m in ('E','P8') else 0. for m in study.prior.MODELS}) for c in families for p in ('original','shifted')]
    return rows,families


def test_family_boundaries_exact_rational_distance_and_delta():
    a=dict(start=0,delta=0,mask_sha256='a');b=dict(start=15,delta=0,mask_sha256='b')
    assert study.family(a,b,120)=='near_zero'
    b['start']=16;assert study.family(a,b,120) is None
    b['start']=40;assert study.family(a,b,120)=='far_zero'
    a['delta']=b['delta']=-2;assert study.family(a,b,120)=='far_nonzero'
    b['delta']=2;assert study.family(a,b,120) is None


def test_source_selection_and_four_disjoint_admitted_families():
    text='((01)0)(101)1(0011)((0))10'*500;g=word(text);geo={p:(100000,100000,1) for p in ('original','shifted')}
    root,_=study.cuts.embedding(g,g.root,0);ds={p:study.cuts.descriptor(g,root,v,1) for p,v in geo.items()}
    old=[dict(start=2000,stop=2100)];a=study.admit(g,geo,ds,old,width=8,count=64,half=1,needed=1)
    assert a['status']=='admitted' and len(a['accepted'])==4
    assert len({i for r in a['accepted'] for i in r['pair']})==8
    assert [r['family'] for r in a['accepted']]==list(study.FAMILIES)
    assert study.select(len(text),ds,old,8,64,1)==[{k:w[k] for k in ('id','stratum','start','stop')} for w in a['windows']]
    for item in a['accepted']:
        other=study.prior.model_text(g,item['root'],ceiling=20000)
        assert sorted(other)==sorted(text) and other!=text
        i,j=item['pair'];assert study.family(a['windows'][i],a['windows'][j],len(text))==item['family']
        frame,_=study.cuts.embedding(g,item['root'],0)
        assert all(study.cuts.descriptor(g,frame,v,1)==ds[p] for p,v in geo.items())
    assert all(max(w['start'],2000)>=min(w['stop'],2100) for w in a['windows'])
    assert study.select(2,ds,[],8,64,1)==[]
    stopped=study.admit(g,geo,ds,old,width=8,count=64,half=1,needed=1,max_trials=0)
    assert stopped['status']=='bounded-feasibility-stop' and not stopped['accepted']


def test_distributed_success_and_concentrated_false_positive():
    rows,families=fixture();result=study.score(rows,families)
    assert all(v['passed'] for v in result['gates'].values())
    for row in rows:
        row['target']=10000 if row['control']=='a00' else 1
        row['predictions']['E']=row['predictions']['P8']=9990 if row['control']=='a00' else 100
    result=study.score(rows,families)
    for gate in result['gates'].values():
        assert gate['conditions']['overall_20pct'] and not gate['passed']
        assert not gate['conditions']['survives_every_deletion'] and not gate['conditions']['distributed_controls']


def test_policy_worsening_and_perfect_comparator_prevent_pass():
    rows,families=fixture()
    for r in rows:
        r['predictions']['C']=99 if r['policy']=='original' else 0
    result=study.score(rows,families)
    assert result['gates']['E']['conditions']['overall_20pct']
    assert not result['gates']['E']['conditions']['no_policy_worsening']
    for r in rows:r['predictions']['C']=r['predictions']['E']=r['target']
    assert not study.score(rows,families)['gates']['E']['conditions']['overall_20pct']
    with pytest.raises(ValueError,match='coverage'):study.score(rows[:-1],families)


def test_feasibility_stop_preserves_exact_model_and_never_fits_or_evolves(tmp_path,monkeypatch):
    def save(p,x):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(x if isinstance(x,bytes) else json.dumps(x).encode());return p
    source=tmp_path/'old';recent=tmp_path/'recent';output=tmp_path/'output';output.mkdir()
    model_bytes=b'{"locked":true}\n';model=save(recent/'models.json',model_bytes)
    payload=save(tmp_path/'source.bin',word('((01)0)').encode(1<<20))
    old=save(source/'admission.json',dict(baseline_descriptors={},windows=[]));new=save(recent/'admission.json',dict(windows=[]))
    cert=save(source/'source_certificate.json',dict(terminal_state=0,path=str(payload)))
    entries=[dict(path=p.relative_to(tmp_path).as_posix(),sha256=run.sha(p),bytes=p.stat().st_size) for p in (model,payload,old,new,cert)]
    package=save(tmp_path/'package.json',dict(entries=entries))
    for name,value in dict(ROOT=tmp_path,SOURCE=recent,PACKAGE=package,PACKAGE_SHA=run.sha(package),MODEL_SHA=run.sha(model)).items():monkeypatch.setattr(run,name,value)
    monkeypatch.setattr(run.previous,'SOURCE_AL',source)
    monkeypatch.setattr(study,'admit',lambda *a,**kw:dict(status='bounded-feasibility-stop',accepted=[],windows=[],attempts=[]))
    def forbidden(*a,**kw):raise AssertionError('No fit or response is authorized after infeasible admission')
    monkeypatch.setattr(study.prior,'fit',forbidden);monkeypatch.setattr(run.previous,'cell',forbidden)
    result=run.run(run.Budget(output))
    assert result['new_response_cells']==0 and (output/'models.json').read_bytes()==model_bytes
