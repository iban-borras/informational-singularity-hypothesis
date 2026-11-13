from copy import deepcopy
import hashlib
from itertools import combinations
import json
import pytest

import hsi_v2_b_fixed_predictor_distance as run
from v2.predictive_growth import fixed_predictor_distance as study
from v2.predictive_growth import fixed_predictor_robustness as original
from v2.predictive_growth.grammar_module_bank import word


def fixture():
    families={f'd{i:02d}':('near' if i%2==0 else 'far') for i in range(12)}
    rows=[dict(control=c,label=c+'_'+p,split='evaluation',policy=p,target=100,
        predictions={m:90. if m in ('E','P8') else 0. for m in study.prior.MODELS}) for c in families for p in ('original','shifted')]
    return rows,families


def source_fixture():
    text='('*12+'((01)0)(101)1(0011)((0))10'*500+')'*12;g=word(text);geos={p:(100000,100000,1) for p in ('original','shifted')}
    frame,_=study.cuts.embedding(g,g.root,0);ds={p:study.cuts.descriptor(g,frame,v,1) for p,v in geos.items()}
    ws=original.select(len(text),ds,[],width=8,count=64,half=1)
    for w in ws:
        node=g.sub(g.root,w['start'],w['stop']);raw=study.prior.model_text(g,node)
        w.update(delta=g.summaries[node].delta,word_sha256=study.prior.digest(raw.encode()),mask_sha256=study.prior.digest(study.cuts.mask(raw).encode()))
    pools={f:[] for f in study.FAMILIES}
    for a,b in combinations(ws,2):
        f=original.family(a,b,len(text))
        if f:pools[f.split('_')[0]].append([a['id'],b['id']])
    for f,ps in pools.items():ps.sort(key=lambda p:(hashlib.sha256(f'B6ao-support-diagnostic:{f}:{p[0]}:{p[1]}'.encode()).digest(),p))
    used=set();pairs=[]
    for _ in range(6):
        for f in pools:
            pair=next(p for p in pools[f] if not used.intersection(p));used.update(pair)
            pairs.append(dict(family=f,pair=pair,delta=ws[pair[0]]['delta']))
    return g,geos,ds,dict(windows=ws,source_summary=study.trace.core.summary(g)),dict(diagnostic_pairs=pairs)


def test_all_fixed_pairs_certified_without_reselection():
    g,geos,ds,saved,proposal=source_fixture();a=study.admit(g,geos,ds,saved,proposal,half=1)
    assert a['status']=='admitted' and len(a['window_checks'])==24
    assert [r['pair'] for r in a['accepted']]==[r['pair'] for r in proposal['diagnostic_pairs']]
    assert [r['family'] for r in a['accepted']]==list(study.FAMILIES)*6
    assert len({i for r in a['accepted'] for i in r['pair']})==24


@pytest.mark.parametrize('defect',['word','mask','delta','reuse','quota'])
def test_fixed_source_or_pair_corruption_rejected(defect):
    g,geos,ds,saved,proposal=source_fixture();i=proposal['diagnostic_pairs'][0]['pair'][0]
    if defect in ('word','mask'):saved['windows'][i][defect+'_sha256']='0'*64
    if defect=='delta':saved['windows'][i]['delta']+=1
    if defect=='reuse':proposal['diagnostic_pairs'][2]['pair']=proposal['diagnostic_pairs'][0]['pair']
    if defect=='quota':proposal['diagnostic_pairs'][0]['family']='far'
    with pytest.raises(ValueError):study.admit(g,geos,ds,saved,proposal,half=1)


def test_full_descriptor_failure_does_not_replace_pair():
    g,geos,ds,saved,proposal=source_fixture();bad=deepcopy(ds);bad['original']['contexts'][0]['depth']+=1
    result=study.admit(g,geos,bad,saved,proposal,half=1)
    assert result['status']=='bounded-feasibility-stop' and not result['accepted'] and len(result['attempts'])==12


def test_two_family_gate_and_single_control_concentration():
    rows,families=fixture();result=study.score(rows,families)
    assert all(v['passed'] for v in result['gates'].values())
    for r in rows:r['predictions']['E']=90 if families[r['control']]=='near' else 210
    assert not study.score(rows,families)['gates']['E']['conditions']['distributed_families']
    for r in rows:
        r['target']=10000 if r['control']=='d00' else 1
        r['predictions']['E']=r['predictions']['P8']=9990 if r['control']=='d00' else 100
    result=study.score(rows,families)
    assert result['gates']['E']['conditions']['overall_20pct'] and not result['gates']['E']['conditions']['survives_every_deletion']


def test_failed_admission_never_fits_or_evolves(tmp_path,monkeypatch):
    def save(p,x):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(x if isinstance(x,bytes) else json.dumps(x).encode());return p
    old=tmp_path/'old';source=tmp_path/'B6an';history=tmp_path/'B6ao';output=tmp_path/'output';output.mkdir()
    model=save(source/'models.json',b'{"locked":true}\n');payload=save(tmp_path/'source.bin',word('((01)0)').encode(1<<20))
    paths=[model,payload,save(old/'admission.json',dict(baseline_descriptors={})),save(old/'source_certificate.json',dict(terminal_state=0,path=str(payload))),
        save(history/'B23_four_families_20261031/admission.json',{}),save(history/'readout_20261031/support_capacity_diagnostic.json',{})]
    package=save(tmp_path/'package.json',dict(entries=[dict(path=p.relative_to(tmp_path).as_posix(),sha256=run.sha(p),bytes=p.stat().st_size) for p in paths]))
    for name,value in dict(ROOT=tmp_path,SOURCE=source,OLD_BASE=history,PACKAGE=package,PACKAGE_SHA=run.sha(package),MODEL_SHA=run.sha(model)).items():monkeypatch.setattr(run,name,value)
    monkeypatch.setattr(run.previous,'SOURCE_AL',old)
    monkeypatch.setattr(study,'admit',lambda *a,**kw:dict(status='bounded-feasibility-stop',accepted=[]))
    def forbidden(*a,**kw):raise AssertionError('No fit/evolution after failed certificate')
    monkeypatch.setattr(study.prior,'fit',forbidden);monkeypatch.setattr(run.previous,'cell',forbidden)
    result=run.run(run.Budget(output));assert result['new_response_cells']==0
    assert (output/'models.json').read_bytes()==model.read_bytes()
