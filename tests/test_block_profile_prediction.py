from copy import deepcopy
import json
import math
import re

import pytest

import hsi_v2_b_block_profile_prediction as runner
from v2.predictive_growth import block_profile_prediction as study
from v2.predictive_growth.grammar_module_bank import word
from tests.test_first_divergence import literal_check,counts


def rows():
    return [dict(label=str(i),split='calibration',policy='shifted' if i%2 else 'original',
        target=2*i+1,vectors={m:[i,7] for m in study.MODELS[2:]}) for i in range(4)]


def test_disjoint_source_only_selection_inventory_and_admission():
    text='((01)0)(101)1(0011)((0))10'*500;g=word(text)
    geos={p:(100000,100000,1) for p in ('original','shifted')}
    frame,_=study.cuts.embedding(g,g.root,0)
    descriptors={p:study.cuts.descriptor(g,frame,v,512) for p,v in geos.items()}
    old=[dict(start=2000,stop=2100)]
    ws=study.select(len(text),descriptors,old,width=8,count=8)
    assert ws==study.select(len(text),descriptors,old,width=8,count=8)
    assert all(a['stop']<=b['start'] for a,b in zip(ws,ws[1:]))
    assert all(not(max(w['start'],2000)<min(w['stop'],2100)) for w in ws)
    assert all(w['start']>=511 and w['stop']<=len(text)-509 for w in ws)
    result=study.admit(g,geos,descriptors,old,width=8,count=8,needed=1,max_trials=64)
    assert result['status']=='admitted' and len(result['accepted'])==2
    for item in result['accepted']:
        other=study.model_text(g,item['root'],ceiling=20000)
        assert sorted(other)==sorted(text) and other!=text
        f,_=study.cuts.embedding(g,item['root'],0)
        assert all(study.cuts.descriptor(g,f,geo,512)==descriptors[p] for p,geo in geos.items())
        assert {result['windows'][i]['split'] for i in item['pair']}=={item['split']}
    immobile=word('0'*12000);f,_=study.cuts.embedding(immobile,immobile.root,0)
    ds={p:study.cuts.descriptor(immobile,f,v,512) for p,v in geos.items()}
    stopped=study.admit(immobile,geos,ds,[],width=8,count=8,needed=1)
    assert stopped['status']=='bounded-feasibility-stop' and not stopped['attempts']


@pytest.mark.parametrize('text',['(00101)(1)0((01))','0'*2000,'()((010))'])
def test_join_halos_support_deduplication_and_unresolved(text):
    g=word(text);e=study.trace.Engine(g);marks=[dict(label=str(p),point=p) for p in range(len(text)+1)]
    result=study.join_summary(e,g.root,marks,half=8);supports=set();unknown=0
    leaves=[(m.start(),m.end()) for m in re.finditer(r'\([01]+\)',text)]
    for p in range(len(text)+1):
        a,b=max(0,p-8),min(len(text),p+8)
        left=[i for i in range(a,p) if text[i] in '()'];right=[i for i in range(p,b) if text[i] in '()']
        unknown+=not left or not right
        if left and right and (left[-1],right[0]+1) in leaves:supports.add((left[-1],right[0]+1))
    assert result['leaf_savings']==sum(b-a-3 for a,b in supports)
    assert result['unresolved']==unknown


def test_profile_aggregation_spatial_order_and_future_exclusion():
    dispatch={'inner':[[0,10,False],[10,20,True]]}
    base=dict(input={'chars':20},dispatch=dispatch,chunks=[dict(input_chars=[0,10],retained={'chars':10,'bits':7}),dict(input_chars=[10,20],retained={'chars':10,'bits':7})],output=dict(chars=20,bits=14,ones=3))
    first=deepcopy(base);first['chunks'][0]['retained'].update(chars=14,bits=9);first['chunks'][1]['retained'].update(chars=6,bits=5)
    d=dict(schedule={'inner':[1,2]},contexts=[dict(depth=1,mask='(***)')]);j=dict(leaf_savings=2,unresolved=0)
    feature=study.vectors(first,d,j,base,d,j,'original','c00')
    profile=feature['profiles']['32'];assert list(map(sum,zip(*profile)))==[0,0]
    shuffled=[profile[i] for i in feature['shuffle_order']]
    assert sorted(shuffled)==sorted(profile) and study.moments(shuffled)!=study.moments(profile)
    assert [len(feature['vectors'][m]) for m in study.MODELS[2:]]==[4,7,9,13,13,13]
    first['target']=999999;first['whole_prune']={'bits':-999}
    assert study.vectors(first,d,j,base,d,j,'original','c00')==feature
    bad=deepcopy(base);bad['dispatch']['inner'][0][1]=9
    with pytest.raises(ValueError,match='Aligned'):study.bins(first,bad,8)


def test_ridge_closed_form_constant_scale_and_calibration_only():
    training=rows();models=study.fit(training)
    # z has mean zero, sum z^2=4. y-mean=2*(i-1.5), so beta=8*std/5.
    std=math.sqrt(1.25)
    for m in models['models'].values():
        assert m['mean']==[1.5,7] and m['scale']==pytest.approx([std,1])
        assert m['coefficients']==pytest.approx([8*std/5,0]) and m['intercept']==4
    before=deepcopy(models);x={m:[100,7] for m in study.MODELS[2:]}
    pred=study.predict(models,x,'original');assert pred['G']==pytest.approx(4+98.5*8/5)
    assert models==before and pred['C']==3 and pred['Z']==0
    training[0]['split']='evaluation'
    with pytest.raises(ValueError,match='Calibration'):study.fit(training)
    with pytest.raises(ValueError,match='excludes futures'):study.predict(models,x|{'target':100},'original')


def test_prediction_persisted_before_target_and_target_corruption(tmp_path):
    b=runner.Budget(tmp_path);models=study.fit(rows());b.save('models.json',models);digest=runner.sha(tmp_path/'models.json')
    vectors={m:[2,7] for m in study.MODELS[2:]}
    def target():
        saved=json.loads((tmp_path/'probe_prediction.json').read_text())
        assert saved['before_second_pass'] and saved['model_sha256']==digest
        assert saved['predictions']==study.predict(models,vectors,'original')
        return -987654321
    predictions,value=runner.save_forecast_then_target(b,'probe',models,vectors,'original',target)
    assert value==-987654321 and predictions==study.predict(models,vectors,'original')
    assert runner.sha(tmp_path/'models.json')==digest


def test_score_gates_policy_failure_zero_comparator_and_sign():
    test=[dict(split='evaluation',policy=p,target=10,predictions={m:(9 if m=='P32' else 0) for m in study.MODELS}) for p in ('original','shifted')]
    scored=study.score(test);assert scored['combined_profile_usefulness'] and scored['spatial_profile_contribution']
    assert scored['metrics']['all']['Z']['sign_errors']==2 and scored['metrics']['all']['P32']['sign_errors']==0
    bad=deepcopy(test);bad[0]['predictions']['E']=10
    assert not study.score(bad)['combined_profile_usefulness']
    for row in bad:row['predictions']['E']=row['predictions']['P32']=10
    assert not study.score(bad)['combined_profile_usefulness']
    with pytest.raises(ValueError,match='Evaluation'):study.score(rows())


def test_complete_cell_graph_rope_literal_and_pre_target_prediction(tmp_path,monkeypatch):
    geometry=(10000,10000,1);monkeypatch.setattr(runner,'GEOMETRIES',{'original':geometry})
    text='(((01)0)(101)1(0011)((0))10)'*3;g=word(text)
    b=runner.Budget(tmp_path);e,f=study.trace.graph_engine(g);d=e.descriptor(f,geometry,lambda:None)
    marks=[dict(label='a',point=9),dict(label='b',point=30)]
    baseline,result=runner.cell(b,dict(label='baseline',split='reference',marks=marks),g.encode(1<<20), 'original',d)
    frame='('+text+'0)1';h1=literal_check(frame,geometry,marks,baseline['first'])
    h2=re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),h1)
    assert result['target_counts']['output']==counts(h2)
    feature=study.vectors(baseline['first'],baseline['descriptor'],baseline['joins'],baseline['first'],baseline['descriptor'],baseline['joins'],'original','e00')['vectors']
    training=[dict(label=str(i),split='calibration',policy=p,target=i,vectors=feature) for i,p in enumerate(('original','shifted'))]
    models=study.fit(training);b.save('models.json',models)
    _,other=runner.cell(b,dict(label='e00',split='evaluation',marks=marks),g.encode(1<<20),'original',d,baseline,models)
    assert other['status']=='verified' and other['target']==0
    forecast=json.loads((tmp_path/'e00_original_prediction.json').read_text());assert forecast['predictions']==other['predictions']
    events=[json.loads(line)['phase'] for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert events.index('e00_original: prediction persisted before H2')<events.index('e00_original: Graph H2 target')<events.index('e00_original: Rope H2 target')
