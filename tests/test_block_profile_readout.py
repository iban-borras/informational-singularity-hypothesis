from copy import deepcopy
import json
import pytest

from v2.predictive_growth import block_profile_prediction as study
from v2.predictive_growth import block_profile_readout as check
from tests.test_block_profile_prediction import rows
from v2.predictive_growth.grammar_module_bank import word


def test_augmented_model_verification_rejects_parameter_corruption():
    training=rows();models=study.fit(training);check.verify_models(models,training)
    bad=deepcopy(models);bad['models']['P32']['scale'][0]+=1
    with pytest.raises(ValueError):check.verify_models(bad,training)
    bad=deepcopy(models);bad['training_labels'].reverse()
    with pytest.raises(ValueError):check.verify_models(bad,training)


def test_posthoc_support_diagnostic_does_not_change_models():
    training=rows();models=study.fit(training);before=deepcopy(models)
    evaluation=[dict(label='outside',vectors={m:[100,7] for m in study.MODELS[2:]})]
    report=check.support_diagnostics(models,training,evaluation)
    assert models==before
    assert all(r['calibration_centered_numerical_rank']==1 and r['constant_features']==1 and r['evaluation_rows_outside_calibration_coordinate_ranges']==['outside'] for r in report.values())


@pytest.mark.parametrize('defect',['bin','vector','join','shuffle'])
def test_input_profile_reconciliation_rejects_corruption(defect):
    g=word('((01)0)(101)1(0011)((0))10'*3);e=study.trace.Engine(g);geo=(10000,10000,1)
    root,first=study.trace.pass_report(e,g.root,geo,[dict(label='a',point=6)])
    d=e.descriptor(root,geo,lambda:None);j=study.join_summary(e,root,study.trace.next_marks(first))
    profile=dict(first=first,descriptor=d,joins=j,features=study.vectors(first,d,j,first,d,j,'original','c00'))
    profile=json.loads(json.dumps(profile));check.verify_features(profile,profile,'c00','original');bad=deepcopy(profile)
    if defect=='bin':bad['features']['profiles']['32'][0][0]+=1
    if defect=='vector':bad['features']['vectors']['G'][1]+=1
    if defect=='join':bad['joins']['unresolved']+=1
    if defect=='shuffle':bad['features']['shuffle_order'].reverse()
    with pytest.raises(ValueError):check.verify_features(bad,profile,'c00','original')


@pytest.mark.parametrize('defect',['target','prediction','model','future_flag'])
def test_forecast_and_target_reconciliation_rejects_corruption(defect):
    models=study.fit(rows());vectors={m:[2,7] for m in study.MODELS[2:]};pred=study.predict(models,vectors,'original')
    row=dict(policy='original',target=5,target_counts={'output':{'bits':105}},vectors=vectors,predictions=pred)
    saved=dict(before_second_pass=True,model_sha256='fixed',policy='original',vectors=vectors,predictions=pred)
    baseline={'target_counts':{'output':{'bits':100}}};check.verify_forecast(row,saved,models,'fixed',baseline)
    row,saved=deepcopy(row),deepcopy(saved)
    if defect=='target':row['target']+=1
    if defect=='prediction':row['predictions']['P32']+=1
    if defect=='model':saved['model_sha256']='wrong'
    if defect=='future_flag':saved['before_second_pass']=False
    with pytest.raises(ValueError):check.verify_forecast(row,saved,models,'fixed',baseline)


@pytest.mark.parametrize('defect',['mae','sign','gate'])
def test_metrics_and_gate_reconciliation_rejects_corruption(defect):
    test=[dict(split='evaluation',policy=p,target=t,predictions={m:(t-1 if m=='P32' else 0) for m in study.MODELS}) for p,t in [('original',10),('shifted',-10)]]
    report=study.score(test);check.verify_scores(test,report);bad=deepcopy(report)
    if defect=='mae':bad['metrics']['all']['P32']['mae']+=1
    if defect=='sign':bad['metrics']['shifted']['Z']['sign_errors']=0
    if defect=='gate':bad['combined_profile_usefulness']=not bad['combined_profile_usefulness']
    with pytest.raises(ValueError):check.verify_scores(test,bad)
