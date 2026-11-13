from copy import deepcopy
import pytest
from tests.test_partition_crossover import rows_fixture
from v2.predictive_growth import partition_crossover as study
from v2.predictive_growth import partition_crossover_readout as check
from v2.predictive_growth.grammar_module_bank import word


@pytest.mark.parametrize('defect',['event','dominance','separation','metric','sign'])
def test_score_corruption_rejected(defect):
    rows=rows_fixture();s=study.score(rows);check.verify_scores(rows,s);bad=deepcopy(s)
    if defect=='event':bad['event_prediction_20pct']['K']=False
    if defect=='dominance':bad['event_dispatch_dominance_20pct']=False
    if defect=='separation':bad['class_separation']=False
    if defect=='metric':bad['metrics']['event']['K']['mae']=[19,1]
    if defect=='sign':bad['metrics']['event']['K']['sign_errors']=4
    with pytest.raises(ValueError):check.verify_scores(rows,bad)


@pytest.mark.parametrize('defect',['component','effect','interaction','forecast','residual','chunk'])
def test_saved_factorial_corruption_rejected(defect):
    g=word('(001)00101(101)0010');_,r=study.trace.pass_report(study.trace.Engine(g),g.root,(11,7,2),[])
    reports=dict.fromkeys(('00','01','10','11'),r);p=study.forecast(r,r['dispatch']);row=study.factorial(reports,p)|dict(prediction=p)
    check.verify_cell(reports,row,p);bad=deepcopy(row);rr=deepcopy(reports)
    if defect=='component':bad['components']['00']['bits']['S']+=1
    if defect=='effect':bad['effects']['plan_on_reference']['bits']['T']+=1
    if defect=='interaction':bad['interaction']['bits']+=1
    if defect=='forecast':bad['prediction']['predictions']['K'][0]+=1
    if defect=='residual':bad['plan_residuals']['K']['plan_on_reference'][0]+=1
    if defect=='chunk':rr['00']['chunks'][0]['retained']['bits']+=1
    with pytest.raises(ValueError):check.verify_cell(rr,bad,p)
