from copy import deepcopy
import pytest
from tests.test_fixed_predictor_distance import fixture
from v2.predictive_growth import fixed_predictor_distance as study
from v2.predictive_growth import fixed_predictor_distance_readout as check


@pytest.mark.parametrize('defect',['mean','family','control','deletion','gate','incremental'])
def test_saved_metrics_and_distributed_gates_reject_corruption(defect):
    rows,families=fixture();saved=study.score(rows,families);check.verify_scores(rows,families,saved);bad=deepcopy(saved)
    if defect=='mean':bad['metrics']['all']['E']['mae']+=1
    if defect=='family':bad['family_mae']['near']['E']+=1
    if defect=='control':bad['control_mae']['d00']['E']+=1
    if defect=='deletion':bad['leave_one_control_out_mae']['d00']['E']+=1
    if defect=='gate':bad['gates']['E']['passed']=False
    if defect=='incremental':bad['incremental_P8_over_E']=not bad['incremental_P8_over_E']
    with pytest.raises(ValueError):check.verify_scores(rows,families,bad)


def test_empty_selector_must_stop_without_admitted_controls():
    check.verify_admission(dict(windows=[],accepted=[],status='bounded-feasibility-stop'))
    with pytest.raises(ValueError):check.verify_admission(dict(windows=[],accepted=[{}],status='bounded-feasibility-stop'))
