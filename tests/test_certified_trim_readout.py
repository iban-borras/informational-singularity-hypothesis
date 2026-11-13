from copy import deepcopy
import pytest
from v2.predictive_growth import certified_trim as study
from v2.predictive_growth import certified_trim_readout as check
from v2.predictive_growth.grammar_module_bank import word
from tests.test_certified_trim import rows_fixture


@pytest.mark.parametrize('defect',['seam','eligibility','image','drop','restored','total','coverage','schedule'])
def test_certificate_and_count_corruption_rejected(defect):
    g=word('1'*10+'(000)'+'01'*5);e=study.trace.Engine(g)
    _,old=study.trace.pass_report(e,g.root,(100,15,5),[]);new=study.contrast(e,g.root,old)
    check.verify_trim(old,new);bad=deepcopy(new);r=bad['rows'][1]
    if defect=='seam':r['proof']['left_seam']['crosses']=True
    if defect=='eligibility':r['eligible']=False
    if defect=='image':r['proof']['image_sha256']='not-a-digest'
    if defect=='drop':r['new_drop']+=1
    if defect=='restored':r['restored']['bits']+=1
    if defect=='total':bad['adjusted_output']['bits']+=1
    if defect=='coverage':bad['eligible_unions']+=1
    if defect=='schedule':bad['dispatch']['inner'][0][0]+=1
    with pytest.raises(ValueError):check.verify_trim(old,bad)


@pytest.mark.parametrize('defect',['individual','conjunction','coverage','missing'])
def test_score_and_coverage_are_separately_verified(defect):
    rows=rows_fixture();s=study.score(rows);check.verify_scores(rows,s);bad=deepcopy(s)
    if defect=='individual':bad['event_attenuation_checks'][0]['passed']=False
    if defect=='conjunction':bad['all_four_event_effects_attenuated_80pct']=False
    if defect=='coverage':bad['all_event_cells_fully_certified']=True
    if defect=='missing':rows=rows[:-1]
    with pytest.raises(ValueError):check.verify_scores(rows,bad)
