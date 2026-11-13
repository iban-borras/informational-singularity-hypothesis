from copy import deepcopy
import pytest
from v2.predictive_growth import trim_ancestry as study
from v2.predictive_growth import trim_ancestry_readout as check
from tests.test_trim_ancestry import engines,score_fixture


def fixture():
    e,root=engines('1'*10+'(000)'+'01'*5)[0]
    _,old=study.trace.pass_report(e,root,(100,15,5),[]);aq=study.prior.contrast(e,root,old)
    return old,aq,study.census(e,root,old,aq)


@pytest.mark.parametrize('defect',['categories','point','width','subset','coverage','output','seam','row','drop'])
def test_saved_ancestry_rejects_corruption(defect):
    old,aq,new=fixture();assert check.verify_ancestry(old,aq,new)>0
    row=new['rows'][1]
    if defect=='categories':row['categories']['outside']['bits']+=1
    elif defect=='point':row['proof']['point']+=1
    elif defect=='width':row['proof']['pruned_offset']+=1
    elif defect=='subset':new['b6aq_restored_subset']['bits']+=1
    elif defect=='coverage':new['classified_removed_chars']-=1
    elif defect=='output':new['outside_restored_counts']['bits']+=1
    elif defect=='seam':row['proof']['seam']['crosses']=True
    elif defect=='row':new['rows'].pop()
    else:row['drop']-=1
    with pytest.raises(ValueError):check.verify_ancestry(old,aq,new)


def test_saved_mixed_leaf_and_count_verification():
    e,root=engines('1'*10+'(00111)'+'01'*10)[0]
    _,old=study.trace.pass_report(e,root,(100,15,5),[]);aq=study.prior.contrast(e,root,old)
    new=study.census(e,root,old,aq);assert check.verify_ancestry(old,aq,new)>0
    row=next(r for r in new['rows'] if r['proof'] and r['proof']['support'])
    row['proof']['leaf']['value']=1-row['proof']['leaf']['value']
    with pytest.raises(ValueError):check.verify_ancestry(old,aq,new)


def test_independent_signed_score_checks():
    rows=score_fixture();score=study.score(rows);check.verify_scores(rows,score)
    bad=deepcopy(score);bad['all_four_robust_to_mixed_treatment']=True
    with pytest.raises(ValueError):check.verify_scores(rows,bad)
    rows[4]['effects']['plan_on_reference']['outside_restored_counts']['bits']=-30
    rows[4]['mixed_treatment_envelopes']['plan_on_reference']=[-32,-29]
    score=study.score(rows);check.verify_scores(rows,score)
    assert score['event_checks'][0]['no_mixed_choice_attenuates']
