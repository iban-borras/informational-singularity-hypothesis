import copy
import pytest
from v2.predictive_growth.seam_repair import scan
from v2.predictive_growth.seam_repair_validation import validate


def test_frontier_completion_explains_crossing_rank():
    word='((0)((1)(0)))';seam=6
    r=scan(word,seam,1);v=validate(r,word)
    assert v['seam_depth']==3
    assert v['max_rivals_by_seam'][0][0]['location']=='crossing'
    assert v['frontier_completions'][0]['before_max']==1
    assert v['frontier_completions'][0]['completed_later_max']==2
    assert v['root_rank']==3


def test_all_metadata_and_state_are_checked():
    word='((0)((1)(0)))';original=scan(word,6,1)
    changes=[lambda r:r.update(close=999),lambda r:r.update(scanned_chars=1),
             lambda r:r.update(chars=1),lambda r:r.update(word=r['word']+'0'),
             lambda r:r['seam_state'].pop(),lambda r:r.update(max_rival_witnesses=[])]
    for change in changes:
        bad=copy.deepcopy(original);change(bad)
        with pytest.raises(ValueError):validate(bad,word)


def test_negative_outcomes_are_verified_not_auto_accepted():
    prefix='((0)(1)';r=scan(prefix,4,1)
    assert validate(r,prefix)['status']=='verified-unresolved'
    r['scanned_chars']-=1
    with pytest.raises(ValueError):validate(r,prefix)
    closed=scan('(0)(1)',4,0)
    assert validate(closed,'(0)(1)')['status']=='verified-before-seam'
