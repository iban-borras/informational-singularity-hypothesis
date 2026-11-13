import copy
import pytest
from v2.predictive_growth import seam_repair as s
from v2.predictive_growth.seam_repair_validation import validate


def test_same_prefix_different_suffix_changes_rank():
    prefix='((0)';a=s.scan(prefix+'(1))',len(prefix),1);b=s.scan(prefix+'((1)))',len(prefix),1)
    assert a['root_rank']==2 and b['root_rank']==3
    assert a['seam_state']==b['seam_state']
    assert validate(a,prefix+'(1))')['status']==validate(b,prefix+'((1)))')['status']=='verified'


def test_first_close_ignores_later_suffix():
    a=s.scan('((0)(1))111((1))',4,1)
    assert a['word']=='((0)(1))' and a['close']==7
    validate(a,'((0)(1))111((1))')


def test_missing_close_is_unresolved():
    assert s.scan('((0)(1)',4,1)['status']=='unresolved'


def test_close_before_seam_does_not_fake_crossing():
    assert s.scan('(0)(1)',4,0)['status']=='closed-before-seam'


def test_cap(monkeypatch):
    monkeypatch.setattr(s,'CAP',5)
    with pytest.raises(ValueError):s.scan('((0)(1))',4,1)


def test_tampered_close_rank_state_and_rival_rejected():
    original=s.scan('((0)((1)))',4,1)
    for mutation in [lambda r:r.update(root_rank=9),lambda r:r.update(path=[]),lambda r:r.update(close=0),lambda r:r.update(scanned_chars=1),
                     lambda r:r['seam_state'][0].update(completed_max=8),lambda r:r.update(max_rival_witnesses=[])]:
        r=copy.deepcopy(original);mutation(r)
        with pytest.raises(ValueError):validate(r,'((0)((1)))')
