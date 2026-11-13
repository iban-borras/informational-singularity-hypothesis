import copy
import json

import pytest
import hsi_v2_b_joint_weight_growth_b24 as runner
import hsi_v2_b_joint_weight_growth_b24_readout as checker
import hsi_v2_b_profile_intensity as engines


def census(text): return runner.study.joint.forest.measure(engines.literal_graph(text).encode(128<<20))
def ck(ok, label): assert ok, label


@pytest.mark.parametrize('mutation', ['depth','source','coordinate','split','slice','count'])
def test_B24_certificate_rejects_mixed_binding(mutation):
    before=dict(sha256='A',summary=dict(chars=10));after=dict(sha256='B',summary=dict(chars=30))
    c=dict(status='certified',depth=24,copies_count=2,predecessor_chars=10,predecessor_sha256='A',source_sha256='B',source_summary=after['summary'],
        copies=[dict(start=0,stop=10,method='byte-identical',slice_sha256='A',split_pairs=0),dict(start=12,stop=22,method='byte-identical',slice_sha256='A',split_pairs=0)])
    runner.study.certificate(c,before,after)
    bad=copy.deepcopy(c)
    if mutation=='depth':bad['depth']=23
    elif mutation=='source':bad['source_sha256']='C'
    elif mutation=='coordinate':bad['copies'][1]['start']=11
    elif mutation=='split':bad['copies'][0]['split_pairs']=1
    elif mutation=='slice':bad['copies'][0]['slice_sha256']='C'
    else:bad['copies_count']=3
    with pytest.raises(ValueError):runner.study.certificate(bad,before,after)


def test_B24_complete_pipeline_and_saved_cell_tamper(tmp_path):
    word='((0)(1))(((0))';after=word+')1'+word+')'+'((1)(0))'
    before=runner.study.joint.measure(engines.literal_graph(word).encode(128<<20));reference=census(after)
    old_copy=runner.study.joint.forest.subtract_copies(census(word),reference)
    raw=engines.literal_graph(after).encode(128<<20);b=runner.Budget(tmp_path)
    summary=runner.pilot(b,raw,before,reference,runner.study.joint.distribution(reference['histogram']),old_copy)
    a=checker.check(tmp_path,b,raw,ck)
    assert summary['source_depth']==24 and a['method_agreement']
    assert (a['comparison']['old_depth'],a['comparison']['new_depth'])==(23,24)
    assert a['comparison']['protected_copies']['boundary_balance_is_signed_marginal_not_joint_remainder']
    path=tmp_path/'B24_joint.json';bad=json.loads(path.read_text())
    bad['cells'][0]['W']+=1;path.write_text(json.dumps(bad),encoding='utf-8')
    with pytest.raises(AssertionError,match='Every B24 joint cell'):checker.check(tmp_path,b,raw,ck)
