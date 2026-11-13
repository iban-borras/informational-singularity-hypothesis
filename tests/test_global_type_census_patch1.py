import copy
import json
import pytest
import hsi_v2_b_global_type_census_patch1 as runner


def test_actual_legacy_copy_schemas_and_mutations():
    bindings=json.loads((runner.REFERENCE/'source_bindings.json').read_text())['bindings']
    assert 'source_summary' in bindings['copies']['23'] and 'source_summary' not in bindings['copies']['24']
    for d in ('23','24'):
        c=bindings['copies'][d];before=bindings['bindings'][str(int(d)-1)];after=bindings['bindings'][d]
        runner.check_copy(c,before,after)
        for badsummary in (None,{},dict(after['summary'],chars=1)):
            bad=copy.deepcopy(c);bad['source_summary']=badsummary
            with pytest.raises(ValueError):runner.check_copy(bad,before,after)
        for key,value in (('slice_sha256','bad'),('start',1),('split_pairs',1),('method','summary-equal')):
            bad=copy.deepcopy(c);bad['copies'][1][key]=value
            with pytest.raises(ValueError):runner.check_copy(bad,before,after)
        bad=copy.deepcopy(c);bad['source_sha256']='bad'
        with pytest.raises(ValueError):runner.check_copy(bad,before,after)
        bad=copy.deepcopy(after);bad['summary']['chars']=1
        with pytest.raises(ValueError):runner.check_copy(c,before,bad)
