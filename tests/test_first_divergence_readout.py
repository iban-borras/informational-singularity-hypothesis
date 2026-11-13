from copy import deepcopy
import pytest
from v2.predictive_growth import first_divergence as study
from v2.predictive_growth import first_divergence_readout as check
from v2.predictive_growth.grammar_module_bank import word


@pytest.mark.parametrize('defect',['mass','trim','coordinate','landmark'])
def test_saved_accounting_rejects_corruption(defect):
    g=word('((01)0)(101)1(0011)((0))10'*4)
    _,r=study.pass_report(study.Engine(g),g.root,(31,11,3),[dict(label=str(p),point=p) for p in range(10)])
    assert check.verify_report(r)>0
    bad=deepcopy(r)
    if defect=='mass':bad['output']['bits']+=1
    if defect=='trim':bad['chunks'][1]['removed']['chars']+=1
    if defect=='coordinate':bad['chunks'][0]['output_chars'][1]+=1
    if defect=='landmark':bad['landmarks'][0]['output_chars'][0]+=1
    with pytest.raises(ValueError):check.verify_report(bad)
