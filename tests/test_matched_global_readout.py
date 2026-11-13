from copy import deepcopy
import pytest
import hsi_v2_b_matched_global_readout as readout
from v2.predictive_growth import matched_global_passes as study
from v2.predictive_growth.grammar_module_bank import word


def fixture():
    g = word('(00(0))((00)0)'*64)
    e = study.trace.Engine(g)
    selection = study.select(e, g.root, width=64)
    roots, cert = study.certify(e, g.root, selection)
    rows = study.second(e, roots, cert)
    return ({p: deepcopy(cert) for p in ('original', 'shifted')},
            {p: {engine: deepcopy(rows) for engine in ('Graph', 'Rope')} for p in ('original', 'shifted')},
            study.generic_bank())


def test_saved_record_forward_arithmetic():
    check, rows = readout.verify(*fixture())
    assert check['status'] == 'verified' and len(rows) == 18
    assert check['arithmetic_checks'] > 400 and check['new_P_passes'] == 0


@pytest.mark.parametrize('damage', ['match', 'second', 'leaf', 'delta', 'label', 'generic'])
def test_saved_record_corruption(damage):
    cert, responses, generic = fixture()
    if damage == 'match': cert['original']['controls'][0]['input']['bits'] += 1
    elif damage == 'generic': generic[0]['second'][0] += '0'
    else:
        for engine in ('Graph', 'Rope'):
            row = responses['original'][engine][1]
            if damage == 'second': row['second']['bits'] += 1
            elif damage == 'leaf': row['anatomy']['leaves'] += 1
            elif damage == 'delta': row['delta_second']['bits'] += 1
            else: row['label'] = 'unplanned'
    with pytest.raises(ValueError): readout.verify(cert, responses, generic)
