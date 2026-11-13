from copy import deepcopy
import pytest
from tests.test_assignment_control_feasibility import row,cell
from tests.test_copy2_reference_feasibility import convert
from v2.predictive_growth import copy2_undirected_pilot as s


def fixture():
    return convert(cell([row(0,3,0),row(1,5,1),row(2,3,1),row(3,5,1)],donors=['r0','r1','r3']))


def test_copy2_fixed_participant_and_full_physical_recount():
    c=fixture();saved=s.feasibility.build(c);q,o=s.bind(c,saved)
    assert any(p['linear'] for bins in q['polynomials'] for p in bins)
    r,v=s.run(c,q,32,22,o,o)
    assert v['attempts_checked']==32 and v['bins_checked']==64
    assert all(x['provenance']['region']=='copy2' for x in c['rows'])
    for rec in r['records']:
        words=c['words'][:]
        for i,k in zip(c['donors'],rec['donor_content_indices']):words[i]=q['contents'][k]
        assert words[2]==c['words'][2]
        assert s.engine.physical_recount(c,words)['bins']==rec['bins']


@pytest.mark.parametrize('kind',['provenance','coverage','polynomial','original'])
def test_binding_corruption_rejected(kind):
    c=fixture();saved=s.feasibility.build(c)
    if kind=='provenance':c['rows'][0]['provenance']['region']='copy1'
    elif kind=='coverage':saved['coverage']['potential_fixed_participants']=[]
    elif kind=='polynomial':saved['quotient']['polynomials'][0][0]['constant']+=1
    else:c['expected'][0][0]+=1
    with pytest.raises(ValueError):s.bind(c,saved)


def test_missing_certificate_cannot_be_promoted():
    c=fixture();c['certified'].remove('r2');saved=s.feasibility.build(c)
    with pytest.raises(ValueError):s.bind(c,saved)


def test_no_top_up_when_support_lost():
    c=convert(cell([row(0,3,0),row(1,5,1),row(2,7,1)]));q,o=s.bind(c,s.feasibility.build(c))
    r,v=s.run(c,q,32,17,o,o)
    assert 0<r['summary']['full_support']<32
    assert len(r['records'])==32 and not r['top_up']
    assert all(x['score'] is None for x in r['records'] if x['lost_support_inventory_ids'])


def test_uncertified_verifier_result_stops(monkeypatch):
    c=fixture();q,o=s.bind(c,s.feasibility.build(c));original=s.engine.verify
    def bad(*a,**kw):
        result=original(*a,**kw);result['additional_uncertified_ids']=['missing'];return result
    monkeypatch.setattr(s.engine,'verify',bad)
    with pytest.raises(ValueError):s.run(c,q,2,22,o,o)
