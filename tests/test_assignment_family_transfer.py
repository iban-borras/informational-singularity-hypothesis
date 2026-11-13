from copy import deepcopy
import json
import pytest
import hsi_v2_b_assignment_family_transfer as runner
from tests.test_compatible_assignment_family import proportional
from tests.test_pair_denominator_relaxation import useful


class MemoryBudget:
    def __init__(self):self.files={};self.phases=[]
    def save(self,name,data):
        assert name not in self.files
        self.files[name]=json.loads(json.dumps(data))
    def guard(self):pass
    def begin(self,name,total):self.phases.append((name,total))
    def progress(self,*args):pass


def fixture(factory,depth):
    d=factory();cert=runner.study.quotient.build(d);runner.study.quotient.verify(d,cert)
    return dict(bank='old',depth=depth,data=d,certificate=cert)


def selection_fixture():
    return [dict(bank=bank,depth=depth,data=dict(inventory_ids=runner.INVENTORIES[:],expected=[[1,1]]*20,donors=list(range(n)),rows=[None]*pool),
                 certificate=dict(classes=[{}]*5,contents=list(range(8))))
            for bank,depth,n,pool in [('old','24',54,101),('new','23',51,96),('old','23',51,96)]]


def test_fixed_old_targets_are_ordered_and_new_bank_is_ignored():
    rows=runner.select_cells(selection_fixture())
    assert [(c['bank'],c['depth']) for c in rows]==[('old','23'),('old','24')]
    assert runner.REMOVED==(60,412) and runner.LIMITS['cells']==2
    assert runner.LIMITS['producer_seconds']*2==runner.previous.LIMITS['producer_seconds']
    assert all(runner.LIMITS[k]==runner.previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes','nodes','steps','bound_attempts','depth','tables'))


@pytest.mark.parametrize('change',['missing','duplicate','inventory','support','donors','pool','classes','contents'])
def test_selection_rejects_wrong_or_ambiguous_domain(change):
    cells=selection_fixture();c=cells[0]
    if change=='missing':cells.pop()
    elif change=='duplicate':cells.append(deepcopy(c))
    elif change=='inventory':c['data']['inventory_ids'][0]=-1
    elif change=='support':c['data']['expected'][0]=[0,0]
    elif change=='donors':c['data']['donors'].pop()
    elif change=='pool':c['data']['rows'].pop()
    elif change=='classes':c['certificate']['classes'].pop()
    else:c['certificate']['contents'][0]=999
    with pytest.raises(ValueError):runner.select_cells(cells)


def test_transfer_retains_each_cells_own_margins_and_nonuniform_masses():
    b=MemoryBudget();first=fixture(proportional,'23');second=fixture(useful,'24')
    for c in (first,second):
        result=runner.run_cell(b,c,(100,101));assert result['status']=='verified-complete-supported-family'
        name='old_B'+c['depth'];family=b.files[name+'_family.json'];d=c['data'];cert=c['certificate']
        for table in family['tables']:
            physical=b.files[f"{name}_table_{table['table_id']:05d}_physical.json"]['certificate']
            assert physical['after_bins']==table['bins']
            assert [sum(row) for row in table['table']]==[len(g['members']) for g in cert['classes']]
            assert [sum(row[k] for row in table['table']) for k in range(len(cert['contents']))]==[sum(d['words'][i]==w for i in d['donors']) for w in cert['contents']]
    assert b.files['old_B23_problem.json']['bounds']!=b.files['old_B24_problem.json']['bounds']
    assert b.files['old_B23_family.json']['physical_assignment_count']==3
    assert {t['physical_mass_fraction'] for t in b.files['old_B23_family.json']['tables']}=={'1/3','2/3'}


def test_partial_first_cell_is_not_normalized_and_next_can_complete(monkeypatch):
    b=MemoryBudget();c=fixture(proportional,'23');monkeypatch.setitem(runner.LIMITS,'tables',1)
    result=runner.run_cell(b,c,(100,101))
    assert result['status']=='inconclusive-resource' and result['normalized'] is False
    assert 'old_B23_family.json' not in b.files and 'old_B23_multiplicities.json' not in b.files
    monkeypatch.setitem(runner.LIMITS,'tables',10000)
    assert runner.run_cell(b,fixture(useful,'24'),(100,101))['status']=='verified-complete-supported-family'


def test_missing_certificates_remain_explicit_without_discarding_table():
    b=MemoryBudget();c=fixture(proportional,'23');c['data']['certified']=set()
    result=runner.run_cell(b,c,(100,101))
    assert result['status']=='family-needs-certificates' and not result['all_tables_physically_verified']
    assert result['table_count']==2 and all(x['additional_uncertified_ids'] for x in result['physical_checks'])


def test_physical_bin_disagreement_stops_affected_cell(monkeypatch):
    actual=runner.study.verify_assignment
    def corrupt(*args):
        q=actual(*args);q['after_bins'][0][0]+=1;return q
    monkeypatch.setattr(runner.study,'verify_assignment',corrupt)
    b=MemoryBudget()
    with pytest.raises(ValueError,match='Physical versus polynomial bins'):runner.run_cell(b,fixture(proportional,'23'),(100,101))
    assert 'old_B23_family.json' not in b.files


def test_global_guard_failure_is_not_accepted_as_complete():
    b=MemoryBudget()
    def stop():raise runner.study.Limit('Aggregate time ceiling')
    b.guard=stop
    with pytest.raises(runner.study.Limit):runner.run_cell(b,fixture(proportional,'23'),(100,101))
    assert 'old_B23_family.json' not in b.files
