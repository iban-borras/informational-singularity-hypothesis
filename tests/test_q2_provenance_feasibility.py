from copy import deepcopy
import pytest
import hsi_v2_b_q2_provenance_feasibility as runner
from tests.test_common_support_bank import row

s=runner.study


def fixture():
    banks={};matchings={};catalogs={}
    for bank in ('old','new'):
        banks[bank]={}
        for d in s.DEPTHS:
            rows=[row(0,3,0,1,'copy1'),row(1,5,1,1,'copy1'),row(2,3,1,1,'copy2'),row(3,5,0,1,'copy2')]
            if bank=='new':rows.append(row(4,3,0,1,'copy1'))
            for r in rows:r['ancestry']={}
            banks[bank][d]=dict(rows=rows)
        matchings[bank]=s.support.match({d:b['rows'] for d,b in banks[bank].items()})
        catalogs[bank]=runner.previous.study.feasibility.prepare(banks[bank],matchings[bank],{d:{} for d in s.DEPTHS})
    return matchings,catalogs,banks


def test_twelve_cells_keep_opposite_assignments_and_multiplicities():
    m,c,b=fixture();r=s.prepare(m,c);v=s.verify(m,c,b,r)
    assert v['feasible'] and v['shared_inventories']==1 and v['cells_checked']==12 and v['physical_pairs_checked']==15
    assert all(x['shared']==1 for x in r['coverage']) and r['presence_histogram']['15']==1
    assert not r['assignment_scores_computed'] and r['new_certificates']==r['new_candidates']==0


@pytest.mark.parametrize('field',['presence','indices','mask_count','shared','lost','coverage','pair','duplicate','group','count','cell','word','score'])
def test_checker_rejects_corrupt_support_or_physical_records(field):
    m,c,b=fixture();r=s.prepare(m,c)
    if field=='presence':r['inventories'][0]['presence_mask']=7
    elif field=='indices':r['inventories'][0]['original_indices'][0]=42
    elif field=='mask_count':r['presence_histogram']['1']+=1
    elif field=='shared':r['shared_inventory_ids']=[]
    elif field=='lost':r['coverage'][0]['total_lost_ids']=[0]
    elif field=='coverage':r['coverage'][0]['original']+=1
    elif field=='pair':r['cells'][0]['signatures'][0]['pairs'][0]=['r1','r0']
    elif field=='duplicate':r['cells'][0]['signatures'][0]['pairs']*=2
    elif field=='group':r['cells'][0]['group_ids']=[]
    elif field=='count':r['cells'][0]['physical_pairs']+=1
    elif field=='cell':r['cells'].pop()
    elif field=='word':r['inventories'][0]['words'][0]+='0'
    else:r['assignment_scores_computed']=True
    with pytest.raises((ValueError,KeyError,IndexError)):s.verify(m,c,b,r)


def test_full_bank_checker_requires_the_exact_certified_row():
    m,c,b=fixture();r=s.prepare(m,c);c=deepcopy(c)
    c['old']['by_depth']['22']['rows'][0]['features']['W']+=1
    with pytest.raises(ValueError,match='previously certified row'):s.verify(m,c,b,r)


def test_reindexed_catalogs_are_compared_by_literals():
    m,c,b=fixture();original=s.prepare(m,c)
    m['new']['catalog']['words'].reverse();n=len(m['new']['catalog']['words'])
    for block in m['new']['blocks']:
        for sig in block['common_signatures']:sig['material_ids']=[n-1-i for i in sig['material_ids']]
    for group in c['new']['by_depth'].values():
        for block in group['blocks']:
            for sig in block['signatures']:sig['material_ids']=[n-1-i for i in sig['material_ids']]
    r=s.prepare(m,c);assert r==original;s.verify(m,c,b,r)


def test_lost_inventories_are_separated_by_loss_stage():
    m,c,b=fixture()
    # Add one inventory only in old/copy1, and one in both banks/copy1.
    for bank in ('old','new'):
        for d in s.DEPTHS:
            extras=[row(5,7,0,1,'copy1')]
            if bank=='old':extras.append(row(6,9,0,1,'copy1'))
            for r in extras:r['ancestry']={}
            b[bank][d]['rows'].extend(extras)
        m[bank]=s.support.match({d:x['rows'] for d,x in b[bank].items()})
        c[bank]=runner.previous.study.feasibility.prepare(b[bank],m[bank],{d:{} for d in s.DEPTHS})
    r=s.prepare(m,c);s.verify(m,c,b,r);v=r['coverage'][0]
    assert (v['original'],v['both_banks_same_provenance'],v['shared'])==(3,2,1)
    assert len(v['lost_to_other_bank_ids'])==len(v['lost_to_cross_provenance_ids'])==1


def test_empty_shared_support_is_completed_bounded_negative():
    m,c,b=fixture()
    for bank in ('old','new'):
        for d in s.DEPTHS:b[bank][d]['rows']=[r for r in b[bank][d]['rows'] if r['provenance']['region']=='copy1']
        m[bank]=s.support.match({d:x['rows'] for d,x in b[bank].items()})
        c[bank]=runner.previous.study.feasibility.prepare(b[bank],m[bank],{d:{} for d in s.DEPTHS})
    r=s.prepare(m,c);v=s.verify(m,c,b,r)
    assert not v['feasible'] and r['verdict']=='bounded-no-q2-cross-provenance-support'
    assert len(r['cells'])==12 and all(not x['signatures'] and not x['group_ids'] for x in r['cells'])


def test_type_pair_budget_stops_without_relaxation():
    m,c,b=fixture();r=s.prepare(m,c)
    with pytest.raises(s.Limit):s.verify(m,c,b,r,pair_limit=1)
