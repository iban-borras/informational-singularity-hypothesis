from copy import deepcopy
import hashlib,json
from fractions import Fraction as F
import pytest
import hsi_v2_b_second_assignment_bank as runner
from tests.test_common_support_bank import setup,fixture as text_fixture,row
from tests.test_assignment_distributions import fixture as count_fixture

s=runner.study


@pytest.fixture(scope='module')
def synthetic():
    text,n=text_fixture();banks={};lengths={d:n for d in s.DEPTHS}
    for d in s.DEPTHS:
        g,raw,index,census=setup(text);banks[d]=s.bank(g,index,census['T'],n,int(d))
        for r in banks[d]['rows']:r['ancestry']=s.ancestry(r,int(d),lengths)
    matched=s.support.match({d:b['rows'] for d,b in banks.items()})
    return banks,matched


def test_new_fixed_namespace_and_complete_attempts(synthetic):
    assert s.draw(24,7,3,923)==int(hashlib.sha256(b'B6cg-v1:24:7:3').hexdigest(),16)%923
    assert s.draw(24,7,3,923)!=s.support.draw(24,7,3,923)
    b,m=synthetic;v=s.verify_bank(b,m);assert v['attempts_checked']==3072 and v['informative_blocks']>0
    assert all(r['id'].startswith('cg') for bank in b.values() for r in bank['rows'])


@pytest.mark.parametrize('field',['ordinal','attempt','count','multiplicity','source','reason'])
def test_new_attempt_checker_rejects_mutations(synthetic,field):
    b,m=deepcopy(synthetic)
    if field=='ordinal':b['22']['records'][0]['ordinal']=-1
    elif field=='attempt':b['22']['records'].pop()
    elif field=='count':m['examined_pairs']+=1
    elif field=='multiplicity':next(x for x in m['blocks'] if x['common_signatures'])['common_signatures'][0]['physical_pair_counts']['22']+=1
    else:
        record=next(r for r in b['22']['records'] if r['reason']=='admitted')
        if field=='source':
            record['source']=deepcopy(record['source']);record['source']['start']+=1
        else:record['reason']='parent-cap'
    with pytest.raises(ValueError):s.verify_bank(b,m)


def test_empty_selector_records_all_attempts():
    g,raw,index,census=setup('(0)');b=s.bank(g,index,census['T'],1,22)
    assert b['coverage']['reasons']=={'empty-stratum':1024} and not b['rows']


def test_literal_intersection_survives_catalog_reindexing_and_reports_losses():
    oldrows={d:[row(0,3,0),row(1,5,1),row(2,7,0)] for d in s.DEPTHS}
    newrows={d:[row(0,3,0),row(1,5,1),row(2,9,0)] for d in s.DEPTHS}
    old,new=s.support.match(oldrows),s.support.match(newrows)
    # Change local IDs while retaining literal identities.
    new['catalog']['words'].reverse();n=len(new['catalog']['words'])
    for b in new['blocks']:
        for sig in b['common_signatures']:sig['material_ids']=[n-1-i for i in sig['material_ids']]
    a,b,c=s.common_support(old,new)
    assert c[0]['old']==c[0]['new']==2 and c[0]['retained']==1
    assert len(c[0]['lost_old_indices'])==len(c[0]['gained_new_indices'])==1
    assert s.signature(a,a['blocks'][0]['common_signatures'][0])==s.signature(b,b['blocks'][0]['common_signatures'][0])
    assert len(c)==12 and c[-1]['retained']==0


def test_no_common_support_does_not_fill_zero_probabilities():
    old=s.support.match({d:[row(0,3,0),row(1,5,1)] for d in s.DEPTHS})
    new=s.support.match({d:[row(0,7,0),row(1,9,1)] for d in s.DEPTHS})
    a,b,c=s.common_support(old,new);assert not any(x['retained'] for x in c)
    empty=dict(blocks=[dict(quarter=x['quarter'],region=x['region'],signatures=[]) for x in c],common_signatures=0)
    result=s.compare(s.distributions.summarize(empty),empty,empty,c)
    assert result['old_lost']==result['new_only']==1
    assert all(x['status']=='empty-shared-support' and not x['between_banks'] for x in result['blocks'])


def test_same_ids_do_not_mean_same_physical_group():
    b,m,c=count_fixture();new=deepcopy(b)
    assert all(s.reusable(new,c)[d] for d in s.DEPTHS)
    new['22']['rows'][0]['source']['start']+=1
    assert new['22']['rows'][0]['id'] not in s.reusable(new,c)['22']


@pytest.mark.parametrize('field',['word','features','context','provenance','ancestry','quarter'])
def test_reuse_requires_full_scientific_equality(field):
    b,m,c=count_fixture();new=deepcopy(b);r=new['22']['rows'][0]
    if field=='word':r[field]+='0'
    elif field=='features':r[field]['W']+=1
    elif field=='context':r[field]['reach']+=1
    elif field=='provenance':r[field]['region']='copy2'
    elif field=='ancestry':r[field]['anchor_depth']+=1
    else:r[field]+=1
    with pytest.raises(ValueError):s.reusable(new,c)


def test_same_support_recomputes_both_banks_and_retains_old_counts():
    b,m,c=count_fixture();counts=s.distributions.count_pairs(c,b,m);a,n,cov=s.common_support(m,m)
    old=s.subset_counts(counts,cov);new=deepcopy(old)
    for d in s.DEPTHS:
        slot=new['blocks'][0]['signatures'][0]['by_depth'][d]
        slot['aligned'],slot['anti']=slot['anti'],slot['aligned'];slot['q']=s.distributions.rational(F(slot['aligned'],slot['total']))
    comparison=s.compare(s.distributions.summarize(counts),old,new,cov)
    assert comparison['old_lost']==comparison['new_only']==0
    assert comparison['blocks'][0]['shapes']['equal']['old_retained']=='peak'
    assert comparison['blocks'][0]['shapes']['equal']['new_retained']=='valley'
    assert not comparison['blocks'][0]['shapes']['equal']['retained_shape_matches']
    assert s.distributions.exact(comparison['blocks'][0]['between_banks']['22']['delta_equal_mean'])==F(-1,3)


def test_dynamic_phase_plan_empty_and_bounded():
    c=dict(by_depth={d:dict(batches=[]) for d in s.DEPTHS})
    assert runner.sequence(c)==['bank22','bank23','bank24','prepare','analyze','verify']
    c['by_depth']['23']['batches']=[{},{}]
    assert runner.sequence(c)[4:6]==['cert23_01','cert23_02']
    c['by_depth']['24']['batches']=[{}]*25
    with pytest.raises(ValueError):runner.sequence(c)


def test_previous_phase_hash_and_artifact_are_bound(tmp_path):
    folder=tmp_path/'check';folder.mkdir();old=tmp_path/'bank22';old.mkdir();artifact=old/'bank.json';artifact.write_text('{}')
    manifest=old/'manifest.json';manifest.write_text(json.dumps(dict(phase='bank22',stage_manifests={},status='completed',code=runner.code(),artifacts={'bank.json':runner.sha(artifact)})))
    h=runner.sha(manifest);budget=runner.Budget(folder)
    assert runner.parents(budget,tmp_path,'bank23',h)=={'bank22':h}
    artifact.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='Phase artifact'):runner.parents(budget,tmp_path,'bank23',h)
