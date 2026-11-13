import json
import random
import re

import pytest

from v2.predictive_growth import rank_trim_counterfactual as p
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.grammar_module_bank import word
from tests.test_rank_group_lineage import literal_h


def prepare(text,selected=(2,3,4),geometry=(1000,56,8)):
    rope=Rope();root=rope.text(text);g=word(text)
    factual,report=p.lineage.hybrid(rope,root,geometry,p.lineage.cuts.schedule(g,g.root,geometry))
    admitted=p.admission(rope,root,report,selected)
    return rope,root,factual,report,admitted


def test_three_trims_change_pairing_and_only_insert_certified_material():
    text=list('000('+'(01)'*180+')')
    for pos in (104,152,200):text[pos:pos+4]='(111'
    text=''.join(text);rope,root,factual,report,admitted=prepare(text)
    assert admitted['status']=='eligible'
    adjusted,changed,result=p.assemble(rope,root,report,admitted)
    original,atoms=literal_h(text,(1000,56,8))
    assert rope.expand(factual)==original
    drops={r['chunk']:r['certified_drop'] for r in admitted['rows']}
    expected=''.join(x['atom'][0] for x in atoms if x['q']>=drops.get(x['chunk'],report['chunks'][x['chunk']]['drop']))
    assert rope.expand(adjusted)==expected
    inserts={r['insertion_at_factual_output']:r['inserted_text'] for r in admitted['rows']}
    assert ''.join(inserts.get(i,'')+c for i,c in enumerate(original))+inserts.get(len(original),'')==expected
    _,baseline=p.endpoint_pair(rope,root,report,[3,len(text)-1])
    _,alternative=p.endpoint_pair(rope,root,changed,[3,len(text)-1])
    assert p.lineage.matched(rope,factual,*baseline)['matched']
    pair=p.lineage.matched(rope,adjusted,*alternative)
    assert not pair['matched'] and pair['interior_delta']==3
    assert alternative==[p.shifted(baseline[0],admitted),p.shifted(baseline[1]-1,admitted)+1]
    assert result['changed_chunks']==[2,3,4] and result['inserted_totals']['delta']==3
    assert all(r['inserted_summary']['delta']==r['restored_source_summary']['delta']==1 for r in admitted['rows'])
    assert changed['schedule']==report['schedule'] and changed['input_counts']==report['input_counts']


def test_balanced_restoration_does_not_force_pairing_disappearance():
    text='000('+'(01)'*180+')';rope,root,factual,report,admitted=prepare(text)
    adjusted,changed,result=p.assemble(rope,root,report,admitted)
    _,pair=p.endpoint_pair(rope,root,changed,[3,len(text)-1])
    assert p.lineage.matched(rope,adjusted,*pair)['matched']
    assert result['inserted_totals']['delta']==0 and result['inserted_totals']['chars']==18


def test_mixed_seam_blocks_joint_intervention_without_partial_fallback():
    rope,root,factual,report,admitted=prepare('1'+'(01)'*180)
    assert admitted['status']=='ineligible' and any(not r['eligible'] for r in admitted['rows'])
    assert any(r['left_seam']['crosses'] or r['right_seam']['crosses'] for r in admitted['rows'])
    with pytest.raises(ValueError,match='All selected'):p.assemble(rope,root,report,admitted)


def test_random_literal_duplicate_images_and_interventions():
    rng=random.Random(61105)
    for _ in range(40):
        units=[rng.choice(['(01)','(11)','(00)','(10)']) for _ in range(180)]
        text='000('+''.join(units)+')';rope,root,factual,report,admitted=prepare(text)
        assert admitted['status']=='eligible'
        original,atoms=literal_h(text,(1000,56,8));adjusted,changed,_=p.assemble(rope,root,report,admitted)
        drops={r['chunk']:r['certified_drop'] for r in admitted['rows']}
        expected=''.join(x['atom'][0] for x in atoms if x['q']>=drops.get(x['chunk'],report['chunks'][x['chunk']]['drop']))
        assert rope.expand(factual)==original and rope.expand(adjusted)==expected
        for r in admitted['rows']:
            a,b=r['overlap'];literal=re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),text[a:b])
            assert len(literal)==r['certified_drop'] and p.digest(literal)==r['overlap_image_sha256']


def test_input_validation_and_resource_guard():
    rope,root,_,report,_=prepare('000('+'(01)'*180+')')
    with pytest.raises(ValueError,match='ordered'):p.admission(rope,root,report,[3,2])
    with pytest.raises(ValueError,match='exists'):p.admission(rope,root,report,[0])
    def stop():raise RuntimeError('bounded stop')
    with pytest.raises(RuntimeError,match='bounded stop'):p.admission(rope,root,report,[2,3,4],stop)


def test_producer_persists_both_words_and_tracks_same_endpoints(tmp_path):
    import hsi_v2_b_rank_trim_counterfactual as runner
    text=list('000('+'(01)'*180+')')
    for pos in (104,152,200):text[pos:pos+4]='(111'
    text=''.join(text);rope,root,factual,report,_=prepare(text)
    factual_text=rope.expand(factual);_,span=p.endpoint_pair(rope,root,report,[3,len(text)-1])
    g=word(text+factual_text);src=g.sub(g.root,0,len(text));ref=g.sub(g.root,len(text),len(text)+len(factual_text))
    targets=dict(source_endpoints=[3,len(text)-1],target_factual_F3=span,source_endpoint_hull_delta=3,factual_group_rank=1)
    result=runner.execute_case(runner.Budget(tmp_path),g,src,ref,0,targets,report,selected=(2,3,4))
    assert result['status']=='completed' and result['factual_pair']['rank']==1
    assert not result['counterfactual_pair']['matched'] and result['counterfactual_pair']['rank'] is None
    assert result['conditional_expectation_agrees'] and result['additional_global_P_calls']==0
    assert (tmp_path/'factual_F3.bin').is_file() and (tmp_path/'counterfactual_F3.bin').is_file()
    saved=json.loads((tmp_path/'contrast.json').read_text())
    assert saved['accounting']['inserted_totals']['delta']==3
    admitted=json.loads((tmp_path/'admission.json').read_text())
    factual_raw=(tmp_path/'factual_F3.bin').read_bytes();changed_raw=(tmp_path/'counterfactual_F3.bin').read_bytes()
    proof,_,_,_=p.verify_saved_insertions(factual_raw,changed_raw,admitted['rows'],1<<20)
    assert proof['adjusted_summary'][0]-proof['factual_summary'][0]==18
    with pytest.raises(ValueError):p.verify_saved_insertions(factual_raw,factual_raw,admitted['rows'],1<<20)
    bad=[dict(r) for r in admitted['rows']];bad[0]['inserted_text']='1'+bad[0]['inserted_text']
    with pytest.raises(ValueError,match='identity'):p.verify_saved_insertions(factual_raw,changed_raw,bad,1<<20)
