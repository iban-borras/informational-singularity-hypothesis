from copy import deepcopy
import json

import pytest

from v2.predictive_growth import profile_policy_robustness as study
from v2.predictive_growth import reduction_profile_compact as compact
from v2.predictive_growth import reduction_profile_oracle as oracle
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.grammar_module_bank import word


def measured(text,max_passes=64):
    graph=scales.decode(word(text).encode(1<<20),1<<20)
    return study.profile.measure(compact.CompactEngine(graph),graph.root,max_passes)[0]


def test_lost_original_pair_can_retain_global_depth():
    original='((0))';changed='(((0))'
    rope=Rope();a=rope.text(original);b=rope.text(changed)
    assert lineage.matched(rope,a,0,len(original))['matched']
    assert not lineage.matched(rope,b,0,len(changed))['matched']
    assert measured(original)['last_reducing_rank']==measured(changed)['last_reducing_rank']==2


def test_global_depth_can_fall_and_bit_can_activate_empty_group():
    assert measured('((0))')['last_reducing_rank']==2
    assert measured('(()0))')['last_reducing_rank']==0
    assert measured('(())')['last_reducing_rank']==0
    assert ''.join(c for c in '(())' if c in '()')==''.join(c for c in '((0))' if c in '()')


@pytest.mark.parametrize('text',['((0))','(((0))','(()0))','(())','((1)0)((01))'])
def test_structural_oracle_and_exact_both_engines(text):
    import hsi_v2_b_reduction_profile as runner
    graph=word(text);rope=runner.trace.core.Rope();root=runner.trace.core.graph_to_rope(graph,rope)
    rp,_=study.profile.measure(study.profile.Engine(rope,True),root)
    p=measured(text);literal=oracle.census(text)
    assert rp==p and p['initial']==literal['initial'] and p['terminal']==literal['terminal']
    assert [{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']]==literal['ranks']


def test_full_domain_deltas_and_separate_arithmetic_reject_corruption():
    import hsi_v2_b_profile_policy_robustness_readout as check
    profiles=dict(factual=measured('((0))'),keep_mixed=measured('(((00))'),remove_mixed=measured('(((0))'))
    comparison=study.compare(profiles);seen=[]
    def ck(ok,label):
        assert ok,label
        seen.append(label)
    check.verify_arithmetic(profiles,comparison,ck)
    difference=comparison['contrasts']['keep_mixed_minus_remove_mixed']
    assert difference['same_group_count_profile'] and not difference['same_LWZ_profile']
    assert difference['total_delta']==dict(L=0,W=1,Z=0)
    bad=deepcopy(comparison);bad['contrasts']['keep_mixed_minus_factual']['per_rank'][0]['W']+=1
    with pytest.raises(AssertionError):check.verify_arithmetic(profiles,bad,ck)
    bad=deepcopy(comparison);bad['summaries']['keep_mixed']['residual_fractions']['chars']['denominator']+=1
    with pytest.raises(AssertionError):check.verify_arithmetic(profiles,bad,ck)


def test_censored_tail_refused_and_zero_group_fraction_explicit():
    p=measured('(((0)))',2)
    with pytest.raises(ValueError,match='Complete profile'):study.summarize(p)
    zero=measured('(())');d=study.contrast(zero,zero)
    assert d['normalized_L_TV'] is None and d['per_rank']==[]
    assert study.summarize(zero)['groups_per_initial_bit'] is None


def test_full_small_three_word_producer_and_initial_binding(tmp_path):
    import hsi_v2_b_profile_policy_robustness as runner
    texts=dict(factual='((0))',keep_mixed='(((00))',remove_mixed='(((0))')
    raw={name:word(text).encode(1<<20) for name,text in texts.items()}
    cases=[dict(label=name,initial=oracle.census(text)['initial']) for name,text in texts.items()]
    verified=[];result=runner.measure_cases(runner.Budget(tmp_path),cases,lambda case:raw[case['label']],verified,{},2)
    assert verified==list(texts) and result['engine_cases']==6 and result['status']=='completed'
    assert result['maximum_ranks']==dict.fromkeys(texts,2)
    for name in texts:
        assert json.loads((tmp_path/(name+'_Graph_profile.json')).read_text())==json.loads((tmp_path/(name+'_Rope_profile.json')).read_text())
    other=tmp_path/'bad';other.mkdir();bad=deepcopy(cases);bad[0]['initial']['bits']+=1
    with pytest.raises(ValueError,match='Certified initial counts'):
        runner.measure_cases(runner.Budget(other),bad,lambda case:raw[case['label']],[])
