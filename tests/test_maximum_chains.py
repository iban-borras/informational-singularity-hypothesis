from copy import deepcopy
from itertools import product
import json

import pytest

import hsi_v2_b_maximum_chains as runner
import hsi_v2_b_maximum_chains_readout as check
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import maximum_chains as study


def checked(ok,label):assert ok,label


def test_exhaustive_small_path_partitions_and_literal_profiles():
    for length in range(7):
        for word in product('01()',repeat=length):
            text=''.join(word);g=study.prior.forest(text);c=study.census(g)
            _,_,expected=check.reconstruct(text)
            assert c==expected and c['summary']['T']==c['summary']['E']+c['summary']['C']


@pytest.mark.parametrize('text,stop,paths,edges',[
    ('(0)','top_level_boundary',1,0),('((0)','unmatched_open_boundary',1,0),
    ('(()(0))','blocked_parent',1,0),('((0)(1))','tied_maximum',3,0),
    ('((0)((1)))','subordinate',2,2),('(((0)))','top_level_boundary',1,2),
])
def test_all_stop_classes_and_singletons(text,stop,paths,edges):
    c=study.census(study.prior.forest(text));s=c['summary']
    assert s['C']==paths and s['E']==edges
    assert next(r for r in s['terminations'] if r['kind']==stop)['paths']>0


def test_anchor_suffixes_overlap_but_partition_does_not():
    g=study.prior.forest('(((0)))');c=study.census(g,[0,1,2])
    assert len(c['paths'])==1 and len(c['anchor_suffixes'])==3
    assert sum(len(r['nodes']) for r in c['anchor_suffixes'])==6 and c['summary']['T']==3
    assert not c['anchor_suffixes_are_independent']
    with pytest.raises(ValueError,match='Distinct'):study.census(g,[0,0])
    with pytest.raises(ValueError,match='Distinct'):study.census(g,[999])


def test_generic_matched_control_and_exact_telescoping_with_both_engines():
    text=study.fixture();g=study.prior.forest(text);c=study.census(g);plan=study.prepare(text,g,c)
    _,tree,independent=check.reconstruct(text)
    assert plan==check.control_expected(text,tree,independent)
    assert plan['status']=='prepared-not-executed';p=plan['control']
    assert p['short']['remaining_edges']==1 and p['long']['remaining_edges']==2 and p['A']==3
    before,_=check.source.literal.literal(text)
    for role in ('short','long'):
        a,d=p[role]['start'],p['donor']['start'];swaps=sorted([[a,d],[d,a]])
        word,segments=study.prior.permute(text,g,swaps);after=study.prior.forest(word)
        cert=study.prior.certificate(g,after,segments,len(text),p['predictions'][role]['ancestors'])
        changed=[r['source'][0] for r in cert['affected'] if r['before'][0]!=r['after'][0]]
        prediction=p['predictions'][role];assert set(changed)==set(prediction['changed_source_ids'])
        assert cert['M']==prediction['M'] and cert['D']==2 and cert['TV']==prediction['TV']
        literal,_=check.source.literal.literal(word)
        delta=check.source.contrast(literal,before)
        assert delta['per_rank']==prediction['per_rank_delta'] and study.prior.admission(text)==study.prior.admission(word)
        graph=engines.literal_graph(word);gp,_=engines.profile.study.measure(engines.compact.study.CompactEngine(graph),graph.root)
        graph=engines.literal_graph(word);rope=engines.profile.trace.core.Rope();root=engines.profile.trace.core.graph_to_rope(graph,rope)
        rp,_=engines.profile.study.measure(engines.profile.trace.Engine(rope,True),root)
        assert gp==rp and gp['ranks']==literal['ranks']
    assert p['predictions']['short']['TV']==p['predictions']['long']['TV']


def test_selection_caps_and_boundary_exclusion():
    text=study.fixture();g=study.prior.forest(text);c=study.census(g)
    plan=study.prepare(text,g,c,cap=0);assert plan['status']=='censored-search'
    _,tree,ic=check.reconstruct(text);assert plan==check.control_expected(text,tree,ic,cap=0)
    text='(((0)))((((0))))(0)';g=study.prior.forest(text);c=study.census(g);p=study.prepare(text,g,c)
    assert p['status']=='no-match' and all(r['targets']==0 for r in p['strata'])


def test_same_value_neutral_donor_and_exact_words_are_enforced():
    text=study.fixture().removesuffix('(0)')+'(1)';g=study.prior.forest(text);c=study.census(g)
    assert study.prepare(text,g,c)['status']=='no-match'
    text=study.fixture().replace('((0)1)','((00)1)',1);g=study.prior.forest(text);c=study.census(g)
    assert study.prepare(text,g,c)['status']=='no-match'


def test_neutral_finite_donor_with_shared_ancestry():
    text='('+study.fixture()+')';g=study.prior.forest(text);c=study.census(g);plan=study.prepare(text,g,c)
    assert plan['status']=='prepared-not-executed';p=plan['control']
    assert p['donor_parent_rank'] is not None and p['donor_ancestors']
    for role in ('short','long'):
        a,d=p[role]['start'],p['donor']['start'];word,segments=study.prior.permute(text,g,sorted([[a,d],[d,a]]))
        cert=study.prior.certificate(g,study.prior.forest(word),segments,len(text),p['predictions'][role]['ancestors'])
        assert cert['M']==p['predictions'][role]['M'] and cert['D']==2


def test_donor_promotion_on_target_path_does_not_mask_one_step_drop():
    target='((0)1)';parent='('+target+'1)';text='(('+parent+'(0))'+'('*5+'0'+')'*5+')'
    g=study.prior.forest(text);c=study.census(g);nodes={r['start']:r for r in c['nodes']};paths={p['id']:p for p in c['paths']}
    a=next(k for k,v in g.items() if v['rank']==2 and text[k:v['stop']]==target)
    d=next(k for k,v in g.items() if v['rank']==1 and g[v['parent']]['rank']==4)
    assert g[g[d]['parent']]['rank']>=g[a]['rank']+1
    n=nodes[a];expected=paths[n['chain']]['nodes'][n['index']+1:];assert len(expected)==2
    word,segments=study.prior.permute(text,g,sorted([[a,d],[d,a]]))
    cert=study.prior.certificate(g,study.prior.forest(word),segments,len(text),study.prior.ancestors(g,[a,d]))
    changed={r['source'][0] for r in cert['affected'] if r['before'][0]!=r['after'][0]}
    assert changed==set(expected) and cert['D']==2


@pytest.mark.parametrize('text',[study.fixture(),'((0)(1))','1010'],ids=['prepared','tied','no_groups'])
def test_small_census_producer_independent_checker_and_tampering(tmp_path,text):
    g=study.prior.forest(text);anchors=sorted(k for k,v in g.items() if v['rank'] is not None)[:3]
    result=runner.pilot(runner.Budget(tmp_path),text,anchors);analysis=check.check_run(tmp_path,anchors,checked)
    assert result['status']=='completed' and result['historical_interventions']==0
    assert result['control_status']==analysis['control_preparation']['status']
    path=tmp_path/'census.json';bad=json.loads(path.read_text());bad['summary']['T']+=1;path.write_text(json.dumps(bad))
    with pytest.raises(AssertionError,match='identity'):check.check_run(tmp_path,anchors,checked)
