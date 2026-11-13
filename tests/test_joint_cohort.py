import copy
import json
from pathlib import Path

import pytest

import hsi_v2_b_profile_intensity as graph_tools
from v2.predictive_growth import joint_cohort as study
from v2.predictive_growth import joint_cohort_validation as check
from v2.predictive_growth import historical_joint_witness as prior
from v2.predictive_growth import joint_content_context as synthetic
from v2.predictive_growth import joint_content_context_validation as tree
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.compressed_chains import Census
from v2.predictive_growth.historical_rope import Rope


VOCABULARY=Path(__file__).resolve().parents[1]/'results/hsi_v2/path_rule_extension/B22_B23_B24_two_new_paths_20261106/vocabulary.json'


@pytest.fixture(scope='module')
def fixed():
    vocabulary=json.loads(VOCABULARY.read_text(encoding='utf-8'))
    return vocabulary,{c['kind']:c['word'] for c in synthetic.build(vocabulary)['fixtures'][0]['cases']}


def run_case(word,vocabulary,ranges=None,strata=4):
    """Build small literal fragment outputs, independently of the H scheduler."""
    ranges=ranges or [(0,len(word),0)]
    source=graph_tools.literal_graph(word);rope=Rope();r0=rope.text(word);parts=[];rows=[];offset=0
    for i,(a,b,drop) in enumerate(ranges):
        fragment=rope.sub(r0,a,b);out,changed=rope.prune(fragment);n=rope.nodes[out].chars
        parts.append(rope.sub(out,drop,n))
        rows.append(dict(id=i,input=[a,b],drop=drop,pruned_chars=n,output=[offset,offset+n-drop]))
        offset+=n-drop
    r1=rope.join(parts);report=dict(chunks=rows,input_counts=lineage.counts(rope,r0),output_counts=lineage.counts(rope,r1))
    schedule=dict(inner=[[a,b,bool(i)] for i,(a,b,_) in enumerate(ranges)])
    cohort=study.cohort(source.encode(128<<20),vocabulary,schedule,strata=strata)
    output=graph_tools.literal_graph(rope.expand(r1));c=Census();f,_,_=c.parse(output.encode(128<<20));index=study.Index(c,f)
    predictions={};results={}
    for site in cohort['sites']:
        s=site['selection'];a,b=(s['stop_group'][k] for k in ('start','stop'));key=site['key']
        predictions[key]=prior.local_prediction(word[a:b],s,vocabulary)
        results[key]=study.investigate(site,predictions[key],vocabulary,output,output.root,index,rope,r0,r1,report)
    verified=check.validate(cohort,predictions,results,vocabulary,report)
    assert verified['summary']==study.aggregate(cohort,predictions,results)
    return cohort,predictions,results,report,verified


def literal_stops(word,vocabulary):
    groups,_=tree.parse(word);answer=[]
    for g in groups:
        if g['rank']!=7:continue
        text=word[g['start']:g['stop']];local,_=tree.parse(text)
        marked=[h['start'] for h in local if h['rank']==2 and text[h['start']:h['stop']]==vocabulary['contents'][0]
                and tree.marked(text,h['start'])['path']==vocabulary['paths'][5]]
        if marked:answer.append((g['start'],g['stop'],g['start']+min(marked)))
    return answer


def test_spatial_and_containing_selectors_match_exhaustive_literal_tree(fixed):
    v,w=fixed;word='(0)'+w['exterior_mutation']+'(1)'+w['lift1']+w['lift2']+'(0)'
    source=graph_tools.literal_graph(word);eligible=literal_stops(word,v)
    cuts=sorted({1,eligible[0][0],eligible[0][0]+1,eligible[0][1],eligible[1][0]+2,len(word)-1})
    schedule=dict(inner=[[a,b,False] for a,b in zip([0]+cuts,cuts+[len(word)])])
    cohort=study.cohort(source.encode(128<<20),v,schedule,strata=13)
    for q in cohort['selectors']:
        valid=[s for s in eligible if (q['interval'][0]<=s[0]<q['interval'][1]) if q['family']=='spatial'] if q['family']=='spatial' else [s for s in eligible if s[0]<q['point']<s[1]]
        expected=f'{valid[0][0]}:{valid[0][1]}' if valid else None
        assert q['site_key']==expected
    assert any(q['site_key'] is None for q in cohort['selectors'])
    for s in cohort['sites']:
        match=next(e for e in eligible if e[0]==s['selection']['stop_group']['start'])
        assert s['selection']['marked']['start']==match[2]
        assert s['selector_ids']==[q['id'] for q in cohort['selectors'] if q['site_key']==s['key']]
    assert sum(len(s['selector_ids']) for s in cohort['sites'])>len(cohort['sites'])


def test_first_source_is_not_replaced_by_flanks_or_cap(fixed,monkeypatch):
    v,w=fixed;word=w['exterior_mutation']+w['lift1'];source=graph_tools.literal_graph(word)
    monkeypatch.setattr(study,'CAP',len(w['exterior_mutation'])-1)
    c=study.cohort(source.encode(128<<20),v,dict(inner=[[0,len(word),False]]),strata=1)
    s=c['sites'][0]['selection']
    assert s['stop_group']['start']==0 and not s['within_cap']
    assert not prior.local_prediction(w['exterior_mutation'],s,v)['flank_match']


@pytest.mark.parametrize('kind,expected',[('lift1',True),('lift2',True),('exterior_mutation',False)])
def test_transport_and_flank_gates_are_separate(fixed,kind,expected):
    v,w=fixed;c,p,r,report,verified=run_case(w[kind],v)
    summary=verified['summary']['all']
    assert summary['with_P']==1 and summary['with_joint']==int(expected)
    assert summary['flanks_true']==int(expected) and summary['unresolved']==0


def test_whole_context_transport_across_actual_output_seam(fixed):
    v,w=fixed;word=w['lift1'];groups,_=tree.parse(word);cut=groups[groups[0]['children'][-1]]['start']
    c,p,r,report,verified=run_case(word,v,[(0,cut,0),(cut,len(word),0)])
    assert verified['summary']['all']['with_P']==1
    assert c['sites'][0]['input_class']=='cut-or-overlap'
    candidate=next(iter(r.values()))['stop_candidates'][0]
    assert len(candidate['seams'])==1 and len(candidate['backward'])==2 and candidate['joint_complete']


def test_duplicate_whole_images_remain_two_physical_images(fixed):
    v,w=fixed;word=w['lift1']
    c,p,r,report,verified=run_case(word,v,[(0,len(word),0),(0,len(word),0)])
    result=next(iter(r.values()))
    assert len(result['stop_candidates'])==3
    assert verified['summary']['all']['P_images']==2 and verified['summary']['all']['sites']==1
    assert len(result['endpoint_images']['stop_open'])==2
    assert not verified['summary']['independent_replicates']


def test_trimmed_endpoint_preserved_with_surviving_other_image(fixed):
    v,w=fixed;word=w['lift1']
    c,p,r,report,verified=run_case(word,v,[(0,len(word),0),(0,len(word),1)])
    result=next(iter(r.values()))
    assert [x['status'] for x in result['endpoint_images']['stop_open']]==['copied-retained','copied-trimmed']
    assert verified['summary']['all']['P_images']==1


def test_endpoint_pair_cap_is_unresolved_without_truncation(fixed):
    v,w=fixed;word=w['lift1']
    c,p,r,report,verified=run_case(word,v,[(0,len(word),0)]*3)
    result=next(iter(r.values()))
    assert result['reason']=='endpoint-pair-cap' and result['stop_pair_count']==6
    assert result['stop_candidates']==[] and verified['summary']['all']['unresolved']==1


def test_same_support_union_does_not_imply_ordered_single_copy():
    good=[dict(source=[0,2]),dict(source=[2,4])]
    for rows,expected in [(good,True),(good[::-1],False),([dict(source=[0,4])]*2,False),([dict(source=[0,1]),dict(source=[2,4])],False)]:
        assert study.ordered_partition(rows,0,4) is expected
        assert check.ordered(rows,0,4) is expected


def test_independent_checker_rejects_scientific_tampering(fixed):
    v,w=fixed;c,p,r,report,verified=run_case(w['lift1'],v);key=next(iter(r))
    alterations=[
        lambda a:a[key]['endpoint_images']['child_close'].pop(),
        lambda a:a[key]['stop_candidates'][0].update(joint_complete=False),
        lambda a:a[key]['stop_candidates'][0]['backward'][0]['source'].__setitem__(0,1),
        lambda a:a[key]['stop_candidates'][0].update(six_anchors=False),
        lambda a:a[key]['parent_candidates'][0]['context'].update(marked_offset=0),
        lambda a:a[key]['parent_candidates'][0]['context'].update(path=[]),
    ]
    for alter in alterations:
        bad=copy.deepcopy(r);alter(bad)
        with pytest.raises(ValueError):check.validate(c,p,bad,v,report)
    bad=copy.deepcopy(p);bad[key]['reduced_left']='1'+bad[key]['reduced_left']
    with pytest.raises(ValueError):check.validate(c,bad,r,v,report)
