import copy
import json
from pathlib import Path

import pytest

import hsi_v2_b_profile_intensity as graph_tools
from v2.predictive_growth import historical_joint_witness as producer
from v2.predictive_growth import historical_joint_witness_validation as checker
from v2.predictive_growth import joint_content_context as synthetic
from v2.predictive_growth import joint_content_context_validation as tree
from v2.predictive_growth import inventory_cut_context as cuts
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.historical_rope import Rope


VOCABULARY = Path(__file__).resolve().parents[1] / 'results/hsi_v2/path_rule_extension/B22_B23_B24_two_new_paths_20261106/vocabulary.json'


@pytest.fixture(scope='module')
def fixed():
    vocabulary = json.loads(VOCABULARY.read_text(encoding='utf-8'))
    row = synthetic.build(vocabulary)['fixtures'][0]
    return vocabulary, {c['kind']:c['word'] for c in row['cases']}


def selected(word, vocabulary):
    graph = graph_tools.literal_graph(word)
    return producer.select(graph.encode(128 << 20),vocabulary),graph


def setup(fixed, kind='lift1'):
    vocabulary, words = fixed
    text = words[kind]; whole = '(0)'+text+'(1)'
    selection, graph = selected(whole,vocabulary)
    assert selection['stop_group']['start'] == 3
    prediction = producer.local_prediction(text,selection,vocabulary)
    rope = Rope(); source = rope.text(whole)
    geometry = (1_000_000,100_000,3)
    output,report = lineage.hybrid(rope,source,geometry,cuts.schedule(graph,graph.root,geometry))
    assert rope.expand(output) == tree.prune(whole)
    target = graph_tools.literal_graph(tree.prune(whole))
    return vocabulary,selection,prediction,rope,source,target,report


def certify(parts,report=None):
    vocabulary,selection,prediction,rope,source,target,original = parts
    report = original if report is None else report
    result = producer.certify(target,target.root,rope,source,report,selection,prediction,vocabulary)
    return result,checker.validate(vocabulary,selection,prediction,report,result)


def test_first_of_two_and_no_flank_selection(fixed):
    vocabulary,words = fixed
    first = words['exterior_mutation']; second = words['lift1']
    selection,_ = selected('(0)'+first+second,vocabulary)
    assert selection['stop_group']['start'] == 3
    assert selection['stop_group']['stop'] == 3+len(first)
    prediction = producer.local_prediction(first,selection,vocabulary)
    assert prediction['flank_match'] is False


def test_absence_and_context_cap_without_replacement(fixed,monkeypatch):
    vocabulary,words = fixed
    absent,_ = selected('(0)',vocabulary)
    assert absent['reason'] == 'no-fixed-category'
    monkeypatch.setattr(producer,'CONTEXT_CAP',len(words['lift1'])-1)
    selection,_ = selected(words['lift1']+words['lift1'],vocabulary)
    assert selection['status'] == 'selected' and not selection['within_cap']
    assert selection['stop_group']['start'] == 0


@pytest.mark.parametrize('kind,verdict',[('lift1','realized'),('lift2','realized'),('exterior_mutation','selected-occurrence-does-not-realize')])
def test_complete_context_and_physical_endpoints(fixed,kind,verdict):
    result,verified = certify(setup(fixed,kind))
    assert result['status'] == verdict and verified['outcome'] == verdict
    assert verified['endpoints'] == 6


def test_context_upper_cut_even_when_parent_is_whole(fixed):
    parts = setup(fixed)
    _,selection,_,_,_,_,report = parts
    changed = copy.deepcopy(report)
    split = selection['parent']['stop']+1
    assert split < selection['stop_group']['stop']
    first = copy.deepcopy(changed['chunks'][0]); second = copy.deepcopy(first)
    first['input'][1] = split; second['input'][0] = split; second['id'] = 1
    changed['chunks'] = [first,second]
    result,verified = certify(parts,changed)
    assert result['status'] == 'inconclusive' and verified['reason'] == 'multiple-or-missing-chunk-images'


def test_overlap_duplicate_is_not_silent_deduplication(fixed):
    parts = setup(fixed); report = copy.deepcopy(parts[-1])
    duplicate = copy.deepcopy(report['chunks'][0]); duplicate['id'] = 1
    report['chunks'].append(duplicate)
    result,verified = certify(parts,report)
    assert result['status'] == 'inconclusive' and verified['reason'] == 'multiple-or-missing-chunk-images'


def test_trim_losing_one_context_character_is_inconclusive(fixed):
    parts = setup(fixed); report = copy.deepcopy(parts[-1])
    # The leading (0) becomes one output bit; dropping two loses the stop-open.
    report['chunks'][0]['drop'] = 2
    result,verified = certify(parts,report)
    assert result['reason'] == verified['reason'] == 'complete-context-not-retained'


def test_verifier_rejects_flanks_endpoint_support_and_reanchoring_tampering(fixed):
    parts = setup(fixed); vocabulary,selection,prediction,_,_,_,report = parts
    result,_ = certify(parts)
    for alter in [
        lambda r:r['endpoint_images']['parent_open'].update(output=r['endpoint_images']['parent_open']['output']+1),
        lambda r:r['complete_support']['input'].__setitem__(0,r['complete_support']['input'][0]+1),
        lambda r:r.update(output_parent_word=vocabulary['contents'][0]),
        lambda r:r.update(complete_context_retained_once=False),
        lambda r:r['endpoint_images'].pop('child_close'),
    ]:
        bad = copy.deepcopy(result); alter(bad)
        with pytest.raises(ValueError):checker.validate(vocabulary,selection,prediction,report,bad)
    bad = copy.deepcopy(prediction); bad['reduced_left'] = '1'+bad['reduced_left']
    with pytest.raises(ValueError):checker.validate(vocabulary,selection,bad,report,result)
