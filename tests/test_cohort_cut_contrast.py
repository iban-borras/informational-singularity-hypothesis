from itertools import product
import json
import pytest

import hsi_v2_b_cohort_cut_contrast as experiment
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.historical_bridge_certificate import model_text
from tests.test_interiteration_lineages import literal_next


def test_fixed_cohorts_are_disjoint_and_ignore_payload():
    n=2000;width=5;count=4
    first=experiment.selection(n,width,count)
    assert first==experiment.selection(n,width,count)
    old=core.selection(n,width,count)
    intervals=sorted([(w['start'],w['stop']) for w in old]+
                     [(w['start'],w['stop']) for c in first.values() for w in c])
    assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
    for cohort in first.values():
        for w in cohort:
            assert w['half'][0]<=w['start']<w['stop']<=w['half'][1]
    with pytest.raises(ValueError):experiment.selection(10,width,count)


@pytest.mark.parametrize('geometry',[(17,7,2),(17,8,2)])
def test_both_policies_match_literal_graph_and_rope(geometry):
    for length in range(1,4):
        for tokens in product('01()',repeat=length):
            text=''.join(tokens);g=word(text);rope=core.Rope();node=core.graph_to_rope(g,rope);state=0
            for _ in range(2):
                expected,rows,next_state=literal_next(text,state,geometry)
                following,producer=core.next_snapshot(g,state,geometry)
                node,replay,terminal=core.rope_next(rope,node,state,geometry)
                assert rows==producer==replay and terminal==next_state
                assert model_text(following,following.root)==rope.expand(node)==expected
                g,text,state=following,expected,next_state


def test_paired_study_replays_same_inputs_under_both_policies(tmp_path):
    text='((010)1)(101)0'*8;g=word(text);cohorts=experiment.selection(len(text),1,4)
    b=experiment.Budget(tmp_path);payload=g.encode(1<<20)
    policies={'original':(17,7,2),'shifted':(17,8,2)}
    results=experiment.study(b,g,payload,cohorts,0,dict(status='fixture'),policies)
    assert len(results)==9 and all(r['status']=='verified-observables' for r in results)
    assert results[0]['case']['control']=='baseline' and results[0]['case']['policy']=='shifted'
    for cohort in ('A','B'):
        for control in ('rotate','reverse'):
            pair=[r for r in results if r['case']['cohort']==cohort and r['case']['control']==control]
            assert len(pair)==2 and pair[0]['direct_lineages']['22']==pair[1]['direct_lineages']['22']
            assert [len(pair[0]['direct_lineages'][str(d)]) for d in (22,23,24)]==[4,8,16]
            for entry in pair:
                name=f'{cohort}_{control}_{entry["case"]["policy"]}'
                assert (tmp_path/(name+'_producer.jsonl')).read_bytes()==(tmp_path/(name+'_replay.jsonl')).read_bytes()
                for depth in (23,24):
                    pending=json.loads((tmp_path/f'{name}_B{depth}_pending.json').read_text())
                    assert pending['status']=='provisional-unverified'
                    assert pending['observation']==entry['observations'][depth-23]


def test_same_delta_permutation_can_be_inadmissible():
    g=word('()()()');windows=[dict(id=0,start=0,stop=2),dict(id=1,start=3,stop=5)]
    root,_=core.permute(g,windows,[1,0])
    assert g.summaries[g.root].low==0 and g.summaries[root].low<0


def test_inadmissible_control_is_kept_for_both_policies(tmp_path,monkeypatch):
    g=word('()()()');windows=[dict(id=0,start=0,stop=2),dict(id=1,start=3,stop=5)]
    monkeypatch.setattr(core,'controls',lambda g,w:[dict(name='rotate',assignment=[1,0]),
                                                   dict(name='reverse',assignment=[1,0])])
    b=experiment.Budget(tmp_path);geometries={'original':(17,7,2),'shifted':(17,8,2)}
    results=experiment.study(b,g,g.encode(1<<20),{'A':windows,'B':windows},0,{},geometries)
    assert len(results)==9 and results[0]['status']=='verified-observables'
    assert all(r['status']=='inadmissible-negative-prefix' for r in results[1:])
    assert all((tmp_path/f'{c}_{k}_{p}_result.json').exists()
               for c in ('A','B') for k in ('rotate','reverse') for p in ('original','shifted'))
    assert not (tmp_path/'A_rotate_original_B23.bin').exists()
