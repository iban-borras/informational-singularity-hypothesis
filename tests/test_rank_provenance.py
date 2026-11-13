from itertools import product
import random
import re

import pytest

from v2.predictive_growth import rank_provenance as p
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.interiteration_lineages import graph_to_rope


def check(text, skew=False):
    # Literal oracle: retain source-coordinate tags, unrelated to DAG inverse maps.
    g = word(text, skew); rope = Rope(max_seconds=120)
    roots = [graph_to_rope(g,rope)]
    current, tags, rank, checked = text, list(range(len(text))), 1, 0
    while True:
        matches = list(re.finditer(r'\(([01]+)\)', current))
        following, changed = rope.prune(roots[-1]); roots.append(following)
        actual = p.leaves(rope, roots[-2], len(matches))
        assert [(a['start'],a['stop']) for a in actual] == [m.span() for m in matches]
        parts, new_tags, cursor = [], [], 0
        for leaf, match in zip(actual,matches):
            located = p.locate(rope,roots,rank,leaf)
            a,b = tags[match.start()], tags[match.end()-1]+1
            assert (located['original_start'],located['original_stop']) == (a,b)
            assert p.graph_boundary_check(g,a,b)['interior_delta'] == 0
            parts.extend((current[cursor:match.start()],str(int('0' not in match[1]))))
            new_tags.extend(tags[cursor:match.start()]); new_tags.append(None)
            cursor = match.end(); checked += 1
        parts.append(current[cursor:]); new_tags.extend(tags[cursor:])
        expected = ''.join(parts)
        assert rope.expand(following) == expected and changed == bool(matches)
        # Check every surviving parenthesis, even those blocked by broken syntax.
        previous = {tag:i for i,tag in enumerate(tags) if tag is not None}
        for i,c in enumerate(expected):
            if c in '()':
                assert p.inverse_parenthesis(rope,roots[-2],i,c) == previous[new_tags[i]]
        if not matches:
            return checked
        current,tags,rank = expected,new_tags,rank+1


def test_exhaustive_arbitrary_syntax_tagged_coordinates():
    for n in range(7):
        for letters in product('01()',repeat=n):
            check(''.join(letters))


def test_nested_random_repeated_and_skewed():
    rng = random.Random(61103)
    for _ in range(40):
        text = ''.join(rng.choice(['((01)1)','(1)','(()0)','(',')','0','1']) for _ in range(12))
        for skew in (False,True):
            check(text,skew)
    assert check('('*40+'01'+')'*40) == 40
    assert check('((01)1)'*16) == 32


def test_shared_dag_occurrences_remain_distinct():
    rope = Rope(); root = rope.text('0(01)1')
    for _ in range(8):
        root = rope.cat(root,root)
    rows = p.leaves(rope,root,256)
    assert [r['start'] for r in rows] == [1+6*i for i in range(256)]
    with pytest.raises(ValueError,match='accounted'):
        p.leaves(rope,root,255)


def test_stage_boundary_equality_and_nested_selected_forest():
    stages = [dict(stage=str(i),start=10*i,stop=10*i+10,chars=10) for i in range(3)]
    assert p.classify(10,20,stages)['interior_joins'] == []
    assert p.classify(9,21,stages)['interior_joins'] == [10,20]
    rows = [dict(id=i,original_start=a,original_stop=b) for i,(a,b) in enumerate([(0,30),(2,8),(11,25),(12,20)])]
    assert [r['parent'] for r in p.inclusion(rows)] == [None,0,0,2]
    with pytest.raises(ValueError,match='laminar'):
        p.inclusion([dict(id=0,original_start=0,original_stop=4),dict(id=1,original_start=2,original_stop=5)])


def test_fail_closed_on_invalid_endpoint_and_unmatched_interior():
    rope = Rope(); root = rope.text('(01)')
    with pytest.raises(ValueError,match='binding'):
        p.inverse_parenthesis(rope,root,0,'(')
    g = word('(0)(1)')
    with pytest.raises(ValueError,match='interior'):
        p.graph_boundary_check(g,0,6)
    with pytest.raises(ValueError,match='domain'):
        p.symbol(rope,root,4)


def test_guard_stops_traversal():
    rope = Rope(); root = rope.text('((01)1)')
    def stop():
        raise RuntimeError('bounded stop')
    with pytest.raises(RuntimeError,match='bounded stop'):
        p.leaves(rope,root,1,stop)


def test_producer_persisted_full_certificate(tmp_path):
    import json
    import hsi_v2_b_rank_provenance as runner
    g = word('((01)1)((1))')
    expected,_ = runner.prior.study.measure(runner.prior.study.Engine(g),g.root)
    stages = [dict(stage='a',start=0,stop=3,chars=3),
              dict(stage='b',start=3,stop=12,chars=9)]
    b = runner.Budget(tmp_path)
    result = runner.certify(b,g,expected,stages,range(1,3))
    rows = [json.loads(x) for x in (tmp_path/'occurrences.jsonl').read_text().splitlines()]
    assert result['occurrences'] == len(rows) == 4
    assert result['by_kind'] == {'within-stage':2,'crosses-stage-join':2}
    assert result['global_P_calls'] == 3 and result['H_passes_executed'] == 0
    assert json.loads((tmp_path/'profile.json').read_text()) == expected
    assert [x['parent'] for x in json.loads((tmp_path/'inclusion.json').read_text())].count(None) == 2
