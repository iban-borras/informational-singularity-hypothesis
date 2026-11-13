from copy import deepcopy
from itertools import product
import random
import re
import pytest

from v2.predictive_growth import reduction_profile as study
from v2.predictive_growth import reduction_profile_oracle as oracle
from v2.predictive_growth.first_divergence import core


def engines(g):
    r = core.Rope()
    node = core.graph_to_rope(g, r)
    return ((study.Engine(g), g.root), (study.Engine(r, True), node))


def literal_counts(text):
    return dict(chars=len(text), bits=text.count('0')+text.count('1'), ones=text.count('1'))


def check(text):
    expected = oracle.census(text)
    for e, root in engines(study.word(text)):
        seen = []
        result, costs = study.measure(e, root, max_passes=128, notify=lambda r, c: seen.append(r))
        assert result['status'] == 'complete'
        assert result['initial'] == expected['initial'] and result['terminal'] == expected['terminal']
        assert [{k: r[k] for k in ('rank','L','W','Z')} for r in result['ranks']] == expected['ranks']
        reduced = text
        for row in seen:
            reduced = re.sub(r'\([01]+\)', lambda m: str(int('0' not in m[0])), reduced)
            assert row['after'] == literal_counts(reduced)
        assert len(costs) == len(expected['ranks'])+1


def test_exhaustive_5461_words_structural_regex_graph_rope():
    for n in range(7):
        for letters in product('01()', repeat=n):
            check(''.join(letters))


def test_deeper_random_and_broken_words():
    rng = random.Random(61101)
    atoms = ['(0)', '(11)', '(()0)', '((01)1)', '((0)(1))', '(', ')', '0', '1']
    for _ in range(128):
        check(''.join(rng.choice(atoms) for _ in range(12)))
    for text in ['('*96+'1'+')'*96, ')()*((0))'.replace('*',''), '(()(0))', '(())', '((00)1)((1)0)']:
        check(text)


def test_unary_hierarchy_invisible_to_bit_loss():
    g = study.word('('*96+'1'+')'*96)
    p, _ = study.measure(study.Engine(g), g.root, max_passes=128)
    assert len(p['ranks']) == 96 and p['terminal'] == dict(chars=1,bits=1,ones=1)
    assert all((r['L'],r['W'],r['Z']) == (1,1,0) for r in p['ranks'])


def test_censored_tail_not_zero_and_zero_probe_required():
    for limit, status in ((2,'censored-pass-limit'), (3,'censored-pass-limit'), (4,'complete')):
        g = study.word('(((0)))')
        p, _ = study.measure(study.Engine(g),g.root,max_passes=limit)
        assert p['status'] == status
        assert p['tail'] == ('zero-certified' if status=='complete' else 'unresolved')


def test_synthetic_large_shared_words_against_scaled_structural_census():
    for case in study.synthetic_cases():
        expected = study.scaled_expected(case, oracle.census(case['unit']))
        for e, root in engines(study.synthetic_graph(case)):
            p, _ = study.measure(e,root)
            assert p['initial']==expected['initial'] and p['terminal']==expected['terminal']
            assert study.compact(p)['ranks']==expected['ranks'] and p['fixed_point_certified']


@pytest.mark.parametrize('damage',['L','W','Z','after','initial','terminal','rank','probe','tail','status'])
def test_saved_profile_corruption(damage):
    g=study.word('((01)1)(1(0))');p,_=study.measure(study.Engine(g),g.root)
    p=deepcopy(p)
    if damage in ('L','W','Z'):p['ranks'][0][damage]+=1
    elif damage=='after':p['ranks'][0]['after']['bits']+=1
    elif damage in ('initial','terminal'):p[damage]['bits']+=1
    elif damage=='rank':p['ranks'][0]['rank']=3
    elif damage=='probe':p['fixed_point_probe_rank']+=1
    elif damage=='tail':p['tail']='unresolved'
    else:p['status']='censored-pass-limit'
    with pytest.raises(ValueError):study.verify(p)


def test_empty_blocked_and_unmatched_remain_distinct():
    p=oracle.census(')(()0)((1))(')
    assert p['syntax']==dict(matched_groups=4,blocked_groups=2,unmatched_open=1,unmatched_close=1)
    assert p['ranks']==[dict(rank=1,L=1,W=1,Z=0),dict(rank=2,L=1,W=1,Z=0)]
    assert p['terminal']==dict(chars=8,bits=2,ones=1)


def test_guard_failure_is_not_completed_profile():
    g=study.word('((01)1)')
    def fail():raise RuntimeError('test budget stop')
    with pytest.raises(RuntimeError,match='budget stop'):
        study.measure(study.Engine(g),g.root,guard=fail)


def test_producer_cell_and_observability(tmp_path, capsys):
    import json
    import hsi_v2_b_reduction_profile as runner
    b=runner.Budget(tmp_path)
    case=study.synthetic_cases()[0]
    expected=study.scaled_expected(case,oracle.census(case['unit']))
    profiles=[]
    for engine in ('Graph','Rope'):
        profile,cost=runner.cell(b,'smoke',engine,lambda:study.synthetic_graph(case),expected)
        assert cost['elapsed_seconds']>=cost['reduction_seconds']>=0
        assert cost['compact_profile_bytes']>0 and cost['sampled_case_peak_rss_bytes']>0
        assert json.loads((tmp_path/f'smoke_{engine}_profile.json').read_text())==profile
        profiles.append(profile)
    assert profiles[0]==profiles[1]
    output=capsys.readouterr().out
    assert all(s in output for s in ('import','global ranks','RAM peak','workers 1','ETA unavailable'))
