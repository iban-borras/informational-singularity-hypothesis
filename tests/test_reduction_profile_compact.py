from itertools import product
import random
import re
import pytest

from v2.predictive_growth import reduction_profile_compact as compact
from v2.predictive_growth import reduction_profile as profile
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth import ordered_composition_source as source
from v2.predictive_growth.grammar_module_bank import word, repeat


def check(text, skew=False):
    g = scales.decode(word(text, skew).encode(1<<20), 1<<20)
    e = compact.CompactEngine(g)
    root = g.root
    plain = word(text, skew)
    p, _ = profile.measure(profile.Engine(plain), plain.root, 128)
    q, _ = profile.measure(e, root, 128)
    assert q == p
    # A separate literal regex checks the whole word, not just the profile.
    expected = text
    while True:
        following = re.sub(r'\(([01]+)\)', lambda m: str(int('0' not in m[1])), expected)
        if following == expected:
            break
        expected = following
    assert e.text(g.root, 100000) == expected


def test_exhaustive_literal_profiles_and_complete_words():
    for n in range(7):
        for letters in product('01()', repeat=n):
            check(''.join(letters))


def test_deep_random_shared_and_skewed():
    rng = random.Random(61102)
    for _ in range(64):
        text = ''.join(rng.choice(['((01)1)', '(1)', '(()0)', '(', ')', '0', '1']) for _ in range(12))
        for skew in (False, True):
            check(text, skew)
    check('('*96+'1'+')'*96)
    for case in profile.synthetic_cases():
        a = profile.synthetic_graph(case); b = profile.synthetic_graph(case)
        p, _ = profile.measure(profile.Engine(a), a.root)
        q, _ = profile.measure(compact.CompactEngine(b), b.root)
        assert p == q


def test_all_records_order_and_sharing_preserved_and_caches_cleared():
    g = word('((01)1)')
    root = repeat(g, g.root, 35)
    g.cat(root, g.add(3, (1, 1)))  # unreachable tail after the selected root
    before = g.encode(1<<20, root)
    g.sub(root, 0, 3); g.prune(root); g.last_depth(root)
    result, receipt = compact.collect(g, root)
    assert g.encode(1<<20, result) == before
    assert receipt['nodes_removed'] > 0 and receipt['checked_nodes'] == len(g.nodes)
    assert not g.slices and not g.pruned and not g.depths
    assert g.nodes[0] == (0, None)
    again, r = compact.collect(g, result)
    assert again == result and r['nodes_removed'] == 0
    empty, _ = compact.collect(g, 0)
    assert empty == 0 and len(g.nodes) == 1


def test_fixed_node_budget_plain_stops_collected_completes(monkeypatch):
    g = word('('*24+'01'+')'*24)
    g.root = repeat(g, g.root, 12)
    raw = g.encode(1<<20)
    a = scales.decode(raw, 1<<20); b = scales.decode(raw, 1<<20)
    monkeypatch.setattr(source, 'NODE_LIMIT', 200)
    with pytest.raises(RuntimeError, match='node ceiling'):
        profile.measure(profile.Engine(a), a.root)
    p, _ = profile.measure(compact.CompactEngine(b), b.root)
    assert p['fixed_point_certified'] and p['last_reducing_rank'] == 24


def test_reject_corrupt_edges_and_ambiguous_leaf():
    g = word('(0)'); root = g.root
    g.nodes[root] = (5, (root, 0))
    with pytest.raises(ValueError, match='Backward'):
        compact.collect(g, root)
    g = word('0'); g.nodes[g.root] = (3, (2, 1))
    with pytest.raises(ValueError, match='Homogeneous'):
        compact.collect(g, g.root)


def test_guard_abort_and_censored_tail_are_not_completion():
    g = word('(((0)))')
    def fail():raise RuntimeError('budget stop')
    with pytest.raises(RuntimeError, match='budget stop'):
        compact.collect(g, g.root, fail)
    p, _ = profile.measure(compact.CompactEngine(g), g.root, 2)
    assert not p['fixed_point_certified'] and p['tail'] == 'unresolved'


def test_producer_persists_raw_collection_and_profile(tmp_path, capsys):
    import json
    import hsi_v2_b_reduction_profile_compact as runner
    g = word('((01)1)');expected = dict(initial=profile.Engine(g).counts(g.root))
    b = runner.prior.Budget(tmp_path)
    p, c = runner.cell(b, 'smoke', lambda:word('((01)1)'), expected)
    raw = [json.loads(x) for x in (tmp_path/'smoke_Graph_raw_passes.jsonl').read_text().splitlines()]
    receipts = [json.loads(x) for x in (tmp_path/'smoke_Graph_collections.jsonl').read_text().splitlines()]
    assert len(raw) == p['passes_executed'] == len(receipts)+1
    assert [r['profile'] for r in raw[:-1]] == p['ranks']
    assert all('allocated_nodes' in x and 'net_nodes_change' in x and 'new_nodes' not in x for x in c['per_pass'])
    assert c['collection_seconds'] > 0 or all(x['seconds']==0 for x in receipts)
    output = capsys.readouterr().out
    assert all(t in output for t in ('import', 'exact collection', 'RAM peak', 'workers 1', 'ETA unavailable'))
