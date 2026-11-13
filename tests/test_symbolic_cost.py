from collections import Counter
import json

import pytest

from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.symbolic_cost import CASES, initial, measure, atomic_runs
from v2.predictive_growth.symbolic_cost_evaluation import (
    terminal, analytic_word, analytic_trace, literal_initial, assignments,
    instantiate, literal_h, literal_runs, runs,
)


def test_fixed_bank_sizes_unique_names_and_matched_controls():
    assert len(CASES) == len({c['name'] for c in CASES}) == 72
    assert Counter(c['scale'] for c in CASES) == {'main':58, 'small':14}
    assert Counter((c['scale'], c['kind']) for c in CASES) == {
        ('main','uncertain'):42, ('main','known'):16, ('small','uncertain'):8, ('small','known'):6}
    for c in CASES:
        assert c['n'] <= 64 and c['q'] <= 256
        for value in (0, 1):
            assert any(x['scale'] == c['scale'] and x['q'] == c['q'] and x.get('value') == value for x in CASES)


def test_weighted_dag_accounting_distinguishes_copies_from_variables():
    c = next(c for c in CASES if c['name'] == 'main-n64-k8-scattered')
    m = measure(initial(c))
    assert m['logical_variables'] == 64 and m['active_variables'] == 32
    assert m['physical_unknown_positions'] == 256
    assert m['unknown_expression_nodes'] == m['serialized_support_ranges'] == 32
    assert all(e['physical_uses'] == 8 for e in m['expressions'])
    assert json.loads(sym.wire(m)) == m


@pytest.mark.parametrize('case', [c for c in CASES if c['scale'] == 'small'], ids=lambda c:c['name'])
def test_complete_small_classes_two_horizons(case):
    context = initial(case)
    seed = sym.decode(bytes.fromhex(context['state']))
    omega = list(assignments(seed.blocks))
    texts = [literal_initial(case, a) for a in omega]
    for _ in range(2):
        result = sym.update(context)
        g = sym.decode(bytes.fromhex(result['context']['state']))
        assert g.blocks == seed.blocks
        assert sum(count for _, count in atomic_runs(g)) == g.summaries[g.root].chars
        for i, a in enumerate(omega):
            texts[i], blocks, schedule = literal_h(texts[i], case['geometry'])
            known = instantiate(g, a)
            assert runs(known, known.root) == literal_runs(texts[i])
            assert (result['blocks'],result['schedule']) == (blocks,schedule)
        context = result['context']


@pytest.mark.parametrize('n', [4,8,16,32,64])
def test_expected_support_deduplication_and_isomorphic_range_cost(n):
    for k in (1,2,4,8):
        a = next(c for c in CASES if c['name'] == f'main-n{n}-k{k}-contiguous')
        b = next(c for c in CASES if c['name'] == f'main-n{n}-k{k}-scattered')
        assert terminal(a) == ((0,0,n//2),)
        assert terminal(b) == tuple((0,i,i+1) for i in range(0,n,2))
        assert sum(count for _,count in analytic_word(a,1)) == 7499550180+10000+a['q']+2
        assert sum(count for _,count in analytic_word(a,2)) == 7499550181
        assert analytic_trace(a,1) == analytic_trace(b,1)


def test_full_support_falsifiers_and_known_completions_are_distinct():
    full = [c for c in CASES if c['order'] == 'full']
    assert len(full) == 2 and all(terminal(c) == '0' for c in full)
    for c in full:
        assert c['q'] == c['n']
    known = next(c for c in CASES if c['name'] == 'main-known1-q64')
    assert terminal(known) == '1'


def test_q2_analytic_dispatch_agrees_with_prior_fixed_derivation():
    from v2.predictive_growth.symbolic_context_evaluation import analytic_trace as previous
    c = next(c for c in CASES if c['name'] == 'main-n4-k1-contiguous')
    assert analytic_trace(c,1) == previous(1)
    assert analytic_trace(c,2) == previous(2)


def test_large_word_literal_expansion_is_rejected():
    with pytest.raises(ValueError, match='literal input ceiling'):
        literal_initial(CASES[0], ((0,0,1,1),))
