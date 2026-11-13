from collections import Counter

import numpy as np
import pytest

from v2.predictive_growth import dependency_grammar as grammar
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import finite_memory_source as source
from v2.predictive_growth import finite_memory_verify as independent


def literal_candidates(a, lengths):
    rows = []
    for k in lengths:
        counts = Counter((tuple(a[i-k:i]), a[i]) for i in range(k, len(a)))
        words = sorted({w for w, _ in counts})
        for w in words:
            following = [[b, counts[w, b]] for b in range(72) if counts[w, b]]
            mass = sum(n for _, n in following)
            if mass >= 4:
                rows.append(dict(word=list(w), following=following, mass=mass))
    return rows


def literal_fit(a, pool, name, budget):
    state = memory.base(a)
    k = 32 if name == 'S32' else int(name[1:])
    candidates = [c for c in pool if name == 'S32' or len(c['word']) == k]
    candidates.sort(key=lambda c: (-c['mass']*(len(c['word'])-1 if name == 'S32' else 1),
                                  -len(c['word']) if name == 'S32' else 0, c['word']))
    for c in candidates:
        counts = [0]*72
        for b, n in c['following']:
            counts[b] = n
        rows = state['contexts']+[dict(word=c['word'], counts=counts)]
        trial = dict(state, contexts=rows, recognizer=grammar.recognizer([r['word'] for r in rows]))
        if len(grammar.canonical(trial)) <= budget:
            state = trial
    return state


@pytest.mark.parametrize('a', [[], [0], [1]*20, [0, 1, 0, 0, 1, 0]*10,
    np.random.default_rng(19).integers(0, 6, 700).tolist()])
def test_exact_sparse_counts_against_literal(a):
    orders = (2, 3, 4, 8, 16, 32)
    assert memory.candidates(a, orders) == literal_candidates(a, orders)


@pytest.mark.parametrize('name', ['F2', 'F4', 'S32'])
def test_cost_bound_does_not_change_literal_greedy(name):
    a = np.random.default_rng(7).integers(0, 6, 1400)
    pool = memory.candidates(a, range(2, 7))
    for budget in grammar.BUDGETS:
        model, ledger = memory.fit(a, pool, name, budget)
        assert model == literal_fit(a.tolist(), pool, name, budget)
        assert len(grammar.canonical(model)) <= budget
        assert all(r['trial_bytes'] is None or r['minimum_bytes'] <= r['trial_bytes'] for r in ledger)
        if name == 'S32' and budget == 65536:
            assert any(not r['retained'] for r in ledger)


@pytest.mark.parametrize('a', [[], [0]*200, [0, 1, 1, 0]*100])
def test_export_preserves_all_four_channels(a):
    for budget in grammar.BUDGETS:
        original = grammar.fit(a, budget)
        exported = memory.export_grammar(original)
        actual = memory.frozen_trace(exported, a)
        expected = grammar.loss_trace(a, grammar.compile_model(original), grammar.compile_ablation(original))
        np.testing.assert_array_equal(actual, expected)
        assert len(grammar.canonical(exported)) <= len(grammar.canonical(original))


@pytest.mark.parametrize('name', memory.MODELS)
def test_compiled_probabilities_suffix_and_independent_oracles(name):
    a = np.tile([0, 1, 1, 0, 0, 1, 0, 1], 50)
    state, _ = memory.fit(a, memory.candidates(a), name, 65536)
    target = [0, 1, 1, 0, 0, 1, 3]*30
    loss, used = memory.trace(state, target)
    for oracle in (memory.literal_trace, independent.oracle):
        expected, lengths = oracle(state, target)
        np.testing.assert_allclose(loss, expected, rtol=1e-12, atol=1e-9)
        np.testing.assert_array_equal(used, lengths)
    compiled = memory.compile_state(state)
    for probs in compiled[:3]:
        if probs.size:
            assert np.all(probs > 0)
            np.testing.assert_allclose(probs.sum(axis=-1), 1., atol=1e-12)


def test_causality_changes_no_earlier_loss_or_selection():
    a = np.tile([0, 0, 1, 0, 1, 1], 80)
    state, _ = memory.fit(a, memory.candidates(a), 'S32', 65536)
    before = grammar.canonical(state)
    x, y = a.copy(), a.copy()
    y[170:] = 3
    first, used_first = memory.trace(state, x)
    second, used_second = memory.trace(state, y)
    np.testing.assert_array_equal(first[:170], second[:170])
    np.testing.assert_array_equal(used_first[:171], used_second[:171])
    assert grammar.canonical(state) == before


@pytest.mark.parametrize('n', [0, 127, 128, 129, 159, 256, 267])
def test_scored_support_is_exactly_the_old_support(n):
    for q in grammar.QS:
        expected = np.arange(q, n//q*q, q, dtype=np.int64)
        np.testing.assert_array_equal(memory.positions(n, q), expected[expected >= 128])


def test_invalid_domain_and_no_silent_budget_change():
    for a in ([72], [-1], [1.5]):
        with pytest.raises(ValueError):
            memory.candidates(a)
    with pytest.raises(ValueError):
        memory.fit([0]*20, [], 'F5', 65536)
    with pytest.raises(ValueError):
        memory.fit([0]*20, [], 'F2', 4096)
    with pytest.raises(ValueError):
        memory.positions(300, 3)


@pytest.mark.parametrize('family', source.FAMILIES)
def test_synthetic_namespaces_and_reproducibility(family):
    first = source.synthetic(family, 1, 512)
    second = source.synthetic(family, 1, 512)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert all(a.shape == (512,) and a.dtype == np.uint8 for a in first)
    assert not np.array_equal(first[0], source.synthetic(family, 2, 512)[0])


@pytest.mark.parametrize('lag', [2, 4])
def test_predeclared_active_signal_with_full_length_and_alphabet(lag):
    train, target = source.synthetic('lag'+str(lag), 1)
    pool = memory.candidates(train, (lag,))
    first, _ = memory.fit(train, [], 'F1', 65536)
    higher, _ = memory.fit(train, pool, 'F'+str(lag), 65536)
    baseline = memory.trace(first, target)[0]
    actual = memory.trace(higher, target)[0]
    p = memory.positions(len(target), 1)
    assert (baseline[p]-actual[p]).mean() >= .05
