import itertools
import random
import csv
import json

import pytest

from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass
from v2.predictive_growth.organisation_oracle import hybrid, labelled_source, observable, pass_once
from v2.predictive_growth.organisation_colored import ColoredRope
from v2.predictive_growth.organisation_panel import (
    CELL_BITS, aggregate, collapse_one_bounds, decomposition, digest,
    dyadic_variance, subset_one_bounds,
)
from v2.predictive_growth.organisation_synthetic import _counts, run_synthetic
from v2.predictive_growth.organisation_trace import Trace


def compared(text, ram=100, chunk=100, overlap=2):
    rope = Rope()
    trace = Trace(rope)
    source = trace.source(rope.text(text), 'left')
    actual = trace.hybrid(source, ram_chars=ram, max_chunk=chunk, overlap=overlap)
    reference = hybrid(labelled_source(text, 'left'), ram, chunk, overlap)
    expected_content, _, _ = legacy_hybrid_pass(rope, source.content, ram, chunk, overlap)
    assert actual.content == expected_content
    assert rope.expand(actual.content) == ''.join(row[0] for row in reference)
    bits = observable(reference)
    spans = trace.query(actual, 0, len(bits), max_visits=100_000)
    expanded = []
    for row in spans:
        for i in range(row['stop'] - row['start']):
            expanded.append((row['kind'], row['origin'],
                             None if row['source_start'] is None else row['source_start'] + i))
    assert len(expanded) == len(bits)
    for found, expected in zip(expanded, bits):
        assert found[0] == expected[1]
        if found[0] == 'copied':
            assert found[1:] == expected[2:]
    counts = trace.count_range(actual, 0, len(bits))
    assert counts['copied'] == sum(row[1] == 'copied' for row in bits)
    assert counts['transformed'] == sum(row[1] == 'transformed' for row in bits)
    assert counts['copied_ones'] == sum(row[0] == '1' and row[1] == 'copied' for row in bits)
    assert counts['unknown'] == 0
    return trace, actual


def test_exhaustive_short_strings_and_random_historical_chunks():
    for size in range(7):
        for word in itertools.product('01()', repeat=size):
            compared(''.join(word))
    rng = random.Random(62023)
    for _ in range(300):
        text = ''.join(rng.choices('01()', k=rng.randrange(1, 101)))
        compared(text, ram=19, chunk=9, overlap=2)


def test_source_occurrences_do_not_merge_through_content_interning():
    rope = Rope()
    trace = Trace(rope)
    first = trace.source(rope.text('(01)01'), 'first')
    second = trace.source(rope.text('(01)01'), 'second')
    assert first.content == second.content
    joined = trace.concat((first, second))
    rows = trace.query(joined, 0, rope.nodes[joined.content].bits)
    assert {row['origin'] for row in rows if row['kind'] == 'copied'} == {'first', 'second'}


def test_many_to_one_then_copy_and_budget_unknown():
    rope = Rope()
    trace = Trace(rope)
    source = trace.source(rope.text('(11)'), 'B23')
    transformed = trace.prune(source)
    doubled = trace.concat((transformed, transformed))
    assert [row['kind'] for row in trace.query(doubled, 0, 2)] == ['transformed', 'transformed']
    assert trace.query(doubled, 0, 2, max_visits=1)[0]['kind'] == 'unknown'


def test_post_collapse_trim_and_broken_chunk_syntax():
    compared('((01)1)0(11)0()1' * 3, ram=17, chunk=7, overlap=2)
    compared(')0(11' * 7, ram=11, chunk=6, overlap=2)


def test_exact_aggregation_and_variance_identity():
    counts = [0, 2, 2, 0, 1, 1, 0, 2]
    assert aggregate(counts, 2) == [2, 2, 2, 2]
    with pytest.raises(ValueError):
        aggregate(counts, 3)
    energy = dyadic_variance(counts, 2)
    mean = sum(counts) / 16
    variance = sum((x / 2 - mean) ** 2 for x in counts) / len(counts)
    assert sum(energy.values()) == pytest.approx(variance)


def test_source_subset_and_nonlinear_collapse_bounds_exhaustive():
    for length in range(1, 9):
        for word in itertools.product((0, 1), repeat=length):
            ones = sum(word)
            for selected in range(length + 1):
                lo, hi = subset_one_bounds(length, ones, selected)
                observed = [sum(word[i] for i in indexes)
                            for indexes in itertools.combinations(range(length), selected)]
                assert lo == min(observed)
                assert hi == max(observed)
            assert collapse_one_bounds(length, ones, ones) == ((1, 1) if ones == length else (0, 0))
    assert collapse_one_bounds(4, 2, 4) == (0, 1)
    with pytest.raises(ValueError):
        subset_one_bounds(3, 4, 2)


def test_colored_rope_agrees_with_independent_lineage():
    for text in ('((01)1)0(11)', '(00)1', '0(01)', '(()1)011', '((11))00', '01()10'):
        rope = Rope()
        colored = ColoredRope(rope)
        root = colored.source(rope.text(text), 'first')
        output = colored.hybrid(root, ram_chars=17, max_chunk=7, overlap=2)
        expected = observable(hybrid(labelled_source(text, 'first'), 17, 7, 2))
        assert rope.expand(colored.nodes[output].content).replace('(', '').replace(')', '') == ''.join(x[0] for x in expected)
        counts = colored.count_range(output, 0, len(expected))
        assert counts['copied'] == sum(row[1] == 'copied' for row in expected)
        assert counts['transformed'] == sum(row[1] == 'transformed' for row in expected)
        assert counts['copied_ones'] == sum(row[0] == '1' and row[1] == 'copied' for row in expected)
        assert counts['transformed_ones'] == sum(row[0] == '1' and row[1] == 'transformed' for row in expected)
        assert counts['literal'] == 0


def test_colored_exhaustive_one_pass_and_seeded_multichunk_cases():
    cases = (''.join(word) for size in range(7)
             for word in itertools.product('01()', repeat=size))
    rng = random.Random(16422)
    cases = itertools.chain(cases, (
        ''.join(rng.choices('01()', k=rng.randrange(1, 101))) for _ in range(300)))
    for text in cases:
        rope = Rope()
        colored = ColoredRope(rope)
        root = colored.source(rope.text(text), 'synthetic')
        output = colored.hybrid(root, ram_chars=19, max_chunk=9, overlap=2)
        expected = observable(hybrid(labelled_source(text, 'synthetic'), 19, 9, 2))
        counts = colored.count_range(output, 0, len(expected))
        assert counts['copied'] == sum(row[1] == 'copied' for row in expected)
        assert counts['transformed'] == sum(row[1] == 'transformed' for row in expected)
        assert counts['copied_ones'] == sum(row[0] == '1' and row[1] == 'copied' for row in expected)
        assert counts['transformed_ones'] == sum(row[0] == '1' and row[1] == 'transformed' for row in expected)


def test_colored_equal_content_distinct_origin_and_repeated_collapse():
    rope = Rope()
    colored = ColoredRope(rope)
    first = colored.source(rope.text('(11)'), 'first')
    second = colored.source(rope.text('(11)'), 'second')
    assert colored.nodes[first].content == colored.nodes[second].content
    assert first != second
    collapsed, _ = colored.prune(first)
    doubled = colored.cat(collapsed, collapsed)
    assert colored.count_range(doubled, 0, 2)['transformed'] == 2
    assert colored.count_range(doubled, 0, 2)['transformed_ones'] == 2


def test_synthetic_family_invariants():
    for n in (4096, 16384):
        for seed in (1, 2, 101, 116):
            for family in ('F0', 'F1', 'F2', 'F3', 'F4', 'F5'):
                counts = _counts(family, n, seed)
                assert all(0 <= value <= 64 for value in counts)
                assert sum(counts) == 32 * len(counts)
                assert (len(set(counts)) == 1) == (family == 'F0')


def test_synthetic_chunk_dependence_and_embedded_structural_witness():
    rows = run_synthetic()['cases']
    assert len(rows) == 512
    for row in rows:
        if row['family'] == 'F6':
            direct, *chunked = row['observable_sha256']
            assert row['engineering_dependent'] == any(value != direct for value in chunked)
        elif row['family'] == 'F7':
            assert row['source_bits'] == row['n']
            assert row['future_bits'][0] == row['future_bits'][1]
            assert row['future_sha256'][0] != row['future_sha256'][1]
            assert row['same_observable_source'] and row['different_future']


def test_decomposition_rejects_changed_observation(tmp_path):
    panel = {'panel': []}
    rows = []
    for window in range(6):
        start = window * 256 * CELL_BITS
        panel['panel'].append(dict(id=f'B24-fine-{window}', start=start,
                                   counts=[100] * 256))
        for cell in range(256):
            rows.append(dict(window=f'B24-fine-{window}', cell=cell,
                             start=start + cell * CELL_BITS, stop=start + (cell + 1) * CELL_BITS,
                             ones=100, copied=CELL_BITS - 7, transformed=7, literal=0,
                             unknown=0, copied_ones=100, transformed_ones=0,
                             literal_ones=0))
    path = tmp_path / 'coverage.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(
        stage='trace', artifacts={'coverage.csv': digest(path)})), encoding='utf-8')
    assert len(decomposition(panel, path)) == 6
    rows[0]['ones'] = 101
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match='identity differs'):
        decomposition(panel, path)
