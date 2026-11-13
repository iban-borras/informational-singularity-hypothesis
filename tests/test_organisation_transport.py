import itertools
from collections import Counter
import random

from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.organisation_oracle import hybrid, labelled_source, observable
from v2.predictive_growth.organisation_trace import Trace


def test_transport_matches_independent_explicit_oracle():
    for size in range(6):
        for symbols in itertools.product('01()', repeat=size):
            text = ''.join(symbols)
            rope = Rope()
            trace = Trace(rope)
            source = trace.source(rope.text(text), 'input')
            output = trace.hybrid(source, ram_chars=11, max_chunk=6, overlap=2)
            explicit = observable(hybrid(labelled_source(text, 'input'), 11, 6, 2))
            expected = Counter(('input', row[3] // 2) for row in explicit if row[1] == 'copied')
            result = trace.transport_range(output, 0, len(explicit), 2)
            found = {(row['origin'], row['cell']): row['bits'] for row in result['source_cells']}
            assert found == dict(expected)
            assert result['mass']['copied'] == sum(row[1] == 'copied' for row in explicit)
            assert result['mass']['copied_ones'] == sum(row[0] == '1' and row[1] == 'copied'
                                                       for row in explicit)
            assert result['mass']['transformed_ones'] == sum(row[0] == '1' and row[1] == 'transformed'
                                                            for row in explicit)
            assert result['mass']['unknown'] == 0


def test_transport_keeps_repeated_source_coordinates_and_bounds_work():
    rope = Rope()
    trace = Trace(rope)
    source = trace.source(rope.text('01(11)00'), 'input')
    output = trace.concat((source, source, trace.prune(source)))
    limited = trace.transport_range(output, 0, rope.nodes[output.content].bits, 2, max_visits=1)
    assert limited['mass']['unknown'] > 0
    assert sum(limited['mass'][key] for key in ('copied', 'transformed', 'literal', 'unknown')) == rope.nodes[output.content].bits
    result = trace.transport_range(output, 0, rope.nodes[output.content].bits, 2)
    assert result['mass']['copied'] >= 2 * rope.nodes[source.content].bits
    assert sum(row['bits'] for row in result['source_cells']) == result['mass']['copied']


def test_transport_distinguishes_equal_content_from_two_origins():
    rng = random.Random(20260924)
    for _ in range(50):
        text = ''.join(rng.choices('01()', k=rng.randrange(10, 80)))
        rope = Rope()
        trace = Trace(rope)
        first = trace.source(rope.text(text), 'first')
        second = trace.source(rope.text(text), 'second')
        output = trace.hybrid(trace.concat((first, second)), 19, 9, 2)
        explicit = observable(hybrid(labelled_source(text, 'first')
                                     + labelled_source(text, 'second'), 19, 9, 2))
        expected = Counter((row[2], row[3] // 7) for row in explicit if row[1] == 'copied')
        result = trace.transport_range(output, 0, len(explicit), 7)
        found = {(row['origin'], row['cell']): row['bits'] for row in result['source_cells']}
        assert found == dict(expected)
        assert result['mass']['unknown'] == 0
