import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.symbolic_context_cases import initial, text_node
from v2.predictive_growth.symbolic_context_evaluation import (
    assignments, instantiate, symbolic_runs, union_runs, literal_initial,
    literal_h, literal_runs, runs,
)


def state(text, geometry=(13, 5, 2)):
    g = sym.Graph([(2, 1)])
    g.root = g.join([g.add(sym.EXPR, ((0, 'ab'.index(c), 'ab'.index(c)+1),)) if c in 'ab'
                     else text_node(g, c) for c in text])
    return dict(state=g.encode().hex(), geometry=list(geometry))


def test_shared_variable_union_distinguishes_pair_from_copy():
    g = sym.Graph([(2, 1), (2, 1)])
    a, b, c = ((0, 0, 1),), ((0, 1, 2),), ((1, 0, 1),)
    assert g.both(a, b) == 0
    assert g.both(a, a) == a
    assert g.both(a, c) == a+c
    assert g.both(g.both(a, c), a) == a+c
    assert g.both(1, a) == a and g.both(0, a) == 0


@pytest.mark.parametrize('geometry', [(13, 5, 2), (4, 3, 1), (8, 5, 4)])
def test_exhaustive_tiny_uncertain_words_pointwise_two_horizons(geometry):
    # 259 templates per geometry, 2 assignments, 2 horizons: 3,108 checks total.
    for n in range(4):
        for chars in itertools.product('01()ab', repeat=n):
            template = ''.join(chars)
            context = state(template, geometry)
            literals = [template.replace('a', str(a)).replace('b', str(b)) for a, b in ((0, 1), (1, 0))]
            for _ in range(2):
                result = sym.update(context)
                g = sym.decode(bytes.fromhex(result['context']['state']))
                words = []
                for i, assignment in enumerate(assignments(g.blocks)):
                    literals[i], blocks, schedule = literal_h(literals[i], geometry)
                    known = instantiate(g, assignment)
                    word = runs(known, known.root)
                    assert word == literal_runs(literals[i])
                    assert result['blocks'] == blocks and result['schedule'] == schedule
                    words.append(word)
                assert symbolic_runs(g) == union_runs(words)
                context = result['context']


@pytest.mark.parametrize('mode', ['paired', 'copied', 'independent'])
@pytest.mark.parametrize('geometry', [(960, 16, 4), (1440, 24, 8)])
def test_fixed_small_contexts_pointwise_and_constraints_retained(mode, geometry):
    context = initial(geometry, mode)
    seed = sym.decode(bytes.fromhex(context['state']))
    omega = list(assignments(seed.blocks))
    literals = [literal_initial(geometry, mode, a) for a in omega]
    for _ in range(2):
        row = sym.update(context)
        g = sym.decode(bytes.fromhex(row['context']['state']))
        assert g.blocks == seed.blocks
        for i, a in enumerate(omega):
            literals[i], blocks, schedule = literal_h(literals[i], geometry)
            out = instantiate(g, a)
            assert runs(out, out.root) == literal_runs(literals[i])
            assert (row['blocks'], row['schedule']) == (blocks, schedule)
        context = row['context']


def test_boundary_and_zero_is_not_a_homogeneous_zero_run():
    g = sym.decode(bytes.fromhex(state('0aa1')['state']))
    assert g.summaries[g.root].head_value == 0
    assert symbolic_runs(g) == [['0', 1], ['?', 2], ['1', 1]]


@pytest.mark.parametrize('bad', [
    {'blocks': [[2, 1]], 'nodes': [[sym.EXPR, [[0, 0, 3]]]]},
    {'blocks': [[2, 1]], 'nodes': [[sym.CONCAT, [0, 0]]]},
    {'blocks': [[2, 1]], 'nodes': [[sym.EXPR, [[0, 0, 1], [0, 0, 1]]]]},
    {'blocks': [[2, 1]], 'nodes': [[sym.RUN, [1, 1]], [sym.RUN, [1, 1]]]},
    {'blocks': [[2, 2]], 'nodes': [[sym.EMPTY, None]]},
    {'blocks': [[True, 1]], 'nodes': [[sym.EMPTY, None]]},
    {'blocks': [[65, 1]], 'nodes': [[sym.EMPTY, None]]},
    {'blocks': [], 'nodes': [[True, None]]},
])
def test_invalid_or_noncanonical_codec_rejected(bad):
    with pytest.raises(ValueError):
        sym.decode(sym.MAGIC+sym.wire(bad))


@pytest.mark.parametrize('geometry', [[0, 5, 1], [10, 5, 5], [10, True, 1], [10, 5], [10, 5, 0]])
def test_invalid_geometry_rejected(geometry):
    with pytest.raises(ValueError):
        sym.update(state('(ab)', geometry))


def test_future_fields_payload_and_height_budgets_rejected():
    with pytest.raises(ValueError, match='context fields'):
        sym.update(dict(**state('(ab)'), future_schedule=[]))
    with pytest.raises(ValueError, match='state bytes'):
        sym.decode(b'x'*(sym.MAX_BYTES+1))
    g = sym.Graph()
    root = g.bit(1)
    with pytest.raises(ValueError, match='height'):
        for _ in range(260):
            root = g.cat(root, g.bit(1))


def test_resource_guard_and_chunk_limit_stop():
    def stop():
        raise RuntimeError('test stop')
    with pytest.raises(RuntimeError, match='test stop'):
        sym.update(state('(ab)'), stop)
    g = sym.Graph()
    g.root = g.add(sym.RUN, (1, 5000))
    with pytest.raises(ValueError, match='inner chunk ceiling'):
        sym.update(dict(state=g.encode().hex(), geometry=[6000, 2, 1]))


def test_fresh_workers_only_current_context_and_geometry():
    script = Path(__file__).resolve().parents[1]/'hsi_v2_b_symbolic_context.py'
    context, rows = state('((ab))', (64, 64, 1)), []
    for _ in range(2):
        process = subprocess.run([sys.executable, '-B', str(script), '--worker'], input=sym.wire(context),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=10)
        row = json.loads(process.stdout)
        assert row['filesystem_open_probe_denied'] and not row['forbidden_imports']
        assert row['input_sha256'] == sym.digest(sym.wire(context))
        assert row['input_envelope_bytes'] == len(sym.wire(context))
        assert row['output_envelope_bytes'] == len(sym.wire(row['context']))
        rows.append(row)
        context = row['context']
    assert rows[1]['input_sha256'] == rows[0]['output_sha256']
    assert rows[0]['context'] != rows[1]['context']
    assert set(context) == {'state', 'geometry'}
    g = sym.decode(bytes.fromhex(context['state']))
    assert symbolic_runs(g) == [['0', 1]] and g.blocks == ((2, 1),)


def test_marginal_expansion_refuses_repetitive_unbounded_output():
    g = sym.Graph()
    node = text_node(g, '(01)')
    for _ in range(12):
        node = g.cat(node, node)
    g.root = node
    with pytest.raises(ValueError, match='output run ceiling'):
        symbolic_runs(g)
