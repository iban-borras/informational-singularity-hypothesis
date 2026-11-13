import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.compressed_context import MAX_BYTES, update, wire, digest
from v2.predictive_growth.compressed_context_cases import initial, text_node
from v2.predictive_growth.compressed_context_evaluation import literal_h, literal_runs, runs


def exact(text, geometry=(13, 5, 2)):
    g = graph.Graph()
    g.root = text_node(g, text)
    return dict(state=g.encode(MAX_BYTES).hex(), geometry=list(geometry))


@pytest.mark.parametrize('geometry', [(13, 5, 2), (4, 3, 1), (8, 5, 4)])
def test_exhaustive_tiny_words_two_updates_with_independent_literal_schedule(geometry):
    for n in range(5):
        for chars in itertools.product('01()', repeat=n):
            text = ''.join(chars)
            state = exact(text, geometry)
            for _ in range(2):
                result = update(state)
                text, blocks, schedule = literal_h(text, geometry)
                g = graph.decode(bytes.fromhex(result['context']['state']), MAX_BYTES)
                assert runs(g, g.root) == literal_runs(text)
                assert result['blocks'] == blocks and result['schedule'] == schedule
                assert result['input_sha256'] == digest(wire(state))
                state = result['context']


@pytest.mark.parametrize('geometry', [(960, 16, 4), (960, 16, 8), (1200, 20, 3), (1440, 24, 8)])
def test_fixed_small_cases_match_uninstrumented_graph(geometry):
    state = initial(geometry)
    for _ in range(2):
        result = update(state)
        g = graph.decode(bytes.fromhex(state['state']), MAX_BYTES)
        out = g.hybrid(g.root, *geometry)
        assert result['context']['state'] == g.encode(MAX_BYTES, out).hex()
        state = result['context']


@pytest.mark.parametrize('geometry', [(0, 5, 1), (10, 5, 5), (10, True, 1), (10, 5), (10, 5, 0)])
def test_invalid_geometries_rejected(geometry):
    with pytest.raises(ValueError):
        update(exact('(01)', geometry))


def test_unknown_values_and_extra_context_fields_are_rejected():
    g = graph.Graph()
    g.root = g.add(graph.RUN, (2, 1))
    with pytest.raises(ValueError, match='exact known content'):
        update(dict(state=g.encode(MAX_BYTES).hex(), geometry=[20, 5, 1]))
    with pytest.raises(ValueError, match='context fields'):
        update(dict(**exact('(01)'), future_schedule=[]))


def test_payload_integrity_and_envelope_accounting():
    state = exact('((01))')
    result = update(state)
    assert result['input_envelope_bytes'] == len(wire(state))
    assert result['output_envelope_bytes'] == len(wire(result['context']))
    assert result['input_state_bytes'] == len(bytes.fromhex(state['state']))
    with pytest.raises(ValueError):
        update(dict(state=state['state']+'00', geometry=state['geometry']))
    with pytest.raises(ValueError):
        update(dict(state='00'*(MAX_BYTES+1), geometry=state['geometry']))


def test_resource_guard_interrupts_before_work_continues():
    def stop():
        raise RuntimeError('test stop')
    with pytest.raises(RuntimeError, match='test stop'):
        update(exact('(01)'), stop)


def test_fresh_workers_receive_only_successor_and_geometry():
    script = Path(__file__).resolve().parents[1]/'hsi_v2_b_compressed_context.py'
    original = exact('((01))', (64, 64, 1))
    state, rows = original, []
    for _ in range(2):
        proc = subprocess.run([sys.executable, '-B', str(script), '--worker'], input=wire(state),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=10)
        row = json.loads(proc.stdout)
        assert row['filesystem_open_probe_denied'] and not row['forbidden_imports']
        assert row['input_sha256'] == digest(wire(state))
        rows.append(row)
        state = row['context']
    assert rows[1]['input_sha256'] == rows[0]['output_sha256']
    assert rows[0]['context'] != rows[1]['context']
    assert set(state) == {'state', 'geometry'}


def test_output_run_limit_refuses_unbounded_expansion():
    g = graph.Graph()
    atom = text_node(g, '(01)')
    root = atom
    for _ in range(12):
        root = g.cat(root, root)
    with pytest.raises(ValueError, match='output run ceiling'):
        runs(g, root)
