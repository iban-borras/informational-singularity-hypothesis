import ast
import inspect

import numpy as np
import pytest

from v2.predictive_growth import dependency_grammar_readout as reader


def test_no_executor_or_learner_imports():
    tree = ast.parse(inspect.getsource(reader))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level
            assert node.module in ('collections', 'datetime', 'pathlib', 'statistics')
        if isinstance(node, ast.Import):
            assert all(n.name in ('csv', 'hashlib', 'io', 'json', 'numpy') for n in node.names)


def test_independent_reduction_and_additive_identity():
    losses = np.arange(40, dtype=float).reshape(10, 4)/10
    positions = np.array([2, 4, 6])
    r = reader.reduce(losses, positions, 2)
    assert r['n'] == 3 and r['tail_tokens'] == 2
    assert r['gain'] == pytest.approx(r['smoothing_gain']+r['context_gain'])
    reader.score_check(r, reader.reduce(losses, positions, 2))
    with pytest.raises(ValueError, match='Score gain'):
        reader.score_check(r | {'gain': 1.}, r)
    empty = reader.reduce(losses, [])
    assert empty['losses'] is None and empty['context_gain'] is None
    reader.score_check(empty, empty)


def test_envelope_excess_is_separate_from_positive_context():
    a = dict(n=10, gain=-.1, smoothing_gain=.1, context_gain=-.2, reference_context_gain_max=-.3)
    b = dict(n=10, gain=.15, smoothing_gain=.1, context_gain=.05, reference_context_gain_max=.10)
    empty = dict(n=0)
    result = reader.describe([a, b, empty])
    assert result['scored'] == 2 and result['empty'] == 1
    assert result['context_above_reference_max'] == 1
    assert result['positive_context_above_reference_max'] == 0
    assert result['both_M1_QA_better'] == 1
    assert result['context_gain_positive'] == result['context_gain_negative'] == 1


def test_csv_roundtrip_null_boolean_and_float():
    rows = [dict(key='a', n=0, gain=None, movable=False), dict(key='b', n=2, gain=.3, movable=True)]
    import csv
    import io
    parsed = list(csv.DictReader(io.StringIO(reader.csv_bytes(rows).decode())))
    for a, b in zip(parsed, rows):
        reader.csv_check(a, b)
    with pytest.raises(ValueError, match='CSV gain'):
        reader.csv_check(parsed[1] | {'gain': '.4'}, rows[1])


def test_empty_scope_and_inventory_tamper(tmp_path):
    root = tmp_path/'run'
    root.mkdir()
    identity = {'stage': 'prepare'}
    (root/'identity.json').write_bytes(reader.canonical(identity))
    digest = reader.hashlib.sha256(reader.canonical(identity)).hexdigest().upper()
    manifest = dict(identity_sha256=digest, artifacts={'identity.json': reader.sha(root/'identity.json')})
    (root/'manifest.json').write_bytes(reader.canonical(manifest))
    expected = reader.sha(root/'manifest.json')
    assert reader.inventory(root, expected)[1] == identity
    (root/'extra').write_bytes(b'extra')
    with pytest.raises(ValueError, match='inventory'):
        reader.inventory(root, expected)
    with pytest.raises(ValueError, match='overlaps'):
        reader.analyse(root, tmp_path/'target', root/'bad', '', '')
    assert not (root/'bad').exists()
