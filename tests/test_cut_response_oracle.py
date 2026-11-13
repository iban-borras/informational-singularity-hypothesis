import ast
import inspect

import pytest

from v2.predictive_growth import cut_response_oracle as oracle
from v2.predictive_growth import ordered_provenance_oracle as old


@pytest.mark.parametrize('text,geometry', [
    ('', (20, 8, 4)), ('11001', (3, 2, 1)), ('()', (5, 4, 1)),
    ('(())', (20, 8, 4)), (')((11', (4, 8, 1)), ('((0))', (20, 6, 1)),
    ('((0010100))', (20, 6, 1)), ('(00)(00)(11)(11)', (16, 8, 4)),
    ('(111(11)0011)', (20, 8, 4)), ('(111(11)0110)', (20, 8, 4)),
    ('111(0)11', (20, 5, 3)), ('(1)((0)', (20, 5, 3)),
    ('(1)(1)', (1, 3, 1)), ('(()0)1)', (5, 4, 1)),
])
def test_word_schedule_and_surviving_origins_match_existing_literal_oracle(text, geometry):
    tokens = old.source(text, 'fixture')
    expected_schedule = []
    for row in oracle.trace(text, geometry):
        assert row['word'] == ''.join(token['symbol'] for token in tokens)
        assert row['schedule'] == expected_schedule
        assert row['brackets'] == [[index, token['symbol'], token['char']]
            for index, token in enumerate(tokens) if token['symbol'] in '()']
        tokens, expected_schedule = old.hybrid(tokens, geometry, f"H{row['h']+1}")


def test_trimmed_collapses_are_reported_separately_from_kept_outputs():
    rows = oracle.trace('(111(11)0011)', (20, 8, 4), 2)
    assert rows[0]['events'] == rows[0]['schedule'] == []
    assert rows[1]['word'] == '(11111)'
    assert rows[1]['events'] == [
        dict(block=0, chunk=0, start=4, stop=8, open=4, close=7, values=[1], kept=True),
        dict(block=0, chunk=4, start=4, stop=8, open=4, close=7, values=[1], kept=False),
    ]
    assert rows[2]['word'] == '1'
    assert rows[2]['events'] == [
        dict(block=0, chunk=0, start=0, stop=7, open=0, close=12, values=[1], kept=True)]


def test_equal_post_prune_length_does_not_drop_and_can_orphan_a_parenthesis():
    row = oracle.trace('111(0)11', (20, 5, 3), 1)[1]
    assert row['word'] == '111(01011'
    assert row['brackets'] == [[3, '(', 3]]
    assert len(row['word']) == 9
    assert row['schedule'][1] == [0, 8, 8, 2, 7, 0, 5, 8]
    assert row['events'] == [
        dict(block=0, chunk=2, start=3, stop=6, open=3, close=5, values=[0], kept=True)]


def test_surviving_bracket_copies_keep_duplicate_initial_origins():
    row = oracle.trace('(1)((0)', (20, 5, 3), 1)[1]
    assert row['word'] == '1(()(0'
    assert row['brackets'] == [[1, '(', 3], [2, '(', 4], [3, ')', 2], [4, '(', 3]]
    assert row['events'] == [
        dict(block=0, chunk=0, start=0, stop=3, open=0, close=2, values=[1], kept=True),
        dict(block=0, chunk=2, start=4, stop=7, open=4, close=6, values=[0], kept=True),
    ]


def test_last_zero_depth_boundary_uses_signed_depth_even_after_negative_prefix():
    row = oracle.trace(')((11', (4, 8, 1), 1)[1]
    assert row['word'] == ')((11'
    assert row['schedule'] == [[0, 4, 2, 0, 2, 0, 0, 2], [2, 5, 5, 2, 5, 0, 2, 5]]


def test_p_is_simultaneous_within_each_local_input():
    rows = oracle.trace('((1))', (20, 8, 1), 2)
    assert [row['word'] for row in rows] == ['((1))', '(1)', '1']
    assert rows[1]['events'][0]['open'] == 1
    assert rows[2]['events'][0]['open'] == 0
    assert rows[2]['events'][0]['close'] == 4


def test_guard_is_called_for_each_chunk_and_failure_is_not_swallowed():
    calls = []
    rows = oracle.trace('(1)((0)', (20, 5, 3), 1, guard=lambda: calls.append(1))
    assert len(calls) == len(rows[1]['schedule']) == 2

    def stop():
        raise RuntimeError('fixture guard')

    with pytest.raises(RuntimeError, match='fixture guard'):
        oracle.trace('0', (20, 5, 3), guard=stop)


@pytest.mark.parametrize('geometry', [
    None, (), (1, 2), (1, 2, 1, 0), (0, 2, 1), (1, 1, 1), (1, 2, 0),
    (1, 2, -1), (1, 2, 2), (True, 2, 1), (1, 2.0, 1), (1, 2, True),
])
def test_invalid_geometry_is_rejected(geometry):
    with pytest.raises(ValueError):
        oracle.trace('', geometry)


@pytest.mark.parametrize('horizons', [-1, 5, True, 1.0, None])
def test_horizon_cap_and_type(horizons):
    with pytest.raises(ValueError):
        oracle.trace('', (20, 8, 4), horizons)


def test_input_output_limits_and_alphabet(monkeypatch):
    for text in (None, b'0', 'x', '01 '):
        with pytest.raises(ValueError):
            oracle.trace(text, (20, 8, 4))
    with pytest.raises(oracle.ResourceLimit, match='input'):
        oracle.trace('0'*(oracle.MAX_CHARS+1), (20, 8, 4))
    assert oracle.trace('0'*oracle.MAX_CHARS, (20, 8, 4), 0)[0]['word'] == '0'*oracle.MAX_CHARS
    monkeypatch.setattr(oracle, 'MAX_CHARS', 8)
    with pytest.raises(oracle.ResourceLimit, match='successor'):
        oracle.trace('111(0)11', (20, 5, 3), 1)


def test_empty_word_keeps_empty_rows_and_no_chunk_events():
    assert oracle.trace('', [1, 2, 1]) == [
        dict(h=h, word='', brackets=[], events=[], schedule=[]) for h in range(5)]


def test_implementation_has_only_standard_library_regex_import():
    tree = ast.parse(inspect.getsource(oracle))
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert len(imports) == 1 and isinstance(imports[0], ast.Import)
    assert [alias.name for alias in imports[0].names] == ['re']
