"""Coverage checks only: constructing the bank does not evaluate H or a model."""
import ast
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from v2.predictive_growth import cut_response_bank as bank


@pytest.fixture(scope='module')
def cases():
    return bank.build_cases()


def test_counts_names_and_exact_input_schema(cases):
    assert len(cases) == 6996
    assert Counter(c['panel'] for c in cases) == {'conformance': 6820, 'response': 128, 'directed': 48}
    assert len({c['name'] for c in cases}) == len(cases)
    for c in cases:
        assert set(c) == {'name', 'panel', 'text', 'geometry', 'halo'}
        assert isinstance(c['text'], str) and set(c['text']) <= set('01()')
        assert type(c['halo']) is int and c['halo'] in (-1, 0, 1, 2)
        assert isinstance(c['geometry'], tuple) and len(c['geometry']) == 3
        outer, inner, overlap = c['geometry']
        assert all(type(v) is int for v in c['geometry'])
        assert outer >= 1 and 0 < overlap < inner
        assert c['name'].startswith(c['panel'] + '-')


def test_conformance_full_cartesian_grid_including_empty_and_unbalanced(cases):
    panel = [c for c in cases if c['panel'] == 'conformance']
    words = {''.join(w) for length in range(5) for w in product('01()', repeat=length)}
    assert len(words) == 341
    expected_geometry = {
        (1,2,1), (3,4,1), (4,6,1), (6,4,1), (8,4,3),
        (64,4,1), (64,6,3), (64,9,3), (64,12,3), (5,8,1),
    }
    triples = Counter((c['text'], c['geometry'], c['halo']) for c in panel)
    assert set(triples) == set(product(words, expected_geometry, (-1, 0)))
    assert set(triples.values()) == {1}
    assert Counter(len(c['text']) for c in panel) == {0:20, 1:80, 2:320, 3:1280, 4:5120}
    assert {'', ')(', '((((', '))))'} <= {c['text'] for c in panel}


@pytest.mark.parametrize('suffix', ['', '(0)'])
def test_response_contains_all_sixteen_tails_and_zero_count_classes(cases, suffix):
    tails = [''.join(bits) for bits in product('01', repeat=4)]
    wanted = {f'(111(11){tail})' + suffix: tail for tail in tails}
    selected = [c for c in cases if c['panel'] == 'response' and c['text'] in wanted]
    assert len(selected) == 64
    assert {c['geometry'] for c in selected} == {(20,8,4)}
    assert Counter((c['text'], c['halo']) for c in selected) == Counter(product(wanted, (-1,0,1,2)))
    by_zeros = Counter(wanted[c['text']].count('0') for c in selected if c['halo'] == 0)
    assert by_zeros == {0:1, 1:4, 2:6, 3:4, 4:1}
    assert {t for t in tails if t.count('0') == 2} == {'0011','0101','0110','1001','1010','1100'}


def test_directed_words_geometries_and_correct_b6n_witness(cases):
    expected = {
        ('(0)(11)', (5,8,1)), ('(0000)1', (4,8,1)), ('(0)(0)', (64,4,1)),
        ('(0)'*5, (64,9,3)), ('(0)'*3, (64,6,3)), ('(0)'*7, (64,12,3)),
        ('(0)'*3, (64,4,3)), (')(', (2,4,1)),
        ('(0)(0)00', (20,6,4)), ('(0)((0))', (20,6,4)),
        ('((0))', (20,6,1)), ('((0010100))', (20,6,1)),
    }
    panel = [c for c in cases if c['panel'] == 'directed']
    actual = Counter((c['text'], c['geometry'], c['halo']) for c in panel)
    assert len(expected) == 12
    assert set(actual) == {(text, geometry, halo) for text, geometry in expected for halo in (-1,0,1,2)}
    assert set(actual.values()) == {1}
    b6n = [c for c in panel if '-b6n-' in c['name']]
    assert len(b6n) == 8 and {c['text'] for c in b6n} == {'((0))', '((0010100))'}


def test_deterministic_order_and_fresh_records(cases):
    again = bank.build_cases()
    assert again == cases and again is not cases
    assert all(left is not right for left, right in zip(cases, again))
    again[0]['text'] = 'consumer mutation'
    assert bank.build_cases() == cases
    assert cases[0]['name'] == 'conformance-n0-w000-g00-hlossless'
    assert cases[-1]['name'] == 'directed-b6n-clock-long-h2'


def test_bank_has_only_product_import_and_no_data_or_evaluator_calls():
    tree = ast.parse(Path(bank.__file__).read_text(encoding='utf-8'))
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert len(imports) == 1
    assert isinstance(imports[0], ast.ImportFrom) and imports[0].module == 'itertools'
    assert [item.name for item in imports[0].names] == ['product']
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert all(not isinstance(call, ast.Name) or call.id not in
               {'open', 'eval', 'exec', '__import__'} for call in calls)
