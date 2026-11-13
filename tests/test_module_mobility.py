import ast
from collections import Counter, defaultdict
from copy import deepcopy
import random
from pathlib import Path

import pytest

from v2.predictive_growth import module_mobility as core
from v2.predictive_growth import module_mobility_oracle as oracle
from v2.predictive_growth import operation_state_graph as graph


def word(g, text, skew=False):
    nodes = [g.add(3, (1, int(c))) if c in '01' else g.add(1 if c == '(' else 2) for c in text]
    if not skew:
        return g.join(nodes)
    out = 0
    for node in nodes:
        out = g.cat(out, node)
    return out


def payload_word(text, skew=False):
    g = graph.Graph()
    g.root = word(g, text, skew)
    return g.encode(16 << 20)


def check(payload, level):
    g = graph.decode(payload, 16 << 20)
    engine, modules, classes, summary = core.census(g, level)
    result = oracle.verify(oracle.Source(payload), level, engine.terms, engine.proofs, modules, classes, summary)
    return engine, modules, classes, summary, result


@pytest.mark.parametrize('seed', range(12))
def test_every_fixed_module_and_exact_class_against_literal_enumeration(seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('01()') for _ in range(69))
    for level in range(5):
        engine, rows, groups, summary, checked = check(payload_word(text, bool(seed % 2)), level)
        width = 1 << level
        expected = defaultdict(list)
        for j in range(len(text)//width):
            part = text[j*width:(j+1)*width]
            expected[part.translate(str.maketrans('01', '**'))].append(j)
            assert rows[j]['start_bit'] == sum(c in '01' for c in text[:j*width])
            assert rows[j]['stop_bit'] == sum(c in '01' for c in text[:(j+1)*width])
        actual = {tuple(c['modules']): sorted(x['count'] for x in c['contents']) for c in groups}
        literal = {tuple(ids): sorted(Counter(text[j*width:(j+1)*width] for j in ids).values())
                   for ids in expected.values()}
        assert actual == literal
        assert summary['remainder']['chars'] == len(text) % width
        assert checked['status'] == 'closed'


def test_same_words_different_parse_trees_have_identical_canonical_words():
    text = '(00)(11)(01)(10)'
    first, second = check(payload_word(text), 3), check(payload_word(text, True), 3)
    def expand(terms, i):
        r = terms[i]
        return core.SYMBOLS[r[1]]*(1 << r[0]) if len(r) == 2 else expand(terms, r[1])+expand(terms, r[2])
    assert [expand(first[0].terms, r['content_root']) for r in first[1]] == [
            expand(second[0].terms, r['content_root']) for r in second[1]]
    g = graph.Graph()
    g.root = g.cat(word(g, text), word(g, text, True))
    _, rows, classes, _, _ = check(g.encode(16 << 20), 4)
    assert rows[0]['content_root'] == rows[1]['content_root']
    assert len(classes) == 1 and classes[0]['status'] == 'flat'


def test_mobile_flat_singleton_and_structured_mass_are_separate():
    _, rows, groups, summary, _ = check(payload_word('(00)(11)(00)(11)'), 2)
    assert len(groups) == 1 and groups[0]['status'] == 'mobile'
    assert [x['count'] for x in groups[0]['contents']] == [2, 2]
    assert summary['structured_mobile_classes'] == 1 and summary['bit_only_mobile_classes'] == 0
    assert summary['mobile_chars'] == 16 and summary['mobile_bits'] == 8
    assert groups[0]['arrangements_log2_approx'] == pytest.approx(2.584962500721156)
    assert len(rows) == 4
    assert check(payload_word('(00)'*4), 2)[3]['flat_classes'] == 1
    assert check(payload_word('(0)1'), 2)[3]['singleton_classes'] == 1
    assert check(payload_word('0011'), 1)[3]['bit_only_mobile_classes'] == 1


def test_uniform_and_periodic_gigantic_coordinates_do_not_expand_literals():
    g = graph.Graph()
    g.root = word(g, '(00)(11)')
    for _ in range(30):
        g.root = g.cat(g.root, g.root)
    e, rows, _, summary, _ = check(g.encode(16 << 20), 32)
    assert rows[1]['start_char'] == 2**32 and summary['source_chars'] == 2**33
    assert len(e.terms) < 200 and len(e.proofs) < 300
    h = graph.Graph(); h.root = h.add(3, (2**40+17, 0))
    e, rows, _, s, _ = check(h.encode(16 << 20), 36)
    assert len(rows) == 16 and s['remainder']['chars'] == 17
    assert len(e.proofs) < 40


@pytest.mark.parametrize('kind', ['mixed', 'opaque'])
def test_unknown_interiors_are_unresolved_never_flat(kind):
    from v2.predictive_growth import operation_state as op
    g = graph.Graph()
    g.root = g.add(3, (4, 2)) if kind == 'mixed' else g.add(4, op.summarize_text('(01)'))
    e, rows, groups, summary, result = check(g.encode(16 << 20), 1)
    assert summary['status'] == result['status'] == 'unresolved-source'
    assert not rows and not groups and not e.proofs
    assert summary['unresolved_modules'] == 2 and summary['arrangements_log2_approx'] is None


@pytest.mark.parametrize('text', ['', '0', '()0'])
def test_no_complete_modules_or_tail_does_not_trigger_replacement(text):
    _, rows, _, summary, _ = check(payload_word(text), 3)
    assert not rows and summary['full_modules'] == 0
    assert summary['remainder']['chars'] == len(text)


@pytest.mark.parametrize('damage', ['content', 'mask', 'proof-order', 'source-span', 'missing-module',
                                     'missing-class', 'witness', 'summary', 'duplicate-term'])
def test_tampering_is_rejected_by_separate_compressed_replay(damage):
    payload = payload_word('(00)(11)(00)(11)')
    engine, rows, groups, summary, _ = check(payload, 2)
    terms, proofs = deepcopy(engine.terms), deepcopy(engine.proofs)
    rows, groups, summary = deepcopy(rows), deepcopy(groups), deepcopy(summary)
    if damage == 'content':
        rows[0]['content_root'] = rows[1]['content_root']
    elif damage == 'mask':
        rows[0]['mask_root'] = rows[0]['content_root']
    elif damage == 'proof-order':
        p = next(p for p in proofs if len(p) == 7 and p[5] != p[6])
        p[5], p[6] = p[6], p[5]
    elif damage == 'source-span':
        rows[1]['start_char'] += 1
    elif damage == 'missing-module':
        rows.pop()
    elif damage == 'missing-class':
        groups.pop()
    elif damage == 'witness':
        groups[0]['distinguishing_witnesses'][0]['difference'][1] = '1'
        groups[0]['distinguishing_witnesses'][0]['difference'][2] = '1'
    elif damage == 'summary':
        summary['mobile_chars'] = 0
    else:
        terms.append(deepcopy(terms[0]))
    with pytest.raises(ValueError, match='Mobility oracle'):
        oracle.verify(oracle.Source(payload), 2, terms, proofs, rows, groups, summary)


def test_guards_and_independence():
    def stop():
        raise RuntimeError('guard')
    with pytest.raises(RuntimeError, match='guard'):
        core.census(graph.decode(payload_word('(01)'*2), 16 << 20), 2, stop)
    tree = ast.parse(Path(oracle.__file__).read_text(encoding='utf-8'))
    assert {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} <= {'collections'}
    assert {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} <= {'math', 'struct'}
