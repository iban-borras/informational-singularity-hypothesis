from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import re
import subprocess
from types import SimpleNamespace

import pytest

from v2.predictive_growth.historical_hybrid import old_methods
from v2.predictive_growth.historical_rope import Rope, legacy_regex, legacy_hybrid_pass
from v2.predictive_growth.historical_first_pass import frame_after_prefix


def oracle(text):
    return re.sub(r'\(([01]+)\)', lambda m: '0' if '0' in m[1] else '1', text)


def test_arbitrary_broken_strings_and_all_cuts():
    rng = random.Random(21092026)
    rope = Rope()
    for _ in range(300):
        text = ''.join(rng.choices('01()', k=rng.randrange(1, 100)))
        # Different bracketings, not only the balanced join builder.
        root = rope.empty
        for c in text:
            root = rope.cat(root, rope.literals[c])
        node = rope.nodes[root]
        assert (node.chars, node.bits, node.ones) == (len(text), sum(c in '01' for c in text), text.count('1'))
        result, changed = rope.prune(root)
        assert rope.expand(result) == oracle(text)
        assert changed == bool(re.search(r'\([01]+\)', text))
        depth, last = 0, 0
        for i, c in enumerate(text):
            depth += int(c == '(')-int(c == ')')
            if depth == 0:
                last = i+1
        assert rope.last_prefix_depth(root) == last
        bits = ''.join(c for c in text if c in '01')
        for stop in range(len(bits)+1):
            assert rope.prefix_ones(root, stop) == bits[:stop].count('1')
        if len(bits) >= 4:
            counts = rope.counts(root, 1, len(bits), 3)
            edges = [1+j*(len(bits)-1)//3 for j in range(4)]
            assert counts == [bits[a:b].count('1') for a, b in zip(edges, edges[1:])]
        for _ in range(3):
            a, b = sorted(rng.choices(range(len(text)+1), k=2))
            sub = rope.sub(root, a, b)
            assert rope.expand(sub) == text[a:b]
            assert rope.expand(rope.prune(sub)[0]) == oracle(text[a:b])


@pytest.mark.parametrize('text', ['((0))', '()','((1)(0))', ')001((01)111)', '(01', '0)(', '(((1)))'])
def test_pass_is_simultaneous(text):
    rope = Rope()
    root = rope.text(text)
    for _ in range(4):
        root, _ = rope.prune(root)
        text = oracle(text)
        assert rope.expand(root) == text


@pytest.fixture(scope='module')
def legacy_methods():
    repo = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(['git', 'show', '24ff1d2:level0/hybrid_collapse_engine.py'], cwd=repo)
    return old_methods(raw)


def direct_hybrid(text, engine, methods, ram, chunk):
    outputs, changed = [], False
    pos = 0
    while pos < len(text):
        data = text[pos:pos+ram]
        cut = (methods['_find_safe_cut_point'](engine, data, len(data)-1)
               if len(data) == ram else len(data))
        cut = cut or len(data)
        output, found = methods['_collapse_regex'](engine, data[:cut], max_chunk=chunk)
        outputs.append(output)
        changed = changed or found
        pos += cut
    return ''.join(outputs), changed


@pytest.mark.parametrize('ram,chunk', [(25000,20000), (50000,30000), (300000,500000000)])
def test_actual_legacy_methods_multiple_passes(legacy_methods, ram, chunk):
    rng = random.Random(4)
    text = '('+''.join(rng.choices(['(01)', '((0))', '11', ')', '('], k=16000))+')1'
    rope = Rope()
    root = rope.text(text)
    engine = SimpleNamespace(_pattern=re.compile(r'\(([01]+)\)'),
                             simplify_fn=lambda s: '0' if '0' in s else '1')
    for _ in range(5):
        with redirect_stdout(io.StringIO()):
            text, changed = direct_hybrid(text, engine, legacy_methods, ram, chunk)
        root, symbolic_changed, _ = legacy_hybrid_pass(rope, root, ram, chunk)
        assert symbolic_changed == changed
        assert rope.expand(root) == text


def test_import_and_first_pass_witness():
    graph, frame = frame_after_prefix(21)
    rope = Rope()
    root = rope.import_blocks(graph, frame)
    assert rope.nodes[root].chars == 32317132985
    result, changed, blocks = legacy_hybrid_pass(rope, root)
    assert changed
    assert rope.nodes[result].chars == 14435144676
    assert [r['regex_chunks'] for r in blocks] == [61, 5]


def test_bounds_and_resource_guard():
    rope = Rope(max_nodes=4)
    with pytest.raises(RuntimeError):
        rope.guard()
    rope = Rope()
    root = rope.text('(0)')
    with pytest.raises(ValueError):
        rope.sub(root, 0, 4)
    with pytest.raises(ValueError):
        rope.expand(root, limit=2)
    with pytest.raises(ValueError):
        legacy_regex(rope, root, max_chunk=10000)
