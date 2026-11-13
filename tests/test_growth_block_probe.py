"""Independent expanded regex oracle on small words; no HSI file access."""
import re

import pytest

from v2.predictive_growth.block_probe import Blocks


def simplify(word):
    previous = None
    while previous != word:
        previous = word
        word = re.sub('(01|10)', '0', word)
        word = re.sub('0+', '0', word)
        word = re.sub('1+', '1', word)
    return word


def collapse(word):
    return re.sub(r'\([01]+\)', lambda m: simplify(m[0][1:-1]), word)


def oracle(depth):
    w, state = '', '0'
    for _ in range(depth):
        w += state
        state = '('+w+')1'
        previous = None
        while state != previous:
            previous = state
            w += state
            state = collapse(state)
            if len(state) == 1:
                break
        state = simplify(re.sub('[^01]', '', state))
        yield w


def test_same_observable_different_collapse():
    b = Blocks()
    x = b.concat(b.wrap(b.concat(b.zero, b.zero)), b.one)
    y = b.concat(b.zero, b.wrap(b.concat(b.zero, b.one)))
    assert re.sub('[^01]', '', b.expand(x)) == re.sub('[^01]', '', b.expand(y)) == '001'
    assert b.expand(b.prune(x)) == collapse('(00)1') == '01'
    assert b.expand(b.prune(y)) == collapse('0(01)') == '00'


def test_newly_exposed_parent_waits():
    b = Blocks()
    root = b.wrap(b.wrap(b.concat(b.zero, b.one)))
    assert b.expand(b.prune(root)) == '(0)'
    assert b.expand(b.prune(b.prune(root))) == '0'


@pytest.mark.parametrize('depth', range(1, 9))
def test_exact_structure_and_ordered_counts(depth):
    b = Blocks()
    root = b.toy_snapshots(depth)[-1]
    word = list(oracle(depth))[-1]
    assert b.expand(root) == word
    bits = re.sub('[^01]', '', word)
    assert (b.nodes[root].bits, b.nodes[root].ones, b.nodes[root].chars) == (
        len(bits), bits.count('1'), len(word))
    for start, stop in ((0, len(bits)), (1, len(bits)-1)):
        for k in (1, 3, 16, 64, 256):
            if k <= stop-start:
                edges = [start+j*(stop-start)//k for j in range(k+1)]
                assert b.counts(root, start, stop, k) == [
                    bits[a:z].count('1') for a, z in zip(edges, edges[1:])]


def test_guards():
    b = Blocks()
    with pytest.raises(ValueError):
        b.toy_snapshots(9)
    with pytest.raises(ValueError):
        b.wrap(b.empty)
    with pytest.raises(ValueError):
        b.prefix_ones(b.one, 2)
    with pytest.raises(ValueError):
        b.counts(b.one, 0, 1, 2)
    with pytest.raises(ValueError):
        b.expand(b.concat(b.one, b.zero), limit=1)


@pytest.mark.parametrize('depth', range(1, 9))
def test_projected_stage_recurrence_against_regex(depth):
    b = Blocks()
    stages = b.toy_stage_words(depth)[depth]
    word = list(oracle(depth))[-1]
    for root in stages:
        bits = re.sub('[^01]', '', word)
        assert b.expand(root) == bits
        assert b.nodes[root].bits == len(bits)
        assert b.nodes[root].ones == bits.count('1')
        word = collapse(word)
