"""Bounded literal B5 oracle. Standard library only; no executor imports."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import re
from typing import NamedTuple


LIMIT = 200_000
LEAF = re.compile(r'\([01]+\)')


class Unit(NamedTuple):
    symbol: str
    start: int
    stop: int
    rank: int
    bit_start: int
    bit_stop: int


def labelled(text, offset=0, bit_offset=0):
    if len(text) > LIMIT or set(text) - set('01()'):
        raise ValueError('Literal oracle requires <=200,000 alphabet characters')
    units, bit = [], bit_offset
    for i, c in enumerate(text, offset):
        after = bit + (c in '01')
        units.append(Unit(c, i, i+1, 0, bit, after))
        bit = after
    return units


def prune(units, step):
    text = ''.join(u.symbol for u in units)
    result, previous = [], 0
    for m in LEAF.finditer(text):
        result.extend(units[previous:m.start()])
        a, b = units[m.start()], units[m.end()-1]
        result.append(Unit(str(int('0' not in m[0])), a.start, b.stop,
                           step, a.bit_start, b.bit_stop))
        previous = m.end()
    result.extend(units[previous:])
    return result


def run(text, horizon, cuts=()):
    if horizon < 0 or any(type(c) is not int or not 0 < c < len(text) for c in cuts):
        raise ValueError('Invalid literal horizon/cuts')
    units = labelled(text)
    points = [0, *sorted(set(cuts)), len(text)]
    result = []
    for a, b in zip(points, points[1:]):
        piece = units[a:b]
        for step in range(1, horizon+1):
            piece = prune(piece, step)
        result.extend(piece)
    return result


def forest(text):
    """Matched intervals with rank None for an empty/blocked pair."""
    labelled(text)
    stack, pairs, bit = [], [], 0
    for i, c in enumerate(text):
        if c == '(':
            stack.append([i, bit, [], 0])
        elif c == ')' and stack:
            a, ba, ranks, direct = stack.pop()
            rank = (None if None in ranks or not (ranks or direct)
                    else 1+max(ranks, default=0))
            pairs.append((a, i+1, ba, bit, rank,
                          int('0' not in text[a:i+1]) if rank else None))
            if stack:
                stack[-1][2].append(rank)
        elif c in '01':
            bit += 1
            if stack:
                stack[-1][3] += 1
    return pairs


def events(text, horizon, cuts):
    selected = [p for p in forest(text) if p[4] is not None and p[4] <= horizon
                and any(p[0] < c < p[1] for c in cuts)]
    result = []
    for p in sorted(selected, key=lambda p: (p[0], -p[1])):
        if not result or p[0] >= result[-1][1]:
            result.append(p)
    return result


def merge(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def disagreement(left, right):
    """Zip original-coordinate partitions; no output-offset Hamming distance."""
    if not left and not right:
        return []
    if not left or not right or (left[0].start, left[-1].stop) != (right[0].start, right[-1].stop):
        raise ValueError('Expected two complete partitions of the same support')
    i = j = 0
    different = []
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        lo, hi = max(a.start, b.start), min(a.stop, b.stop)
        if lo < hi and a != b:
            different.append((lo, hi))
        if a.stop <= b.stop:
            i += 1
        if b.stop <= a.stop:
            j += 1
    return merge(different)


def dispatch(text, outer, inner, overlap):
    labelled(text)
    if not 0 < overlap < inner or outer < 1:
        raise ValueError('Invalid literal H geometry')
    result, pos = [], 0
    while pos < len(text):
        piece = text[pos:pos+outer]
        cut = len(piece)
        if len(piece) == outer:
            depth, last = 0, 0
            for i, c in enumerate(piece, 1):
                depth += (c == '(') - (c == ')')
                if depth == 0:
                    last = i
            cut = last or cut
        local = 0
        while local < cut:
            stop = min(local+inner, cut)
            result.append((pos+local, pos+stop, local > 0))
            local = stop-overlap if stop < cut else stop
        pos += cut
    return result


def hybrid(text, geometry, cuts=()):
    original, result = labelled(text), []
    for chunk, (a, b, trim) in enumerate(dispatch(text, *geometry)):
        points = [a, *sorted(c for c in set(cuts) if a < c < b), b]
        output = []
        for x, y in zip(points, points[1:]):
            output.extend(prune(original[x:y], 1))
        if trim and len(output) > geometry[2]:
            output = output[geometry[2]:]
        result.extend((chunk, u) for u in output)
    return result


def enumerated_pair_mean(labels, strata=None):
    """All distinct-INSTANCE permutations, retaining duplicate-label weights."""
    m = len(labels)
    if m > 8:
        raise ValueError('Permutation oracle is limited to eight instances')
    if m < 2:
        return {}, 1
    strata = [0]*m if strata is None else strata
    groups = {}
    for i, g in enumerate(strata):
        groups.setdefault(g, []).append(i)
    slots = list(groups.values())
    accumulated, trials = Counter(), 0
    for choices in product(*(permutations(s) for s in slots)):
        arranged = list(labels)
        for positions, perm in zip(slots, choices):
            for position, source in zip(positions, perm):
                arranged[position] = labels[source]
        accumulated.update(zip(arranged, arranged[1:]))
        trials += 1
    return {p: Fraction(n, trials*(m-1)) for p, n in accumulated.items()}, trials
