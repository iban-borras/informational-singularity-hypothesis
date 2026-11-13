"""Bounded literal H with exact initial supports and marginal class values.

This is an evaluator, not an autonomous predictive state. Supports may encode
the entire input dependency set and are never free information for a predictor.
Only standard-library regex, literal slices and integer bitsets are used.
"""
import re


MAX_CHARS = 4096
MAX_HORIZONS = 16
MAX_HALO = 128
MAX_EVENTS = 32768
LEAF = re.compile(r'\(([01]+)\)')


class ResourceLimit(ValueError):
    """The declared bounded oracle capability was exceeded."""


def _text(text):
    if type(text) is not str or any(c not in '01()' for c in text):
        raise ValueError('Expected literal 01() text')
    if len(text) > MAX_CHARS:
        raise ResourceLimit('Support oracle character ceiling exceeded')


def _natural(value):
    if type(value) is not int or value < 0:
        raise ValueError('Expected a nonnegative integer')
    return value


def initial_class(text, halo):
    """Exact independent-cardinality class induced by an initial halo encoder.

Integer masks use initial character coordinates, including gaps for brackets.
Each block is [mask, exact_zero_count]. Homogeneous blocks are represented by
fixed bits. This does not assert joint independence of future event values.
"""
    _text(text)
    if type(halo) is not int or halo < -1:
        raise ValueError('Halo must be -1 or nonnegative')
    if halo > MAX_HALO:
        raise ResourceLimit('Support oracle halo ceiling exceeded')
    result = dict(length=len(text), bits=0, fixed_zeros=0, fixed_ones=0, blocks=[])
    pos = 0
    while pos < len(text):
        if text[pos] in '()':
            pos += 1
            continue
        end = pos
        while end < len(text) and text[end] in '01':
            end += 1
        left = end if halo == -1 else min(end, pos + halo)
        right = end if halo == -1 else max(left, end - halo)
        for index in (*range(pos, left), *range(right, end)):
            result['fixed_zeros' if text[index] == '0' else 'fixed_ones'] |= 1 << index
        if right > left:
            mask = ((1 << (right-left))-1) << left
            zeros = text[left:right].count('0')
            if zeros in (0, right-left):
                result['fixed_zeros' if zeros else 'fixed_ones'] |= mask
            else:
                result['blocks'].append([mask, zeros])
        result['bits'] |= ((1 << (end-pos))-1) << pos
        pos = end
    return result


def _class(initial):
    if type(initial) is not dict or set(initial) != {
            'length', 'bits', 'fixed_zeros', 'fixed_ones', 'blocks'}:
        raise ValueError('Malformed initial class')
    length = _natural(initial['length'])
    if length > MAX_CHARS:
        raise ResourceLimit('Initial class character ceiling exceeded')
    bits, zeros, ones = (_natural(initial[k]) for k in ('bits', 'fixed_zeros', 'fixed_ones'))
    if bits.bit_length() > length or zeros & ones or (zeros | ones) & ~bits:
        raise ValueError('Invalid fixed-bit masks')
    if type(initial['blocks']) is not list:
        raise ValueError('Malformed blocks')
    assigned = zeros | ones
    for block in initial['blocks']:
        if type(block) not in (list, tuple) or len(block) != 2:
            raise ValueError('Malformed exact-count block')
        mask, count = map(_natural, block)
        if not mask or mask & assigned or mask & ~bits or count > mask.bit_count():
            raise ValueError('Invalid or overlapping exact-count block')
        assigned |= mask
    if assigned != bits:
        raise ValueError('Unassigned initial bits')
    return bits


def class_values(support, initial):
    """Exact attainable AND values over one complete initial encoded class.

Deduplicating original coordinates is essential: copied occurrences are the
same variable. A value 1 is feasible iff every selected fixed bit is 1 and all
zeros of each block fit outside its selected positions. A value 0 is feasible
iff a selected fixed zero exists or a selected block position can carry a zero.
These are marginal possibilities, not jointly attainable event tuples.
"""
    bits = _class(initial)
    support = _natural(support)
    if not support or support & ~bits:
        raise ValueError('Support must be a nonempty subset of initial bits')
    zero = bool(support & initial['fixed_zeros'])
    one = not zero
    for mask, count in initial['blocks']:
        selected = (support & mask).bit_count()
        zero |= count > 0 and selected > 0
        one &= count <= mask.bit_count() - selected
    return ([0] if zero else []) + ([1] if one else [])


def _geometry(geometry):
    if type(geometry) not in (tuple, list) or len(geometry) != 3:
        raise ValueError('Expected geometry (outer, inner, overlap)')
    if any(type(x) is not int for x in geometry):
        raise ValueError('Geometry entries must be integers')
    outer, inner, overlap = geometry
    if outer < 1 or not 0 < overlap < inner:
        raise ValueError('Invalid H geometry')
    return outer, inner, overlap


def _step(word, geometry, guard):
    outer, inner, overlap = geometry
    following, events, schedule, block = [], [], [], 0
    while block < len(word):
        end = min(block+outer, len(word))
        cut = end-block
        if cut == outer:
            depth, last = 0, 0
            for offset, token in enumerate(word[block:end], 1):
                depth += (token[0] == '(')-(token[0] == ')')
                if depth == 0:
                    last = offset
            cut = last or cut
        local = 0
        while local < cut:
            if guard is not None:
                guard()
            stop = min(local+inner, cut)
            source = word[block+local:block+stop]
            text = ''.join(t[0] for t in source)
            pruned, cursor, positions = [], 0, []
            for match in LEAF.finditer(text):
                if len(events) >= MAX_EVENTS:
                    raise ResourceLimit('Support oracle event ceiling exceeded')
                pruned.extend(source[cursor:match.start()])
                support = 0
                for token in source[match.start()+1:match.end()-1]:
                    support |= token[2]
                value = int('0' not in match[1])
                event = dict(block=block, chunk=local,
                    start=block+local+match.start(), stop=block+local+match.end(),
                    open=source[match.start()][1], close=source[match.end()-1][1],
                    values=[value], kept=False, support=support)
                positions.append((event, len(pruned)))
                events.append(event)
                pruned.append((str(value), None, support))
                cursor = match.end()
            pruned.extend(source[cursor:])
            drop = overlap if local and len(pruned) > overlap else 0
            for event, offset in positions:
                event['kept'] = offset >= drop
            out_end = len(following)+len(pruned)-drop
            if out_end > MAX_CHARS:
                raise ResourceLimit('Support oracle successor character ceiling exceeded')
            schedule.append([block, end, block+cut, block+local, block+stop,
                             drop, len(following), out_end])
            following.extend(pruned[drop:])
            local = stop-overlap if stop < cut else stop
        block += cut
    return following, events, schedule


def trace(text, geometry, horizons, guard=None):
    """Literal rows h=0..horizons with exact supports of bits and local events.

Each token carries (literal symbol, initial bracket origin, bit-support mask).
Every generated bit is an AND of its nonempty support. Initial source bits are
singletons; slicing/copying preserves their identities and AND takes set union.
"""
    _text(text)
    geometry = _geometry(geometry)
    if type(horizons) is not int or horizons < 0:
        raise ValueError('Horizons must be a nonnegative integer')
    if horizons > MAX_HORIZONS:
        raise ResourceLimit('Support oracle horizon ceiling exceeded')
    if guard is not None and not callable(guard):
        raise ValueError('Guard must be callable')
    word = [(c, i if c in '()' else None, 1 << i if c in '01' else 0)
            for i, c in enumerate(text)]
    rows, events, schedule = [], [], []
    for h in range(horizons+1):
        rows.append(dict(h=h, word=''.join(t[0] for t in word),
            brackets=[[i, t[0], t[1]] for i, t in enumerate(word) if t[0] in '()'],
            bit_supports=[[i, t[2]] for i, t in enumerate(word) if t[0] in '01'],
            events=events, schedule=schedule))
        if h < horizons:
            word, events, schedule = _step(word, geometry, guard)
    return rows
