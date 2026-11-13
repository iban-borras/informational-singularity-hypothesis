"""B6v online AND expressions over shared exact-cardinality variable blocks.

No literal source, future supports or oracle access. Ranges name initial
variables; unions deduplicate copied variables. All constraints are serialized.
"""
import json

from .cut_response_state import ResourceLimit, _integer

MAGIC = b'HSIREL01'
MAX_CHARS = 4096
MAX_ITEMS = 32768
MAX_BYTES = 4 << 20


def length(t):
    return t[2] if t[0] == 'k' else t[3]-t[2] if t[0] == 's' else 1


def union(ranges):
    result = []
    for b, a, z in sorted(ranges):
        if result and result[-1][0] == b and a <= result[-1][2]:
            result[-1][2] = max(result[-1][2], z)
        else:
            result.append([b, a, z])
    return result


def conjunction(ranges, blocks):
    ranges = union(ranges)
    selected = {}
    for b, a, z in ranges:
        selected[b] = selected.get(b, 0)+z-a
    if any(count > blocks[b][0]-blocks[b][1] for b, count in selected.items()):
        return ['k', 0, 1]
    return ['a', ranges] if ranges else ['k', 1, 1]


def append(out, t):
    if out and t[0] == out[-1][0] == 'k' and t[1] == out[-1][1]:
        out[-1][2] += t[2]
    elif out and t[0] == out[-1][0] == 's' and t[1] == out[-1][1] and out[-1][3] == t[2]:
        out[-1][3] = t[3]
    else:
        out.append(t)


def normalize(state):
    if type(state) is not dict or set(state) != {'blocks', 'word'}:
        raise ValueError('Relational state fields')
    blocks, word = state['blocks'], state['word']
    if type(blocks) is not list or type(word) is not list:
        raise ValueError('Relational state lists')
    if len(blocks)+len(word) > MAX_ITEMS:
        raise ResourceLimit('Relational item ceiling')
    for block in blocks:
        if type(block) is not list or len(block) != 2:
            raise ValueError('Cardinality block')
        n, z = map(_integer, block)
        if not 0 < z < n <= MAX_CHARS:
            raise ValueError('Block must be mixed and bounded')
    if sum(b[0] for b in blocks) > MAX_CHARS:
        raise ResourceLimit('Initial variable ceiling')

    def interval(r):
        if type(r) is not list or len(r) != 3:
            raise ValueError('Variable range')
        b, a, z = map(_integer, r)
        if not b < len(blocks) or not 0 <= a < z <= blocks[b][0]:
            raise ValueError('Variable range outside block')
        return [b, a, z]

    out, chars, ranges = [], 0, 0
    for t in word:
        if type(t) is not list or not t:
            raise ValueError('Relational token')
        if t[0] == 'p' and len(t) == 3 and t[1] in ('(', ')'):
            item = ['p', t[1], _integer(t[2])]
        elif t[0] == 'k' and len(t) == 3:
            value, count = map(_integer, t[1:])
            if value > 1 or count == 0:
                raise ValueError('Constant run')
            item = ['k', value, count]
        elif t[0] == 's' and len(t) == 4:
            item = ['s', *interval(t[1:])]
            ranges += 1
        elif t[0] == 'a' and len(t) == 2 and type(t[1]) is list and t[1]:
            ranges += len(t[1])
            if ranges > MAX_ITEMS:
                raise ResourceLimit('Relational range ceiling')
            item = conjunction([interval(r) for r in t[1]], blocks)
        else:
            raise ValueError('Relational token schema')
        chars += length(item)
        if chars > MAX_CHARS or ranges > MAX_ITEMS:
            raise ResourceLimit('Relational state ceiling')
        append(out, item)
    return dict(blocks=[b[:] for b in blocks], word=out)


def from_interval(state):
    """Recode B6p's initial exact run counts; no new assignment information."""
    from .cut_response_state import normalize as initial_normalize
    blocks, word = [], []
    for t in initial_normalize(state):
        if t[0] == 'p':
            append(word, t[:])
        else:
            _, n, lo, hi = t
            if lo != hi:
                raise ValueError('Initial counts must be exact')
            if lo in (0, n):
                append(word, ['k', int(lo == 0), n])
            else:
                append(word, ['s', len(blocks), 0, n])
                blocks.append([n, lo])
    return normalize(dict(blocks=blocks, word=word))


def encode(state):
    data = MAGIC+json.dumps(normalize(state), sort_keys=True, separators=(',', ':'),
                            allow_nan=False).encode('ascii')
    if len(data) > MAX_BYTES:
        raise ResourceLimit('Relational encoded byte ceiling')
    return data


def decode(data):
    if type(data) is not bytes or not data.startswith(MAGIC):
        raise ValueError('Relational codec header')
    if len(data) > MAX_BYTES:
        raise ResourceLimit('Relational encoded byte ceiling')
    state = json.loads(data[len(MAGIC):])
    if encode(state) != data:
        raise ValueError('Noncanonical relational encoding')
    return normalize(state)


def size(state):
    return sum(map(length, state['word']))


def brackets(state):
    result, pos = [], 0
    for t in state['word']:
        if t[0] == 'p':
            result.append([pos, t[1], t[2]])
        pos += length(t)
    return result


def bit_values(state):
    """Exact individual marginals; not independent choices of all bits."""
    result, pos = [], 0
    for t in state['word']:
        if t[0] != 'p':
            values = [t[1]] if t[0] == 'k' else [0, 1]
            result.extend([p, values] for p in range(pos, pos+length(t)))
        pos += length(t)
    return result


def slice_word(word, start, stop):
    out, pos = [], 0
    for t in word:
        n = length(t)
        a, z = max(start-pos, 0), min(stop-pos, n)
        if z > a:
            if t[0] == 'k':
                item = ['k', t[1], z-a]
            elif t[0] == 's':
                item = ['s', t[1], t[2]+a, t[2]+z]
            else:
                item = t[:] if t[0] == 'p' else ['a', [r[:] for r in t[1]]]
            append(out, item)
        pos += n
        if pos >= stop:
            break
    return out


def prune(word, blocks, block, chunk):
    out, events, i, input_pos, output_pos = [], [], 0, 0, 0
    while i < len(word):
        t = word[i]
        j, n, zero, ranges = i+1, 0, False, []
        if t[:2] == ['p', '(']:
            while j < len(word) and word[j][0] != 'p':
                v = word[j]
                n += length(v)
                if v[0] == 'k':
                    zero |= v[1] == 0
                elif v[0] == 's':
                    ranges.append(v[1:])
                else:
                    ranges.extend(v[1])
                if len(ranges) > MAX_ITEMS:
                    raise ResourceLimit('Temporary conjunction range ceiling')
                j += 1
            if n and j < len(word) and word[j][:2] == ['p', ')']:
                value = ['k', 0, 1] if zero else conjunction(ranges, blocks)
                events.append((dict(block=block, chunk=chunk, start=block+chunk+input_pos,
                    stop=block+chunk+input_pos+n+2, open=t[2], close=word[j][2],
                    values=[value[1]] if value[0] == 'k' else [0, 1], kept=True), output_pos))
                append(out, value)
                input_pos += n+2
                output_pos += 1
                i = j+1
                continue
        append(out, t[:] if t[0] != 'a' else ['a', [r[:] for r in t[1]]])
        input_pos += length(t)
        output_pos += length(t)
        i += 1
    return out, events, output_pos


def hybrid(state, geometry, guard=lambda: None):
    if type(geometry) not in (tuple, list) or len(geometry) != 3:
        raise ValueError('Geometry triple required')
    outer, inner, overlap = (_integer(x, 1) for x in geometry)
    if overlap >= inner:
        raise ValueError('Overlap must be smaller than chunk')
    state = normalize(state)
    source, blocks = state['word'], state['blocks']
    total, pos, out_size = size(state), 0, 0
    out, events, schedule = [], [], []
    while pos < total:
        end = min(pos+outer, total)
        cut = end-pos
        if cut == outer:
            depth, last, offset = 0, 0, 0
            for t in slice_word(source, pos, end):
                offset += length(t)
                if t[0] == 'p':
                    depth += 1 if t[1] == '(' else -1
                if depth == 0:
                    last = offset
            cut = last or cut
        local = 0
        while local < cut:
            guard()
            stop = min(local+inner, cut)
            full, collapsed, post_size = prune(slice_word(source, pos+local, pos+stop), blocks, pos, local)
            drop = overlap if local and post_size > overlap else 0
            kept = post_size-drop
            if out_size+kept > MAX_CHARS or len(events)+len(collapsed) > MAX_ITEMS:
                raise ResourceLimit('Relational output/event ceiling')
            for t in slice_word(full, drop, post_size):
                append(out, t)
            for event, offset in collapsed:
                event['kept'] = offset >= drop
                events.append(event)
            schedule.append([pos, end, pos+cut, pos+local, pos+stop, drop, out_size, out_size+kept])
            out_size += kept
            local = stop-overlap if stop < cut else stop
        pos += cut
    return normalize(dict(blocks=blocks, word=out)), events, schedule
