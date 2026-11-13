"""Bounded, open-loop B stage summaries; no target or snapshot reader."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import hashlib
import heapq
import math
import struct

from .stage_transport import Profile, next_stages


SOURCE_TAG = 0
COPY_TAG = 256
ZERO_TAG = 65000
ONE_TAG = 65001
MIXED_TAG = 65535
MAX_SEGMENTS = 128
MAX_STATE_BYTES = 65536
TAIL_START = 492325669885
TAIL_STOP = 686779035011
WINDOW_BITS = 1 << 28
WINDOW_CELLS = 256
WINDOW_COUNT = 6


@dataclass(frozen=True)
class Stage:
    length: int
    segments: tuple[tuple[int, float, int], ...]
    prefix: bytes = b''
    suffix: bytes = b''


def choose_windows(start, stop, width, count, namespace):
    """Pure selection formula; production calls it only after authorization."""
    span = stop - start
    bounds = [start + j * span // count for j in range(count + 1)]
    result = []
    for j in range(count):
        room = bounds[j + 1] - bounds[j] - width + 1
        if room <= 0:
            raise ValueError('Window does not fit its band')
        key = f'{namespace}|{j}'.encode('ascii')
        selected = bounds[j] + int.from_bytes(hashlib.sha256(key).digest(), 'big') % room
        result.append((selected, selected + width))
    return tuple(result)


def windows():
    return choose_windows(TAIL_START, TAIL_STOP, WINDOW_BITS, WINDOW_COUNT,
                          'hsi-v2-b24-lineage-fine-v1')


def normalized_edges(edges, observed_start, observed_stop, model_start, model_stop):
    if not observed_start < observed_stop or not model_start < model_stop:
        raise ValueError('Invalid alignment supports')
    result = [model_start + (x - observed_start) * (model_stop - model_start)
              // (observed_stop - observed_start) for x in edges]
    if (edges[0] < observed_start or edges[-1] > observed_stop
            or any(a >= b for a, b in zip(result, result[1:]))):
        raise ValueError('Collapsed or out-of-support normalized cell')
    return result


def source_stages(profiles, motifs=None):
    if len(profiles) != 21 or motifs is not None and len(motifs) != 21:
        raise ValueError('Expected all 21 B20 source stages')
    result = []
    for j, profile in enumerate(profiles):
        if not isinstance(profile, Profile) or profile.bins != MAX_SEGMENTS:
            raise ValueError('B20 source profile must have 128 cells')
        starts = [profile.length * i // profile.bins for i in range(profile.bins)]
        word = (b'', b'') if motifs is None else motifs[j]
        prefix, suffix = word
        if motifs is not None and (len(prefix) != min(64, profile.length)
                                   or len(suffix) != min(64, profile.length)
                                   or any(b > 1 for b in prefix + suffix)):
            raise ValueError('Invalid B20 edge motifs')
        result.append(Stage(profile.length,
                            tuple((start, density, SOURCE_TAG + j)
                                  for start, density in zip(starts, profile.densities)),
                            prefix, suffix))
    return tuple(result)


def _edge_bits(parts, trailing):
    output = b''
    iterator = reversed(parts) if trailing else iter(parts)
    for value, _ in iterator:
        remaining = 64 - len(output)
        if remaining == 0:
            break
        if isinstance(value, int):
            bits = bytes((value,))
        else:
            bits = value.suffix[-remaining:] if trailing else value.prefix[:remaining]
            if len(bits) < min(remaining, value.length):
                raise ValueError('Missing exact source edge motif')
        output = bits + output if trailing else output + bits
    return output


def _pieces(part, offset, tag, exact_edges):
    if isinstance(part, int):
        return [(offset, offset + 1, float(part), tag)]
    exact = {}
    if exact_edges:
        for i, bit in enumerate(part.prefix):
            exact[i] = bit
        start = part.length - len(part.suffix)
        for i, bit in enumerate(part.suffix):
            if start + i in exact and exact[start + i] != bit:
                raise ValueError('Inconsistent overlapping motifs')
            exact[start + i] = bit
    positions = sorted(exact)
    result = []
    for i, (start, density, _) in enumerate(part.segments):
        stop = part.segments[i + 1][0] if i + 1 < len(part.segments) else part.length
        first = bisect_left(positions, start)
        last = bisect_left(positions, stop)
        cursor = start
        for point in positions[first:last]:
            if point > cursor:
                result.append((offset + cursor, offset + point, density, tag))
            result.append((offset + point, offset + point + 1, float(exact[point]), tag))
            cursor = point + 1
        if cursor < stop:
            result.append((offset + cursor, offset + stop, density, tag))
    return result


def _reduce(pieces):
    """Deterministic adjacent merge with O(m log m) heap maintenance."""
    if not pieces or pieces[0][0] != 0:
        raise ValueError('Noncontiguous stage')
    for a, b in zip(pieces, pieces[1:]):
        if a[1] != b[0]:
            raise ValueError('Gap in stage components')
    if len(pieces) <= MAX_SEGMENTS:
        return tuple((a, d, tag) for a, _, d, tag in pieces)
    rows = [list(row) for row in pieces]
    before = [i - 1 for i in range(len(rows))]
    after = [i + 1 for i in range(len(rows))]
    after[-1] = -1
    alive = [True] * len(rows)
    heap = []

    def offer(i):
        j = after[i]
        if j < 0:
            return
        a, b = rows[i], rows[j]
        wa, wb = a[1] - a[0], b[1] - b[0]
        same = a[3] == b[3] and a[3] != MIXED_TAG
        cost = wa * wb / (wa + wb) * (a[2] - b[2]) ** 2
        heapq.heappush(heap, (0 if same else 1, cost, a[0], i, j))

    for i in range(len(rows) - 1):
        offer(i)
    count = len(rows)
    while count > MAX_SEGMENTS:
        _, _, _, i, j = heapq.heappop(heap)
        if not alive[i] or not alive[j] or after[i] != j:
            continue
        a, b = rows[i], rows[j]
        wa, wb = a[1] - a[0], b[1] - b[0]
        tag = a[3] if a[3] == b[3] else MIXED_TAG
        k = len(rows)
        rows.append([a[0], b[1], (wa * a[2] + wb * b[2]) / (wa + wb), tag])
        left, right = before[i], after[j]
        before.append(left)
        after.append(right)
        alive.append(True)
        alive[i] = alive[j] = False
        if left >= 0:
            after[left] = k
            offer(left)
        if right >= 0:
            before[right] = k
        offer(k)
        count -= 1
    head = next(i for i in range(len(rows)) if alive[i] and before[i] < 0)
    result = []
    while head >= 0:
        a, _, density, tag = rows[head]
        result.append((a, density, tag))
        head = after[head]
    if len(result) != MAX_SEGMENTS:
        raise AssertionError('Merge count drift')
    return tuple(result)


def next_lineage(previous, motifs=False):
    n = len(previous) - 1
    current = []
    for j in range(n + 2):
        parts = [(previous[min(j, n)], COPY_TAG + min(j, n)), (0, ZERO_TAG)]
        for q in range(j, n + 1):
            parts.extend(((previous[q], COPY_TAG + q), (0, ZERO_TAG), (1, ONE_TAG)))
        for _ in range(j + 1):
            parts.extend(((0, ZERO_TAG), (1, ONE_TAG)))
        pieces, offset = [], 0
        for part, tag in parts:
            pieces.extend(_pieces(part, offset, tag, motifs))
            offset += 1 if isinstance(part, int) else part.length
        edges = (_edge_bits(parts, False), _edge_bits(parts, True)) if motifs else (b'', b'')
        current.append(Stage(offset, _reduce(pieces), *edges))
    return tuple(current)


def _pieces_of(stage):
    if isinstance(stage, Profile):
        return [(stage.length * i // stage.bins,
                 stage.length * (i + 1) // stage.bins, value)
                for i, value in enumerate(stage.densities)]
    return [(start,
             stage.segments[i + 1][0] if i + 1 < len(stage.segments) else stage.length,
             density)
            for i, (start, density, _) in enumerate(stage.segments)]


def densities(stage, edges):
    pieces = _pieces_of(stage)
    if not pieces or pieces[0][0] != 0 or pieces[-1][1] != stage.length:
        raise ValueError('Invalid stage support')
    starts = [piece[0] for piece in pieces]
    values = []
    for a, b in zip(edges, edges[1:]):
        if not 0 <= a < b <= stage.length:
            raise ValueError('Invalid query interval')
        i = bisect_right(starts, a) - 1
        mass = 0.0
        while i < len(pieces) and pieces[i][0] < b:
            left, right, density = pieces[i]
            mass += (min(b, right) - max(a, left)) * density
            i += 1
        values.append(mass / (b - a))
    return values


def serialize(model, depth, stages, alignment=(0, 0, 0, 0)):
    if model not in ('M0', 'M1', 'M2') or len(stages) != depth + 1:
        raise ValueError('Invalid model or stage count')
    header = struct.pack('<8sBBH4Q', b'HSIBCL1\0', int(model[1]), depth,
                         len(stages), *alignment)
    payload = bytearray(header.ljust(64, b'\0'))
    for stage in stages:
        pieces = _pieces_of(stage)
        if not 1 <= len(pieces) <= MAX_SEGMENTS or stage.length < len(pieces):
            raise ValueError('Invalid serialized stage size')
        if model == 'M1' and (stage.prefix or stage.suffix):
            raise ValueError('M1 cannot carry hidden edge motifs')
        payload.extend(struct.pack('<QH', stage.length, len(pieces)))
        if model == 'M0':
            payload.extend(struct.pack('<' + 'd' * len(pieces), *(p[2] for p in pieces)))
        else:
            for start, density, tag in stage.segments:
                payload.extend(struct.pack('<QdH', start, density, tag))
            if model == 'M2':
                if max(len(stage.prefix), len(stage.suffix)) > 64:
                    raise ValueError('Motif overlong')
                pre = sum(bit << i for i, bit in enumerate(stage.prefix))
                suf = sum(bit << i for i, bit in enumerate(stage.suffix))
                payload.extend(struct.pack('<QQBB', pre, suf,
                                           len(stage.prefix), len(stage.suffix)))
    if len(payload) > MAX_STATE_BYTES:
        raise ValueError(f'Serialized state exceeds 64 KiB: {len(payload)} bytes')
    return bytes(payload)


def deserialize(payload):
    if not 64 <= len(payload) <= MAX_STATE_BYTES:
        raise ValueError('Invalid state byte count')
    magic, model_id, depth, count, *alignment = struct.unpack_from('<8sBBH4Q', payload)
    if magic != b'HSIBCL1\0' or model_id not in (0, 1, 2) or count != depth + 1:
        raise ValueError('Invalid state header')
    model = f'M{model_id}'
    offset, stages = 64, []
    for _ in range(count):
        length, number = struct.unpack_from('<QH', payload, offset)
        offset += 10
        if not 1 <= number <= MAX_SEGMENTS or length < number:
            raise ValueError('Invalid stage record count')
        if model == 'M0':
            values = struct.unpack_from('<' + 'd' * number, payload, offset)
            offset += 8 * number
            stages.append(Profile(length, tuple(values)))
        else:
            segs = []
            for _ in range(number):
                segs.append(struct.unpack_from('<QdH', payload, offset))
                offset += 18
            prefix = suffix = b''
            if model == 'M2':
                pre, suf, np, ns = struct.unpack_from('<QQBB', payload, offset)
                offset += 18
                if np > 64 or ns > 64:
                    raise ValueError('Invalid motif length')
                prefix = bytes((pre >> i) & 1 for i in range(np))
                suffix = bytes((suf >> i) & 1 for i in range(ns))
            starts = [s[0] for s in segs]
            if starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= length:
                raise ValueError('Invalid segment boundaries')
            stages.append(Stage(length, tuple(segs), prefix, suffix))
    if offset != len(payload):
        raise ValueError('Trailing state bytes')
    for stage in stages:
        if any(not math.isfinite(p[2]) or not 0 <= p[2] <= 1
               for p in _pieces_of(stage)):
            raise ValueError('Invalid state density')
    return model, depth, tuple(stages), tuple(alignment)


def advance(model, stages):
    if model == 'M0':
        return next_stages(stages, MAX_SEGMENTS)
    if model in ('M1', 'M2'):
        return next_lineage(stages, model == 'M2')
    raise ValueError('Unknown model')
