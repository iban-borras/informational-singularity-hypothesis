"""Source-only density states and conditional, aggregate-plan predictions."""

from bisect import bisect_right
import heapq
import struct


CELL_BITS = 1 << 20
MAGIC = b'HSIBDENS'
HEADER = struct.Struct('<8sQQ')
RECORD = struct.Struct('<QQQ')
BUDGETS = (16 << 10, 64 << 10, 256 << 10)


def encode_state(length, segments, budget):
    """Store a complete source partition; no external rope IDs or hidden tables."""
    if type(length) is not int or length < 1 or budget < HEADER.size + RECORD.size:
        raise ValueError('Invalid source length or state budget')
    payload = bytearray(HEADER.pack(MAGIC, length, len(segments)))
    cursor = 0
    for start, stop, ones in segments:
        if (any(type(x) is not int for x in (start, stop, ones))
                or start != cursor or not start < stop <= length
                or not 0 <= ones <= stop - start):
            raise ValueError('Source segments must partition the source exactly')
        payload.extend(RECORD.pack(start, stop, ones))
        cursor = stop
    if cursor != length or len(payload) > budget:
        raise ValueError('Incomplete source partition or exceeded state budget')
    return bytes(payload)


def decode_state(payload):
    if len(payload) < HEADER.size:
        raise ValueError('Truncated source state')
    magic, length, count = HEADER.unpack_from(payload)
    if magic != MAGIC or count < 1 or len(payload) != HEADER.size + count * RECORD.size:
        raise ValueError('Invalid source state header or record count')
    segments = [RECORD.unpack_from(payload, HEADER.size + i * RECORD.size)
                for i in range(count)]
    if encode_state(length, segments, len(payload)) != payload:
        raise ValueError('Noncanonical source state')
    return length, segments


def _checked_count(count_ones, start, stop):
    value = count_ones(start, stop)
    if type(value) is not int or not 0 <= value <= stop - start:
        raise ValueError('Source counter returned an invalid integer')
    return value


def uniform_state(length, count_ones, budget):
    capacity = (budget - HEADER.size) // RECORD.size
    if capacity < 1 or capacity > 1 << 30:
        raise ValueError('Invalid state capacity')
    n = min(length, capacity)
    edges = [i * length // n for i in range(n + 1)]
    segments = [(a, b, _checked_count(count_ones, a, b))
                for a, b in zip(edges, edges[1:])]
    return encode_state(length, segments, budget)


def _split_candidate(start, stop, ones, count_ones):
    if stop - start < 2:
        return None
    mid = (start + stop) // 2
    left_ones = _checked_count(count_ones, start, mid)
    right_ones = _checked_count(count_ones, mid, stop)
    if left_ones + right_ones != ones:
        raise ValueError('Source count is inconsistent across a split')
    left_len, right_len = mid - start, stop - mid
    gain = (left_ones / left_len - right_ones / right_len) ** 2
    gain *= left_len * right_len / (stop - start)
    return gain, (start, mid, left_ones), (mid, stop, right_ones)


def adaptive_state(length, count_ones, budget):
    """Source-side dyadic density ablation, not a lineage-aware M_L state."""
    capacity = (budget - HEADER.size) // RECORD.size
    if capacity < 1 or capacity > 1 << 30:
        raise ValueError('Invalid state capacity')
    root = (0, length, _checked_count(count_ones, 0, length))
    leaves = {0: root}
    heap = []

    def enqueue(segment):
        candidate = _split_candidate(*segment, count_ones)
        if candidate is not None and candidate[0] > 0:
            gain, left, right = candidate
            heapq.heappush(heap, (-gain, segment[0], left, right))

    enqueue(root)
    while len(leaves) < capacity and heap:
        _, start, left, right = heapq.heappop(heap)
        del leaves[start]
        leaves[left[0]], leaves[right[0]] = left, right
        enqueue(left)
        enqueue(right)
    return encode_state(length, [leaves[start] for start in sorted(leaves)], budget)


def sanitize_plan_cell(row, window, cell):
    """Drop all retrospective one-counts before the predictor receives a row."""
    start, stop = row['target_bits']
    if (row.get('status') != 'certified' or row.get('window') != f'B24-fine-{window}'
            or row.get('cell') != cell or stop - start != CELL_BITS):
        raise ValueError('Transport cell identity or target support differs')
    mass = {key: row['mass'][key] for key in ('copied', 'transformed', 'literal', 'unknown')}
    if (any(type(value) is not int or value < 0 for value in mass.values())
            or mass['unknown'] != 0 or sum(mass.values()) != CELL_BITS):
        raise ValueError('Transport mass does not partition target cell')
    source_cells = []
    for item in row['source_cells']:
        index, bits = item['cell'], item['bits']
        if (item.get('origin') != 'B23:base-occurrence' or type(index) is not int
                or type(bits) is not int or index < 0 or bits < 1):
            raise ValueError('Uncertified source-cell identity or mass')
        source_cells.append((index, bits))
    if sum(bits for _, bits in source_cells) != mass['copied']:
        raise ValueError('Copied mass differs from source-cell transport')
    return dict(window=window, cell=cell, target_start=start,
                source_cells=source_cells, mass=mass)


def source_cell_estimate(length, segments, ends, index):
    start = index * CELL_BITS
    stop = min(length, start + CELL_BITS)
    if start >= length:
        raise ValueError('Transport references beyond B23')
    cursor = start
    estimated_ones = 0.0
    certified_bit = None
    uniform_bit = True
    while cursor < stop:
        segment = segments[bisect_right(ends, cursor)]
        a, b, ones = segment
        overlap = min(stop, b) - cursor
        estimated_ones += overlap * ones / (b - a)
        bit = 0 if ones == 0 else 1 if ones == b - a else None
        if bit is None:
            uniform_bit = False
        elif certified_bit is None:
            certified_bit = bit
        elif bit != certified_bit:
            uniform_bit = False
        cursor += overlap
    return estimated_ones / (stop - start), uniform_bit and certified_bit is not None


def predict_cell(length, segments, row, cache=None, ends=None):
    """Mass-weighted point rule with conservative bounds under unknown multiplicity."""
    cache = {} if cache is None else cache
    ends = [stop for _, stop, _ in segments] if ends is None else ends
    copied_point = copied_lo = copied_hi = 0.0
    for index, bits in row['source_cells']:
        if index not in cache:
            cache[index] = source_cell_estimate(length, segments, ends, index)
        density, pure = cache[index]
        copied_point += bits * density
        if pure:
            copied_lo += bits * density
            copied_hi += bits * density
        else:
            copied_hi += bits
    unresolved = row['mass']['transformed'] + row['mass']['literal']
    point = (copied_point + 0.5 * unresolved) / CELL_BITS
    return dict(predicted_density=point, lower_density=copied_lo / CELL_BITS,
                upper_density=(copied_hi + unresolved) / CELL_BITS,
                unresolved_fraction=unresolved / CELL_BITS,
                bound_kind='multiplicity-safe; independent cell bounds not jointly attainable')
