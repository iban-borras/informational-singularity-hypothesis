"""Retrospective B24 frame and chunk map from the historical symbolic rope."""
from bisect import bisect_left
from statistics import mean


CELL_BITS = 1 << 20


def trace_hybrid(rope, root, output_start, ram_chars=30_000_000_000,
                 max_chunk=500_000_000, overlap=10_000):
    """Replay one historical pass, recording output spans without expanding bits."""
    if not 0 < overlap < max_chunk or ram_chars < 1:
        raise ValueError('Invalid historical block geometry')
    size, pos, cursor = rope.nodes[root].chars, 0, output_start
    outer_outputs, chunks, blocks = [], [], []
    changed = False
    while pos < size:
        rope.guard()
        end = min(pos + ram_chars, size)
        data = rope.sub(root, pos, end)
        cut = rope.last_prefix_depth(data) if end - pos == ram_chars else end - pos
        cut = cut or end - pos
        part = rope.sub(data, 0, cut)
        inner, local = [], 0
        block_start = cursor
        while local < rope.nodes[part].chars:
            chunk_end = min(local + max_chunk, rope.nodes[part].chars)
            output, found = rope.prune(rope.sub(part, local, chunk_end))
            changed |= found
            trimmed = local > 0 and rope.nodes[output].chars > overlap
            if trimmed:
                output = rope.sub(output, overlap, rope.nodes[output].chars)
            node = rope.nodes[output]
            chunks.append(dict(input_chars=[pos + local, pos + chunk_end],
                               output_bits=[cursor, cursor + node.bits],
                               output_chars=node.chars, outer_block=len(blocks) + 1,
                               inner_chunk=len(inner) + 1, trimmed=trimmed))
            cursor += node.bits
            inner.append(output)
            local = chunk_end - overlap if chunk_end < rope.nodes[part].chars else chunk_end
        block = rope.join(inner)
        blocks.append(dict(input_chars=[pos, pos + cut], output_bits=[block_start, cursor],
                           output_chars=rope.nodes[block].chars, regex_chunks=len(inner)))
        outer_outputs.append(block)
        pos += cut
    output = rope.join(outer_outputs)
    if rope.nodes[output].bits != cursor - output_start:
        raise AssertionError('Chunk bit lengths did not reconstruct frame')
    return output, changed, chunks, blocks


def historical_frame_edges(previous_bits, passes):
    """Top-level B24 concatenation: base, first frame, then prior pass outputs."""
    edges = [0, previous_bits + 1, 2 * previous_bits + 3]
    for row in passes[:-1]:
        edges.append(edges[-1] + row['output_bits'])
    return edges


def haar_energy(counts):
    if len(counts) != 256:
        raise ValueError('Expected 256 fixed fine cells')
    result = {}
    for width in (2, 4, 8, 16, 32, 64, 128, 256):
        half = width // 2
        differences = []
        for start in range(0, len(counts), width):
            left = sum(counts[start:start + half]) / (half * CELL_BITS)
            right = sum(counts[start + half:start + width]) / (half * CELL_BITS)
            differences.append((left - right) ** 2)
        result[str(width)] = mean(differences)
    return result


def nearest_distance(position, boundaries):
    if not boundaries:
        return None
    index = bisect_left(boundaries, position)
    candidates = []
    if index:
        candidates.append(position - boundaries[index - 1])
    if index < len(boundaries):
        candidates.append(boundaries[index] - position)
    return min(candidates)


def seam_positions(rows):
    """Only joins between nonempty traced chunks are observable bit seams."""
    return sorted({a['output_bits'][1] for a, b in zip(rows, rows[1:])
                   if a['output_bits'][1] == b['output_bits'][0]
                   and a['output_bits'][0] < a['output_bits'][1]
                   and b['output_bits'][0] < b['output_bits'][1]})
