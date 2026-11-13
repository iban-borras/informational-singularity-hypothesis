"""Count one historical regex pass on a virtual tree, never materializing B."""
from .block_probe import Blocks


def frame_after_prefix(depth=21):
    if not 0 <= depth <= 21:
        raise ValueError('This diagnostic only derives the pre-hybrid prefix')
    graph = Blocks()
    root = graph.empty
    for _ in range(depth):
        base = graph.concat(root, graph.zero)
        frame = graph.concat(graph.wrap(base), graph.one)
        initial_chars = graph.nodes[frame].chars
        pieces = [base]
        while True:
            pieces.append(frame)
            following = graph.prune(frame)
            if following == frame or graph.nodes[following].chars == 1:
                break
            frame = following
        if initial_chars <= 100_000_000:
            pieces.append(graph.zero)
        root = graph.concat(*pieces)
    return graph, graph.concat(graph.wrap(graph.concat(root, graph.zero)), graph.one)


def collapsed_range_chars(graph, root, start, stop):
    """Length of re.sub on a substring: only wholly contained leaf wraps match."""
    node = graph.nodes[root]
    if not 0 <= start <= stop <= node.chars:
        raise ValueError('Structural range outside node')
    if start == stop:
        return 0
    if start == 0 and stop == node.chars:
        return graph.nodes[graph.prune(root)].chars
    if node.kind == 'wrap':
        child = node.children[0]
        size = graph.nodes[child].chars
        inside = collapsed_range_chars(graph, child, max(0, start-1), min(size, stop-1))
        return inside+int(start == 0)+int(stop == node.chars)
    count, offset = 0, 0
    for child in node.children:
        end = offset+graph.nodes[child].chars
        if offset < stop and end > start:
            count += collapsed_range_chars(graph, child, max(0, start-offset), min(end, stop)-offset)
        offset = end
        if offset >= stop:
            break
    return count


def legacy_regex_trace(graph, root, start, stop, max_chunk=500_000_000, overlap=10000):
    if not 0 < overlap < max_chunk:
        raise ValueError('Chunk must exceed overlap')
    size = stop-start
    if size <= max_chunk:
        output = collapsed_range_chars(graph, root, start, stop)
        return [dict(start=start, stop=stop, collapsed_chars=output, discarded_chars=0, output_chars=output)]
    rows, pos = [], start
    while pos < stop:
        end = min(pos+max_chunk, stop)
        output = collapsed_range_chars(graph, root, pos, end)
        discarded = overlap if pos > start and output > overlap else 0
        rows.append(dict(start=pos, stop=end, collapsed_chars=output,
                         discarded_chars=discarded, output_chars=output-discarded))
        pos = end-overlap if end < stop else end
    return rows


def first_hybrid_pass(max_ram_chars=30_000_000_000, max_chunk=500_000_000, overlap=10000):
    graph, frame = frame_after_prefix()
    size = graph.nodes[frame].chars
    # B22's first outer block is strictly inside its initial enclosing pair.
    if not max_ram_chars < size-1 < 2*max_ram_chars:
        raise ValueError('This trace is restricted to the two-block B22 first pass')
    rows = []
    for number, (start, stop) in enumerate(((0, max_ram_chars), (max_ram_chars, size)), 1):
        for row in legacy_regex_trace(graph, frame, start, stop, max_chunk, overlap):
            rows.append(dict(outer_block=number, **row))
    ideal = graph.nodes[graph.prune(frame)].chars
    predicted = sum(row['output_chars'] for row in rows)
    return dict(frame_chars=size, ideal_output_chars=ideal, historical_output_chars=predicted,
                historical_minus_ideal=predicted-ideal, nodes=len(graph.nodes), trace=rows,
                max_ram_chars=max_ram_chars, max_chunk=max_chunk, overlap=overlap)
