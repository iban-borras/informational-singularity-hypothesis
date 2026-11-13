"""Directed sufficient certificate for erasure of one leaf under global H."""
from . import operation_state_graph as graph
from .historical_bridge_certificate import model_text, require, differences, Limit


def embedding(g, root, terminal=None):
    if terminal is None:
        return root, 0
    require(terminal in (0, 1), 'Invalid terminal bit')
    return g.join([g.add(graph.OPEN), root, g.add(graph.RUN, (1, terminal)),
                   g.add(graph.CLOSE), g.add(graph.RUN, (1, 1))]), 1


def certify(g, root, start, actual, ideal, geometry, guard=lambda: None):
    outer, inner, overlap = geometry
    require(outer > 0 and 0 < overlap < inner, 'Invalid H geometry')
    require(len(actual) <= 65536 and len(actual) > 2 and actual[0] == '('
            and actual[-1] == ')' and set(actual[1:-1]) <= set('01'), 'Not a bounded leaf')
    delta = differences(actual, ideal)
    require(bool(delta), 'Pair has no difference')
    require(int('0' not in actual) == int('0' not in ideal), 'Leaf AND differs')
    stop = start+len(actual)
    require(model_text(g, g.sub(root, start, stop)) == actual, 'Source core binding differs')
    points = [start+d['offset_char'] for d in delta]
    size, pos, blocks, affected = g.summaries[root].chars, 0, [], []
    # Follow the actual outer dispatch from global origin, stopping only after D.
    while pos <= points[-1]:
        guard()
        if len(blocks) >= 1024:
            raise Limit('outer-block-ceiling')
        end = min(pos+outer, size)
        read = g.sub(root, pos, end)
        last = g.last_depth(read) if end-pos == outer else None
        cut = (last or end-pos) if end-pos == outer else end-pos
        require(cut > 0, 'Nonadvancing outer block')
        blocks.append(dict(start=pos, read_stop=end, process_stop=pos+cut,
                           last_local_zero=last, full_read=end-pos == outer))
        local, ordinal = 0, 0
        while local < cut:
            guard()
            if ordinal >= 1_000_000:
                raise Limit('inner-chunk-ceiling')
            chunk_stop = min(local+inner, cut)
            a, b = pos+local, pos+chunk_stop
            hits = [d for d in points if a <= d < b]
            if hits:
                if len(affected) >= 64:
                    raise Limit('affected-chunk-ceiling')
                affected.append(dict(block=len(blocks)-1, ordinal=ordinal,
                    start=a, stop=b, differences=hits, contains_leaf=a <= start and stop <= b))
            local = chunk_stop-overlap if chunk_stop < cut else chunk_stop
            ordinal += 1
        pos += cut
    require(set(points) == {d for r in affected for d in r['differences']}, 'Incomplete D coverage')
    erased = all(r['contains_leaf'] for r in affected)
    return dict(schema='b6r-directed-certificate-v1', geometry=list(geometry), origin=0,
        input_chars=size, core_chars=[start, stop], differences=points, blocks=blocks,
        affected_chunks=affected, leaf_and=int('0' not in actual),
        zero_witnesses=[start+actual.index('0'), start+ideal.index('0')],
        reduction_support_chars=[start+1, stop-1],
        outcome='erased-certified' if erased else 'unresolved-partial-image',
        whole_output_equal=erased, future_pure_H_equal=erased,
        whole_output_materialized=False, accumulation_equality_claim=False)
