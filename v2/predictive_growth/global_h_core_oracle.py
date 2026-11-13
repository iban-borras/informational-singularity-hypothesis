"""Independent replay using range covers and arithmetic inner-window indices."""
from .grammar_modules_oracle import Navigation
from .module_mobility_oracle import require


def embed(source, terminal):
    """Append four literals/concats; input records are retained unchanged."""
    from copy import copy
    if terminal is None:
        return source
    require(terminal in (0, 1), 'terminal bit')
    out = copy(source)
    out.nodes, out.sums = list(source.nodes), list(source.sums)
    def add(tag, value, counts):
        out.nodes.append((tag, value)); out.sums.append(counts)
        return len(out.nodes)-1
    def cat(a, b):
        return add(5, (a, b), tuple(x+y for x, y in zip(out.sums[a], out.sums[b])))
    left = add(1, None, (1, 0, 0))
    bit = add(3, (1, terminal), (1, 1, terminal))
    right = add(2, None, (1, 0, 0))
    one = add(3, (1, 1), (1, 1, 1))
    out.root = cat(cat(cat(cat(left, source.root), bit), right), one)
    return out


def verify(source, certificate, actual, ideal, start, geometry, guard=lambda: None):
    require(source.exact, 'lossy input')
    require(len(actual) == len(ideal) > 2 and actual[0] == ideal[0] == '('
            and actual[-1] == ideal[-1] == ')' and set(actual[1:-1]+ideal[1:-1]) <= {'0','1'}, 'leaf pair')
    require('0' in actual and '0' in ideal, 'AND zero witnesses')
    size = source.sums[source.root][0]
    require(0 <= start < start+len(actual) <= size, 'leaf bounds')
    require(''.join(source.char(i) for i in range(start, start+len(actual))) == actual, 'core source')
    points = [start+i for i, (a,b) in enumerate(zip(actual, ideal)) if a != b]
    require(bool(points), 'nonempty difference set')
    nav = Navigation(source, guard)
    outer, inner, overlap = geometry
    require(outer > 0 and 0 < overlap < inner, 'geometry')
    pos, blocks, chunks = 0, [], []
    while pos <= max(points):
        guard()
        require(len(blocks) < 1024, 'outer replay ceiling')
        end = min(pos+outer, size)
        full = end-pos == outer
        hit = nav.find(pos, end, nav.prefix(pos)[0], reverse=True) if full else None
        last = hit-pos if full else None
        stop = hit if full and hit > pos else end
        blocks.append(dict(start=pos, read_stop=end, process_stop=stop,
                           last_local_zero=last, full_read=full))
        # Chunk starts are j*(M-O); the first chunk reaching the block end is last.
        length, stride = stop-pos, inner-overlap
        final = max(0, (length-inner+stride-1)//stride)
        candidates = set()
        for p in points:
            if pos <= p < stop:
                d = p-pos
                lo = max(0, (d-inner)//stride+1)
                hi = min(final, d//stride)
                require(hi-lo < 64, 'affected replay ceiling')
                candidates.update(range(lo, hi+1))
        for j in sorted(candidates):
            a, b = pos+j*stride, min(pos+j*stride+inner, stop)
            chunks.append(dict(block=len(blocks)-1, ordinal=j, start=a, stop=b,
                differences=[p for p in points if a <= p < b],
                contains_leaf=a <= start and start+len(actual) <= b))
        pos = stop
    same = all(c['contains_leaf'] for c in chunks)
    expected = dict(schema='b6r-directed-certificate-v1', geometry=list(geometry), origin=0,
        input_chars=size, core_chars=[start,start+len(actual)], differences=points,
        blocks=blocks, affected_chunks=chunks, leaf_and=0,
        zero_witnesses=[start+actual.index('0'), start+ideal.index('0')],
        reduction_support_chars=[start+1,start+len(actual)-1],
        outcome='erased-certified' if same else 'unresolved-partial-image',
        whole_output_equal=same, future_pure_H_equal=same,
        whole_output_materialized=False, accumulation_equality_claim=False)
    require(certificate == expected, 'certificate replay differs')
    require({p for c in chunks for p in c['differences']} == set(points), 'coverage')
    return dict(status='verified', blocks=len(blocks), affected_chunks=len(chunks),
                navigation_steps=nav.steps, outcome=expected['outcome'])
