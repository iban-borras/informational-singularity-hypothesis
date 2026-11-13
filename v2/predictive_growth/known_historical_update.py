"""B6ac explicit resource configuration and known-word equality certificate."""
from contextlib import contextmanager

from . import symbolic_context as sym

STATE_BYTES = 4 << 20
NODES = 500000
WIRE_BYTES = 16 << 20
BUDGET = dict(state_bytes=STATE_BYTES, temporary_nodes=NODES, height=256,
              outer_blocks=128, inner_chunks=4096, wire_bytes=WIRE_BYTES,
              worker_seconds=30, stage_seconds=180, aggregate_rss_bytes=512 << 20)


@contextmanager
def configured(engine=sym):
    previous = engine.MAX_BYTES, engine.MAX_NODES
    sym.require(previous == (262144, 100000), 'B6ac unexpected engine defaults')
    engine.MAX_BYTES, engine.MAX_NODES = STATE_BYTES, NODES
    try:
        yield
    finally:
        engine.MAX_BYTES, engine.MAX_NODES = previous


def resource_error(exc):
    return isinstance(exc, (ValueError, RuntimeError, TimeoutError)) and any(
        term in str(exc) for term in ('ceiling', 'output-byte-budget-exceeded'))


def compare_known(symbolic_payload, reference_payload, guard=lambda: None):
    """Shared exact constructor IDs give a sufficient full-word equality proof."""
    from . import operation_state_graph as old
    with configured():
        left = sym.decode(symbolic_payload)
    sym.require(not left.blocks, 'B6ac comparison requires known content')
    right = old.decode(reference_payload, STATE_BYTES)
    keys, intern, counts, homogeneous = [], {}, [], []

    def put(key, count, bit):
        if key not in intern:
            sym.require(len(keys) < NODES, 'B6ac equality certificate ceiling')
            intern[key] = len(keys)
            keys.append(key)
            counts.append(count)
            homogeneous.append(bit)
        return intern[key]

    def canonical(g, symbolic):
        images = {}
        for index, i in enumerate(g.order()):
            if index % 512 == 0:
                guard()
            tag, data = g.nodes[i]
            if tag == 0:
                key, count, bit = ('empty',), (0,0,0), None
            elif tag in (1,2):
                key, count, bit = ('bracket',tag), (1,0,0), None
            elif tag == 3:
                if symbolic:
                    bit, n = data
                else:
                    n, ones = data
                    sym.require(ones in (0,n), 'B6ac mixed reference RUN')
                    bit = int(ones == n)
                key, count = ('run',bit,n), (n,n,bit*n)
            elif tag == 5:
                a,b = (images[c] for c in data)
                count = tuple(x+y for x,y in zip(counts[a],counts[b]))
                bit = homogeneous[a] if homogeneous[a] == homogeneous[b] else None
                if bit is not None:
                    key = ('run',bit,count[0])
                else:
                    key = ('concat',a,b)
            else:
                raise ValueError('B6ac comparison encountered unknown/opaque content')
            images[i] = put(key,count,bit)
        return images[g.root]

    a, b = canonical(left, True), canonical(right, False)
    guard()
    return dict(status='verified' if a == b else 'unresolved-normal-form-difference',
                entire_word_equal=a == b, symbolic_root_id=a, reference_root_id=b,
                certificate_keys=len(keys), symbolic_counts=list(counts[a]), reference_counts=list(counts[b]),
                method='exact joint constructor interning with homogeneous-run normalization',
                general_associative_word_solver=False)
