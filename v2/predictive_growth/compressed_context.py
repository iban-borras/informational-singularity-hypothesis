"""B6x exact compressed context update; receives no source or future schedule."""
from dataclasses import asdict
import hashlib
import json

from . import operation_state_graph as graph

MAX_BYTES = 262144
MAX_NODES = 100000
MAX_BLOCKS = 128
MAX_CHUNKS = 4096


def require(ok, message):
    if not ok:
        raise ValueError('B6x: '+message)


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def update(envelope, guard=lambda: None):
    require(type(envelope) is dict and set(envelope) == {'state', 'geometry'}, 'context fields')
    geometry = envelope['geometry']
    require(type(geometry) is list and len(geometry) == 3 and
            all(type(n) is int and 0 < n < 2**63 for n in geometry), 'geometry')
    outer, inner, overlap = geometry
    require(overlap < inner, 'overlap must be smaller than inner window')
    require(type(envelope['state']) is str and len(envelope['state']) <= 2*MAX_BYTES, 'state hex size')
    payload = bytes.fromhex(envelope['state'])
    require(payload.hex() == envelope['state'], 'canonical state hex')
    g = graph.decode(payload, MAX_BYTES)
    for i in g.order():
        tag, value = g.nodes[i]
        require(tag != graph.OPAQUE and (tag != graph.RUN or value[1] in (0, value[0])),
                'this context check requires exact known content')

    def check():
        guard()
        require(len(g.nodes) <= MAX_NODES, 'temporary node ceiling')

    # Same operations as Graph.hybrid, with explicit diagnostic schedule outputs.
    size, pos, parts, blocks, schedule, offset = g.summaries[g.root].chars, 0, [], [], [], 0
    initial_nodes = len(g.order())
    while pos < size:
        check()
        require(len(blocks) < MAX_BLOCKS, 'outer block ceiling')
        end = min(pos+outer, size)
        block = g.sub(g.root, pos, end)
        last = g.last_depth(block) if end-pos == outer else None
        cut = (last or end-pos) if end-pos == outer else end-pos
        block = g.sub(block, 0, cut)
        local, chunks, block_start = 0, [], offset
        while local < cut:
            check()
            require(len(schedule) < MAX_CHUNKS, 'inner chunk ceiling')
            stop = min(local+inner, cut)
            out = g.prune(g.sub(block, local, stop))
            post = g.summaries[out].chars
            drop = overlap if local and post > overlap else 0
            if drop:
                out = g.sub(out, drop, post)
            chunks.append(out)
            schedule.append([pos, end, pos+cut, pos+local, pos+stop, drop, offset, offset+post-drop])
            offset += post-drop
            local = stop-overlap if stop < cut else stop
        parts.append(g.join(chunks))
        blocks.append(dict(input_start=pos, read_stop=end, process_stop=pos+cut,
                           last_local_zero=last, full_read=end-pos == outer,
                           output_chars=offset-block_start, regex_chunks=len(chunks)))
        pos += cut
    root = g.join(parts)
    check()
    following = g.encode(MAX_BYTES, root)
    result = dict(state=following.hex(), geometry=geometry[:])
    return dict(context=result, input_sha256=digest(wire(envelope)), output_sha256=digest(wire(result)),
                input_payload_sha256=digest(payload), output_payload_sha256=digest(following),
                input_state_bytes=len(payload), output_state_bytes=len(following),
                input_envelope_bytes=len(wire(envelope)), output_envelope_bytes=len(wire(result)),
                input_nodes=initial_nodes, output_nodes=len(g.order(root)), temporary_nodes=len(g.nodes),
                summary=asdict(g.summaries[root]), blocks=blocks, schedule=schedule)
