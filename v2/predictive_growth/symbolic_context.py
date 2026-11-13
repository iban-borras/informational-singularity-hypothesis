"""B6y: one compressed structural DAG with shared exact-cardinality AND bits.

No constructor, assignment enumeration, source access or future schedule here.
Summaries describe structure and boundary conjunctions, never invented one counts.
"""
from dataclasses import dataclass, asdict
import hashlib
import json

from .relational_state import conjunction

MAGIC = b'HSISYM01'
EMPTY, OPEN, CLOSE, RUN, EXPR, CONCAT = range(6)
MAX_BYTES, MAX_NODES, MAX_HEIGHT = 262144, 100000, 256
MAX_BLOCKS, MAX_CHUNKS, MAX_VARIABLES = 128, 4096, 64


def require(ok, message):
    if not ok:
        raise ValueError('B6y: '+message)


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def integer(n):
    return type(n) is int and 0 <= n < 2**63


@dataclass(frozen=True)
class Summary:
    chars: int = 0
    bits: int = 0
    delta: int = 0
    low: int = 0
    high: int = 0
    head: int = 0
    tail: int = 0
    first: str = ''
    last: str = ''
    head_value: object = 1
    tail_value: object = 1


class Graph:
    def __init__(self, blocks=()):
        require(type(blocks) in (list, tuple) and len(blocks) <= 8, 'constraint blocks')
        require(all(type(b) in (list, tuple) and len(b) == 2 and
                    all(integer(n) for n in b) and 0 < b[1] < b[0] <= MAX_VARIABLES
                    for b in blocks), 'mixed exact-cardinality block')
        require(sum(b[0] for b in blocks) <= MAX_VARIABLES, 'logical variable ceiling')
        self.blocks = tuple(tuple(b) for b in blocks)
        self.nodes, self.summaries, self.heights, self.intern = [], [], [], {}
        self.slices, self.pruned, self.depths = {}, {}, {}
        self.root = self.add(EMPTY)

    def expression(self, ranges):
        require(type(ranges) in (tuple, list) and len(ranges) <= 2*MAX_VARIABLES, 'AND ranges')
        for r in ranges:
            require(type(r) in (tuple, list) and len(r) == 3 and all(integer(n) for n in r), 'range schema')
            b, a, z = r
            require(b < len(self.blocks) and 0 <= a < z <= self.blocks[b][0], 'range outside block')
        token = conjunction(ranges, self.blocks)
        return token[1] if token[0] == 'k' else tuple(tuple(r) for r in token[1])

    def both(self, a, b):
        if a == 0 or b == 0:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        return self.expression(a+b)

    def add(self, tag, data=None):
        height = 1
        if tag == EXPR:
            data = self.expression(data)
            if type(data) is int:
                return self.add(RUN, (data, 1))
        if tag == RUN:
            require(type(data) in (tuple, list) and len(data) == 2 and
                    all(integer(n) for n in data) and data[0] <= 1 and data[1] > 0, 'known run')
            data = tuple(data)
        if tag == CONCAT:
            require(type(data) in (tuple, list) and len(data) == 2 and
                    all(type(i) is int and 0 <= i < len(self.nodes) for i in data), 'child references')
            data = tuple(data)
            a, b = (self.summaries[i] for i in data)
            require(a.chars > 0 and b.chars > 0, 'empty concat child')
            height = 1+max(self.heights[i] for i in data)
            require(height <= MAX_HEIGHT and a.chars+b.chars < 2**63, 'structural size/height ceiling')
            s = Summary(a.chars+b.chars, a.bits+b.bits, a.delta+b.delta,
                        min(a.low, a.delta+b.low), max(a.high, a.delta+b.high),
                        a.head if a.first else a.chars+b.head,
                        b.tail if b.last else a.tail+b.chars, a.first or b.first, b.last or a.last,
                        a.head_value if a.first else self.both(a.head_value, b.head_value),
                        b.tail_value if b.last else self.both(a.tail_value, b.tail_value))
        elif tag == EMPTY:
            require(data is None, 'empty node data')
            s = Summary()
        elif tag in (OPEN, CLOSE):
            require(data is None, 'bracket data')
            c, d = ('(', 1) if tag == OPEN else (')', -1)
            s = Summary(1, 0, d, min(d, 0), max(d, 0), first=c, last=c)
        elif tag in (RUN, EXPR):
            value, n = data if tag == RUN else (data, 1)
            s = Summary(n, n, head=n, tail=n, head_value=value, tail_value=value)
        else:
            raise ValueError('B6y: unknown node tag')
        key = tag, data
        if key not in self.intern:
            require(len(self.nodes) < MAX_NODES, 'temporary node ceiling')
            self.intern[key] = len(self.nodes)
            self.nodes.append(key)
            self.summaries.append(s)
            self.heights.append(height)
        return self.intern[key]

    def bit(self, expression):
        return self.add(RUN, (expression, 1)) if type(expression) is int else self.add(EXPR, expression)

    def cat(self, a, b):
        return b if not self.summaries[a].chars else a if not self.summaries[b].chars else self.add(CONCAT, (a, b))

    def join(self, parts):
        parts = [p for p in parts if self.summaries[p].chars]
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def order(self, root=None):
        root = self.root if root is None else root
        seen, result, stack = set(), [], [(root, False)]
        while stack:
            i, returning = stack.pop()
            if returning:
                result.append(i)
            elif i not in seen:
                seen.add(i)
                stack.append((i, True))
                if self.nodes[i][0] == CONCAT:
                    a, b = self.nodes[i][1]
                    stack.extend(((b, False), (a, False)))
        return result

    def encode(self, root=None):
        order = self.order(root)
        ids = {old:new for new, old in enumerate(order)}
        nodes = []
        for i in order:
            tag, value = self.nodes[i]
            nodes.append([tag, [ids[c] for c in value] if tag == CONCAT else value])
        payload = MAGIC+wire(dict(blocks=self.blocks, nodes=nodes))
        require(len(payload) <= MAX_BYTES, 'state byte ceiling')
        return payload

    def sub(self, root, start, stop):
        size = self.summaries[root].chars
        require(integer(start) and integer(stop) and 0 <= start <= stop <= size, 'slice domain')
        if start == stop:
            return 0
        if start == 0 and stop == size:
            return root
        key = root, start, stop
        if key not in self.slices:
            tag, value = self.nodes[root]
            if tag == RUN:
                out = self.add(RUN, (value[0], stop-start))
            else:
                require(tag == CONCAT, 'partial atomic slice')
                a, b = value
                cut = self.summaries[a].chars
                if stop <= cut:
                    out = self.sub(a, start, stop)
                elif start >= cut:
                    out = self.sub(b, start-cut, stop-cut)
                else:
                    out = self.cat(self.sub(a, start, cut), self.sub(b, 0, stop-cut))
            self.slices[key] = out
        return self.slices[key]

    def prune(self, root):
        if root not in self.pruned:
            tag, value = self.nodes[root]
            out = root
            if tag == CONCAT:
                left, right = value
                a, b = self.prune(left), self.prune(right)
                x, y = self.summaries[left], self.summaries[right]
                # Simultaneous eligibility is determined by INPUT boundaries.
                if x.last == '(' and y.first == ')' and x.tail+y.head > 0:
                    expression = self.both(x.tail_value, y.head_value)
                    a = self.sub(a, 0, self.summaries[a].chars-x.tail-1)
                    b = self.sub(b, y.head+1, self.summaries[b].chars)
                    out = self.join([a, self.bit(expression), b])
                else:
                    out = self.cat(a, b)
            self.pruned[root] = out
        return self.pruned[root]

    def last_depth(self, root, target=0):
        key = root, target
        if key not in self.depths:
            s = self.summaries[root]
            if not s.low <= target <= s.high:
                out = None
            elif s.delta == target:
                out = s.chars
            elif s.chars <= 1:
                out = 0 if target == 0 else None
            else:
                require(self.nodes[root][0] == CONCAT, 'depth lookup atom')
                a, b = self.nodes[root][1]
                x = self.summaries[a]
                found = self.last_depth(b, target-x.delta)
                out = x.chars+found if found is not None else self.last_depth(a, target)
            self.depths[key] = out
        return self.depths[key]


def decode(payload):
    require(type(payload) is bytes and len(payload) <= MAX_BYTES and payload[:8] == MAGIC, 'state bytes/header')
    value = json.loads(payload[8:])
    require(type(value) is dict and set(value) == {'blocks', 'nodes'}, 'state fields')
    nodes = value['nodes']
    require(type(nodes) is list and 1 <= len(nodes) <= MAX_NODES, 'node records')
    g, ids = Graph(value['blocks']), []
    for i, record in enumerate(nodes):
        require(type(record) is list and len(record) == 2 and type(record[0]) is int, 'node schema')
        tag, data = record
        if tag == CONCAT:
            require(type(data) is list and len(data) == 2 and
                    all(type(c) is int and 0 <= c < i for c in data), 'forward child reference')
            data = tuple(ids[c] for c in data)
        ids.append(g.add(tag, data))
    g.root = ids[-1]
    require(g.encode() == payload, 'noncanonical, duplicated or unreachable records')
    return g


def update(envelope, guard=lambda: None):
    require(type(envelope) is dict and set(envelope) == {'state', 'geometry'}, 'context fields')
    geometry = envelope['geometry']
    require(type(geometry) is list and len(geometry) == 3 and
            all(integer(n) and n > 0 for n in geometry), 'geometry')
    outer, inner, overlap = geometry
    require(overlap < inner, 'overlap smaller than inner')
    require(type(envelope['state']) is str and len(envelope['state']) <= 2*MAX_BYTES, 'hex state size')
    payload = bytes.fromhex(envelope['state'])
    require(payload.hex() == envelope['state'], 'canonical state hex')
    guard()
    g = decode(payload)
    initial_nodes = len(g.order())
    size, pos, parts, blocks, schedule, offset = g.summaries[g.root].chars, 0, [], [], [], 0
    while pos < size:
        guard()
        require(len(blocks) < MAX_BLOCKS, 'outer block ceiling')
        end = min(pos+outer, size)
        block = g.sub(g.root, pos, end)
        last = g.last_depth(block) if end-pos == outer else None
        cut = (last or end-pos) if end-pos == outer else end-pos
        block = g.sub(block, 0, cut)
        local, chunks, before = 0, [], offset
        while local < cut:
            guard()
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
                           output_chars=offset-before, regex_chunks=len(chunks)))
        pos += cut
    root = g.join(parts)
    following = g.encode(root)
    result = dict(state=following.hex(), geometry=geometry[:])
    guard()
    return dict(context=result, input_sha256=digest(wire(envelope)), output_sha256=digest(wire(result)),
                input_payload_sha256=digest(payload), output_payload_sha256=digest(following),
                input_state_bytes=len(payload), output_state_bytes=len(following),
                input_envelope_bytes=len(wire(envelope)), output_envelope_bytes=len(wire(result)),
                input_nodes=initial_nodes, output_nodes=len(g.order(root)), temporary_nodes=len(g.nodes),
                constraint_blocks=len(g.blocks), logical_variables=sum(b[0] for b in g.blocks),
                summary=json.loads(wire(asdict(g.summaries[root]))), blocks=blocks, schedule=schedule)
