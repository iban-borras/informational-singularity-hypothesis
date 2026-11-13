"""Exact historical string operations on shared blocks, including broken syntax."""
from dataclasses import dataclass
import time


@dataclass(frozen=True, slots=True)
class Node:
    left: int
    right: int
    symbol: str
    chars: int
    bits: int
    ones: int
    delta: int
    low: int
    high: int
    head: int
    head_ones: int
    first: str
    tail: int
    tail_ones: int
    last: str


class Rope:
    def __init__(self, max_nodes=1_000_000, max_seconds=120, rss_limit=2*1024**3):
        import psutil
        self.process = psutil.Process()
        self.started = time.monotonic()
        self.max_seconds = max_seconds
        self.max_nodes = max_nodes
        self.rss_limit = rss_limit
        self.peak_rss = 0
        self.nodes = [Node(0, 0, '', 0, 0, 0, 0, 0, 0, 0, 0, '', 0, 0, '')]
        self.joins, self.slices, self.pruned = {}, {}, {}
        self.empty = 0
        self.literals = {}
        for c in '01()':
            bits, ones = int(c in '01'), int(c == '1')
            delta = int(c == '(')-int(c == ')')
            paren = c if c in '()' else ''
            self.literals[c] = len(self.nodes)
            self.nodes.append(Node(0, 0, c, 1, bits, ones, delta, min(0, delta), max(0, delta),
                                   bits, ones, paren, bits, ones, paren))

    def guard(self):
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        if len(self.nodes) > self.max_nodes or rss > self.rss_limit:
            raise RuntimeError('Compact diagnostic resource ceiling reached; do not expand snapshots')
        if time.monotonic()-self.started > self.max_seconds:
            raise RuntimeError('Compact diagnostic time ceiling reached')

    def cat(self, left, right):
        if not left:
            return right
        if not right:
            return left
        key = left, right
        if key in self.joins:
            return self.joins[key]
        if len(self.nodes) % 1000 == 0:
            self.guard()
        a, b = self.nodes[left], self.nodes[right]
        node = Node(left, right, '', a.chars+b.chars, a.bits+b.bits, a.ones+b.ones,
                    a.delta+b.delta, min(a.low, a.delta+b.low), max(a.high, a.delta+b.high),
                    a.head if a.first else a.chars+b.head,
                    a.head_ones if a.first else a.ones+b.head_ones, a.first or b.first,
                    b.tail if b.last else a.tail+b.chars,
                    b.tail_ones if b.last else a.tail_ones+b.ones, b.last or a.last)
        result = len(self.nodes)
        self.nodes.append(node)
        self.joins[key] = result
        return result

    def join(self, parts):
        parts = [p for p in parts if p]
        if not parts:
            return self.empty
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0]

    def text(self, text):
        return self.join([self.literals[c] for c in text])

    def sub(self, root, start, stop):
        n = self.nodes[root]
        if not 0 <= start <= stop <= n.chars:
            raise ValueError('Substring outside structural domain')
        if start == stop:
            return self.empty
        if start == 0 and stop == n.chars:
            return root
        key = root, start, stop
        if key in self.slices:
            return self.slices[key]
        cut = self.nodes[n.left].chars
        if stop <= cut:
            result = self.sub(n.left, start, stop)
        elif start >= cut:
            result = self.sub(n.right, start-cut, stop-cut)
        else:
            result = self.cat(self.sub(n.left, start, cut), self.sub(n.right, 0, stop-cut))
        self.slices[key] = result
        return result

    def prune(self, root):
        """One simultaneous regex pass; boundary tests use INPUT summaries."""
        if root in self.pruned:
            return self.pruned[root]
        n = self.nodes[root]
        if n.chars <= 1:
            return root, False
        a, ca = self.prune(n.left)
        b, cb = self.prune(n.right)
        left, right = self.nodes[n.left], self.nodes[n.right]
        crossing = left.last == '(' and right.first == ')' and left.tail+right.head > 0
        if crossing:
            value = int(left.tail_ones+right.head_ones == left.tail+right.head)
            a = self.sub(a, 0, self.nodes[a].chars-left.tail-1)
            b = self.sub(b, right.head+1, self.nodes[b].chars)
            result = self.join([a, self.literals[str(value)], b])
        else:
            result = self.cat(a, b)
        answer = result, bool(ca or cb or crossing)
        self.pruned[root] = answer
        return answer

    def last_prefix_depth(self, root, target=0):
        """Last prefix (empty allowed) with specified signed parenthesis depth."""
        n = self.nodes[root]
        if not n.low <= target <= n.high:
            return None
        if n.delta == target:
            return n.chars
        if n.chars <= 1:
            return 0 if target == 0 else None
        left = self.nodes[n.left]
        suffix = self.last_prefix_depth(n.right, target-left.delta)
        if suffix is not None:
            return left.chars+suffix
        return self.last_prefix_depth(n.left, target)

    def expand(self, root, limit=200_000):
        n = self.nodes[root]
        if n.chars > limit:
            raise ValueError('Only bounded synthetic expansions and previews are permitted')
        if n.chars <= 1:
            return n.symbol
        return self.expand(n.left, limit)+self.expand(n.right, limit)

    def prefix_ones(self, root, stop):
        node = self.nodes[root]
        if not 0 <= stop <= node.bits:
            raise ValueError('Observable prefix outside domain')
        if stop == 0:
            return 0
        if stop == node.bits:
            return node.ones
        left = self.nodes[node.left]
        if stop <= left.bits:
            return self.prefix_ones(node.left, stop)
        return left.ones+self.prefix_ones(node.right, stop-left.bits)

    def counts(self, root, start, stop, k=4096):
        if not 0 <= start < stop <= self.nodes[root].bits or not 1 <= k <= stop-start:
            raise ValueError('Invalid profile domain')
        edges = [start+j*(stop-start)//k for j in range(k+1)]
        cumulative = [self.prefix_ones(root, x) for x in edges]
        return [b-a for a, b in zip(cumulative, cumulative[1:])]

    def import_blocks(self, graph, root):
        memo = {}
        def visit(index):
            if index in memo:
                return memo[index]
            node = graph.nodes[index]
            if node.kind in '01':
                result = self.literals[node.kind]
            elif node.kind == 'wrap':
                result = self.join([self.literals['('], visit(node.children[0]), self.literals[')']])
            else:
                result = self.join([visit(c) for c in node.children])
            memo[index] = result
            return result
        return visit(root)


def legacy_regex(rope, root, max_chunk=500_000_000, overlap=10_000):
    size = rope.nodes[root].chars
    if not 0 < overlap < max_chunk:
        raise ValueError('Chunk must exceed overlap')
    if size <= max_chunk:
        output, changed = rope.prune(root)
        return output, changed, 1
    parts, pos, changed = [], 0, False
    while pos < size:
        rope.guard()
        end = min(pos+max_chunk, size)
        output, found = rope.prune(rope.sub(root, pos, end))
        changed = changed or found
        if pos > 0 and rope.nodes[output].chars > overlap:
            output = rope.sub(output, overlap, rope.nodes[output].chars)
        parts.append(output)
        pos = end-overlap if end < size else end
    return rope.join(parts), changed, len(parts)


def legacy_hybrid_pass(rope, root, ram_chars=30_000_000_000, max_chunk=500_000_000, overlap=10_000):
    if ram_chars < 1:
        raise ValueError('Positive outer block required')
    size, pos, changed = rope.nodes[root].chars, 0, False
    parts, records = [], []
    while pos < size:
        rope.guard()
        end = min(pos+ram_chars, size)
        data = rope.sub(root, pos, end)
        cut = rope.last_prefix_depth(data) if end-pos == ram_chars else end-pos
        cut = cut or end-pos
        part = rope.sub(data, 0, cut)
        output, found, chunks = legacy_regex(rope, part, max_chunk, overlap)
        parts.append(output)
        changed = changed or found
        records.append(dict(input_start=pos, read_stop=end, process_stop=pos+cut,
                            output_chars=rope.nodes[output].chars, regex_chunks=chunks))
        pos += cut
    return rope.join(parts), changed, records
