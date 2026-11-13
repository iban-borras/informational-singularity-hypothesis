"""Causal-class lift of the audited Rope, not a full occurrence genealogy.

Equal content made by different source classes can have different colored IDs.
Equal transformed bits still share templates: this certifies class mass, not
individual event IDs or absolute B23 coordinates for copied fragments.
"""
from dataclasses import dataclass


@dataclass(slots=True)
class ColoredNode:
    content: int
    left: int
    right: int
    kind: str
    origin: str
    copied: int
    transformed: int
    literal: int
    copied_ones: int
    transformed_ones: int
    literal_ones: int


class ColoredRope:
    def __init__(self, rope, max_nodes=3_000_000):
        self.rope = rope
        self.max_nodes = max_nodes
        self.nodes = [ColoredNode(rope.empty, 0, 0, 'empty', '', 0, 0, 0, 0, 0, 0)]
        self.intern = {}
        self.slices = {}
        self.pruned = {}

    def _new(self, content, left=0, right=0, kind='', origin=''):
        if not content:
            return 0
        key = content, left, right, kind, origin
        prior = self.intern.get(key)
        if prior is not None:
            return prior
        if len(self.nodes) >= self.max_nodes:
            raise RuntimeError('Colored provenance node ceiling reached')
        if len(self.nodes) % 1000 == 0:
            self.rope.guard()
        source = self.rope.nodes[content]
        if left or right:
            a, b = self.nodes[left], self.nodes[right]
            values = tuple(getattr(a, field) + getattr(b, field)
                           for field in ('copied', 'transformed', 'literal', 'copied_ones',
                                         'transformed_ones', 'literal_ones'))
        elif source.bits:
            values = (int(kind == 'source'), int(kind == 'collapse'), int(kind == 'literal'),
                      source.ones if kind == 'source' else 0,
                      source.ones if kind == 'collapse' else 0,
                      source.ones if kind == 'literal' else 0)
        else:
            values = (0, 0, 0, 0, 0, 0)
        if sum(values[:3]) != source.bits:
            raise AssertionError('Colored node mass differs from content bits')
        if sum(values[3:]) != source.ones:
            raise AssertionError('Colored one-count differs from content ones')
        index = len(self.nodes)
        self.nodes.append(ColoredNode(content, left, right, kind, origin, *values))
        self.intern[key] = index
        return index

    def source(self, content, origin):
        """Tag the reachable content DAG once; equal words under other origins stay distinct."""
        if not content:
            return 0
        reachable = set()
        stack = [content]
        while stack:
            index = stack.pop()
            if index in reachable or not index:
                continue
            reachable.add(index)
            node = self.rope.nodes[index]
            if node.chars > 1:
                stack.extend((node.left, node.right))
        mapping = {}
        for index in sorted(reachable):
            node = self.rope.nodes[index]
            if node.chars == 1:
                mapping[index] = self._new(index, kind='source', origin=origin)
            else:
                mapping[index] = self._new(index, mapping[node.left], mapping[node.right])
        return mapping[content]

    def literal(self, symbol, event):
        return self._new(self.rope.literals[symbol], kind='literal', origin=event)

    def cat(self, left, right):
        if not left:
            return right
        if not right:
            return left
        return self._new(self.rope.cat(self.nodes[left].content, self.nodes[right].content), left, right)

    def join(self, parts):
        parts = [part for part in parts if part]
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i + 1]) if i + 1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def sub(self, root, start, stop):
        content = self.nodes[root].content
        size = self.rope.nodes[content].chars
        if not 0 <= start <= stop <= size:
            raise ValueError('Colored structural substring outside content')
        if start == stop:
            return 0
        if start == 0 and stop == size:
            return root
        key = root, start, stop
        prior = self.slices.get(key)
        if prior is not None:
            return prior
        node = self.nodes[root]
        cut = self.rope.nodes[self.nodes[node.left].content].chars
        if stop <= cut:
            result = self.sub(node.left, start, stop)
        elif start >= cut:
            result = self.sub(node.right, start - cut, stop - cut)
        else:
            result = self.cat(self.sub(node.left, start, cut),
                              self.sub(node.right, 0, stop - cut))
        if self.nodes[result].content != self.rope.sub(content, start, stop):
            raise AssertionError('Colored slice content mismatch')
        self.slices[key] = result
        return result

    def prune(self, root):
        previous = self.pruned.get(root)
        if previous is not None:
            return previous
        node = self.nodes[root]
        content = self.rope.nodes[node.content]
        if content.chars <= 1:
            return root, False
        a, ca = self.prune(node.left)
        b, cb = self.prune(node.right)
        left = self.rope.nodes[self.nodes[node.left].content]
        right = self.rope.nodes[self.nodes[node.right].content]
        crossing = left.last == '(' and right.first == ')' and left.tail + right.head > 0
        if crossing:
            value = str(int(left.tail_ones + right.head_ones == left.tail + right.head))
            a = self.sub(a, 0, self.rope.nodes[self.nodes[a].content].chars - left.tail - 1)
            b = self.sub(b, right.head + 1, self.rope.nodes[self.nodes[b].content].chars)
            collapsed = self._new(self.rope.literals[value], kind='collapse')
            result = self.join((a, collapsed, b))
        else:
            result = self.cat(a, b)
        expected, expected_changed = self.rope.prune(node.content)
        if self.nodes[result].content != expected or bool(ca or cb or crossing) != expected_changed:
            raise AssertionError('Colored pruning differs from audited content oracle')
        self.pruned[root] = result, expected_changed
        return self.pruned[root]

    def hybrid(self, root, ram_chars=30_000_000_000, max_chunk=500_000_000, overlap=10_000):
        if not 0 < overlap < max_chunk or ram_chars < 1:
            raise ValueError('Invalid historical geometry')
        size, pos, blocks = self.rope.nodes[self.nodes[root].content].chars, 0, []
        while pos < size:
            self.rope.guard()
            end = min(pos + ram_chars, size)
            data = self.sub(root, pos, end)
            cut = (self.rope.last_prefix_depth(self.nodes[data].content)
                   if end - pos == ram_chars else end - pos)
            cut = cut or end - pos
            part = self.sub(data, 0, cut)
            part_size = self.rope.nodes[self.nodes[part].content].chars
            inner, local = [], 0
            while local < part_size:
                chunk_end = min(local + max_chunk, part_size)
                output, _ = self.prune(self.sub(part, local, chunk_end))
                output_size = self.rope.nodes[self.nodes[output].content].chars
                if local > 0 and output_size > overlap:
                    output = self.sub(output, overlap, output_size)
                inner.append(output)
                local = chunk_end - overlap if chunk_end < part_size else chunk_end
            blocks.append(self.join(inner))
            pos += cut
        return self.join(blocks)

    def count_range(self, root, start, stop):
        width = self.rope.nodes[self.nodes[root].content].bits
        if not 0 <= start <= stop <= width:
            raise ValueError('Colored bit interval outside support')
        fields = ('copied', 'transformed', 'literal', 'copied_ones',
                  'transformed_ones', 'literal_ones')
        counts = dict.fromkeys(fields, 0)
        stack = [(root, start, stop)]
        while stack:
            index, lo, hi = stack.pop()
            if lo == hi:
                continue
            node = self.nodes[index]
            node_width = self.rope.nodes[node.content].bits
            if lo == 0 and hi == node_width:
                for field in fields:
                    counts[field] += getattr(node, field)
                continue
            if node.left or node.right:
                left_width = self.rope.nodes[self.nodes[node.left].content].bits
                if hi > left_width:
                    stack.append((node.right, max(0, lo - left_width), hi - left_width))
                if lo < left_width:
                    stack.append((node.left, lo, min(hi, left_width)))
            else:
                raise AssertionError('Partial query on unsplit colored leaf')
        if counts['copied'] + counts['transformed'] + counts['literal'] != stop - start:
            raise AssertionError('Colored query did not partition requested support')
        if sum(counts[name] for name in ('copied_ones', 'transformed_ones', 'literal_ones')) != (
            self.rope.prefix_ones(self.nodes[root].content, stop)
            - self.rope.prefix_ones(self.nodes[root].content, start)
        ):
            raise AssertionError('Colored one-count differs from audited content oracle')
        return counts
