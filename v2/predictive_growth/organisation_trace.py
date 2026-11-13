"""Occurrence-aware, interval-lazy trace of the historical symbolic rope.

Content nodes remain owned by Rope. A TraceView records how an occurrence was
made, so hash-consing equal content cannot accidentally merge its ancestry.
"""
from dataclasses import dataclass


@dataclass(slots=True, eq=False)
class TraceView:
    uid: int
    content: int
    kind: str
    children: tuple = ()
    start: int = 0
    stop: int = 0
    origin: str = ''
    event: str = ''


class Trace:
    def __init__(self, rope, max_views=2_000_000):
        self.rope = rope
        self.max_views = max_views
        self.next_uid = 0
        self.decomposed = {}
        self.full_counts = {}
        self.sliced = {}
        self.pruned_views = {}
        self.visits = 0

    def _make(self, content, kind, children=(), start=0, stop=0, origin='', event=''):
        if self.next_uid >= self.max_views:
            raise RuntimeError('Trace view ceiling reached')
        if self.next_uid % 1000 == 0:
            self.rope.guard()
        self.next_uid += 1
        return TraceView(self.next_uid, content, kind, tuple(children), start, stop, origin, event)

    def source(self, content, origin):
        return self._make(content, 'source', origin=origin)

    def literal(self, symbol, event):
        return self._make(self.rope.literals[symbol], 'literal', event=event)

    def concat(self, views):
        views = tuple(v for v in views if self.rope.nodes[v.content].chars)
        if not views:
            return self._make(self.rope.empty, 'concat')
        if len(views) == 1:
            return views[0]
        return self._make(self.rope.join([v.content for v in views]), 'concat', views)

    def slice(self, view, start, stop, kind='slice'):
        n = self.rope.nodes[view.content]
        if not 0 <= start <= stop <= n.chars:
            raise ValueError('Structural slice outside trace view')
        if start == 0 and stop == n.chars:
            return view
        key = view.uid, start, stop, kind
        prior = self.sliced.get(key)
        if prior is not None:
            return prior
        result = self._make(self.rope.sub(view.content, start, stop), kind, (view,), start, stop)
        self.sliced[key] = result
        return result

    def prune(self, view):
        prior = self.pruned_views.get(view.uid)
        if prior is not None:
            return prior
        result, _ = self.rope.prune(view.content)
        answer = self._make(result, 'prune', (view,))
        self.pruned_views[view.uid] = answer
        return answer

    def _rank(self, content, chars):
        if not 0 <= chars <= self.rope.nodes[content].chars:
            raise ValueError('Structural rank outside content')
        bits = 0
        while chars:
            node = self.rope.nodes[content]
            if chars == node.chars:
                return bits + node.bits
            left = self.rope.nodes[node.left]
            if chars <= left.chars:
                content = node.left
            else:
                bits += left.bits
                chars -= left.chars
                content = node.right
        return bits

    def _prefix_ones(self, content, stop):
        if not 0 <= stop <= self.rope.nodes[content].bits:
            raise ValueError('Bit rank outside content')
        ones = 0
        while stop:
            node = self.rope.nodes[content]
            if stop == node.bits:
                return ones + node.ones
            left = self.rope.nodes[node.left]
            if stop <= left.bits:
                content = node.left
            else:
                ones += left.ones
                stop -= left.bits
                content = node.right
        return ones

    def _split_prune(self, view):
        previous = self.decomposed.get(view.uid)
        if previous is not None:
            return previous
        source = view.children[0]
        node = self.rope.nodes[source.content]
        if node.chars <= 1:
            self.decomposed[view.uid] = source
            return source
        left = self.rope.nodes[node.left]
        right = self.rope.nodes[node.right]
        a = self.prune(self.slice(source, 0, left.chars))
        b = self.prune(self.slice(source, left.chars, node.chars))
        crossing = left.last == '(' and right.first == ')' and left.tail + right.head > 0
        if crossing:
            value = str(int(left.tail_ones + right.head_ones == left.tail + right.head))
            a = self.slice(a, 0, self.rope.nodes[a.content].chars - left.tail - 1)
            b = self.slice(b, right.head + 1, self.rope.nodes[b.content].chars)
            support = self.concat((self.slice(source, left.chars - left.tail - 1, left.chars),
                                   self.slice(source, left.chars, left.chars + right.head + 1)))
            collapse = self._make(self.rope.literals[value], 'collapse', (support,),
                                  event=f'prune:{view.uid}')
            result = self.concat((a, collapse, b))
        else:
            result = self.concat((a, b))
        if result.content != view.content:
            raise AssertionError('Trace decomposition disagrees with audited Rope.prune')
        self.decomposed[view.uid] = result
        return result

    def query(self, view, start, stop, max_visits=100_000):
        """Return disjoint output spans; unresolved work is explicit, never guessed."""
        if not 0 <= start <= stop <= self.rope.nodes[view.content].bits:
            raise ValueError('Observable query outside trace view')
        self.visits = 0
        answer = []

        def emit(a, b, kind, origin='', source_start=None, event='', reason=''):
            if a < b:
                answer.append(dict(start=a, stop=b, kind=kind, origin=origin,
                                   source_start=source_start, event=event, reason=reason))

        def walk(current, lo, hi, offset):
            if lo == hi:
                return
            self.visits += 1
            if self.visits > max_visits:
                emit(offset + lo, offset + hi, 'unknown', reason='trace-visit-ceiling')
                return
            kind = current.kind
            if kind == 'source':
                emit(offset + lo, offset + hi, 'copied', current.origin, lo)
            elif kind == 'literal':
                emit(offset + lo, offset + hi, 'literal', event=current.event)
            elif kind == 'collapse':
                emit(offset + lo, offset + hi, 'transformed', event=current.event)
            elif kind == 'unknown':
                emit(offset + lo, offset + hi, 'unknown', reason=current.event)
            elif kind == 'concat':
                cursor = 0
                for child in current.children:
                    width = self.rope.nodes[child.content].bits
                    a, b = max(lo, cursor), min(hi, cursor + width)
                    if a < b:
                        walk(child, a - cursor, b - cursor, offset + cursor)
                    cursor += width
                    if cursor >= hi:
                        break
            elif kind in ('slice', 'trim'):
                child = current.children[0]
                shift = self._rank(child.content, current.start)
                walk(child, shift + lo, shift + hi, offset - shift)
            elif kind == 'prune':
                child = current.children[0]
                _, changed = self.rope.prune(child.content)
                if not changed:
                    walk(child, lo, hi, offset)
                else:
                    walk(self._split_prune(current), lo, hi, offset)
            else:
                raise AssertionError(f'Unknown trace kind {kind}')

        walk(view, start, stop, 0)
        if sum(row['stop'] - row['start'] for row in answer) != stop - start:
            raise AssertionError('Trace failed to partition requested output support')
        answer.sort(key=lambda row: row['start'])
        if answer and (answer[0]['start'] != start or answer[-1]['stop'] != stop
                       or any(a['stop'] != b['start'] for a, b in zip(answer, answer[1:]))):
            raise AssertionError('Trace spans overlap or leave a gap')
        return answer

    def transport_range(self, view, start, stop, source_cell_bits, max_visits=200_000):
        """Aggregate certified source coordinates without expanding the output bits.

        This reports a conditional transport map for one output interval. A
        collapse has no affine source address and remains transformed mass.
        """
        width = self.rope.nodes[view.content].bits
        if not 0 <= start <= stop <= width or source_cell_bits < 1 or max_visits < 1:
            raise ValueError('Invalid transport interval or limits')
        from collections import defaultdict
        by_source = defaultdict(int)
        mass = dict(copied=0, transformed=0, literal=0, unknown=0,
                    copied_ones=0, transformed_ones=0, literal_ones=0)
        self.visits = 0
        stack = [(view, start, stop)]
        while stack:
            current, lo, hi = stack.pop()
            if lo == hi:
                continue
            self.visits += 1
            if self.visits % 10_000 == 0:
                self.rope.guard()
            if self.visits > max_visits:
                mass['unknown'] += hi - lo
                continue
            kind = current.kind
            if kind == 'source':
                mass['copied'] += hi - lo
                mass['copied_ones'] += (self._prefix_ones(current.content, hi)
                                         - self._prefix_ones(current.content, lo))
                while lo < hi:
                    cell, within = divmod(lo, source_cell_bits)
                    length = min(hi - lo, source_cell_bits - within)
                    by_source[current.origin, cell] += length
                    lo += length
            elif kind in ('collapse', 'literal'):
                field = 'transformed' if kind == 'collapse' else 'literal'
                mass[field] += hi - lo
                mass[f'{field}_ones'] += (self._prefix_ones(current.content, hi)
                                           - self._prefix_ones(current.content, lo))
            elif kind == 'unknown':
                mass['unknown'] += hi - lo
            elif kind == 'concat':
                cursor = 0
                branches = []
                for child in current.children:
                    child_width = self.rope.nodes[child.content].bits
                    a, b = max(lo, cursor), min(hi, cursor + child_width)
                    if a < b:
                        branches.append((child, a - cursor, b - cursor))
                    cursor += child_width
                    if cursor >= hi:
                        break
                stack.extend(reversed(branches))
            elif kind in ('slice', 'trim'):
                shift = self._rank(current.children[0].content, current.start)
                stack.append((current.children[0], shift + lo, shift + hi))
            elif kind == 'prune':
                source = current.children[0]
                _, changed = self.rope.prune(source.content)
                stack.append((self._split_prune(current) if changed else source, lo, hi))
            else:
                raise AssertionError(f'Unknown trace kind {kind}')
        if sum(mass[key] for key in ('copied', 'transformed', 'literal', 'unknown')) != stop - start:
            raise AssertionError('Transport classes do not partition output')
        if sum(by_source.values()) != mass['copied']:
            raise AssertionError('Source transport mass differs from copied mass')
        return dict(mass=mass, source_cells=[dict(origin=origin, cell=cell, bits=bits)
                                             for (origin, cell), bits in sorted(by_source.items())],
                    visits=self.visits, trace_views=self.next_uid)

    def count_range(self, view, start, stop, max_visits=100_000, reset_visits=True):
        """Aggregate causal mass without emitting one span per transformed bit."""
        if not 0 <= start <= stop <= self.rope.nodes[view.content].bits:
            raise ValueError('Observable query outside trace view')
        if reset_visits:
            self.visits = 0
        keys = ('copied', 'transformed', 'literal', 'unknown', 'copied_ones', 'literal_ones')

        def blank():
            return dict.fromkeys(keys, 0)

        def merge(target, part):
            for key in keys:
                target[key] += part[key]

        answer = blank()
        stack = [('enter', view, start, stop, answer)]
        while stack:
            phase, current, lo, hi, parent = stack.pop()
            if phase == 'finish':
                result = parent[0]
                destination = parent[1]
                if sum(result[key] for key in keys[:4]) != hi - lo:
                    raise AssertionError('Causal counts do not partition output')
                if lo == 0 and hi == self.rope.nodes[current.content].bits and not result['unknown']:
                    self.full_counts[current.uid] = result.copy()
                merge(destination, result)
                continue
            if lo == hi:
                continue
            self.visits += 1
            width = self.rope.nodes[current.content].bits
            if self.visits > max_visits:
                parent['unknown'] += hi - lo
                continue
            if lo == 0 and hi == width and current.uid in self.full_counts:
                merge(parent, self.full_counts[current.uid])
                continue
            result = blank()
            kind = current.kind
            if kind == 'source':
                result['copied'] = hi - lo
                result['copied_ones'] = (self._prefix_ones(current.content, hi)
                                         - self._prefix_ones(current.content, lo))
            elif kind == 'literal':
                result['literal'] = hi - lo
                result['literal_ones'] = self.rope.nodes[current.content].ones
            elif kind == 'collapse':
                result['transformed'] = hi - lo
            elif kind == 'unknown':
                result['unknown'] = hi - lo
            else:
                stack.append(('finish', current, lo, hi, (result, parent)))
                branches = []
                if kind == 'concat':
                    cursor = 0
                    for child in current.children:
                        child_width = self.rope.nodes[child.content].bits
                        a, b = max(lo, cursor), min(hi, cursor + child_width)
                        if a < b:
                            branches.append((child, a - cursor, b - cursor))
                        cursor += child_width
                        if cursor >= hi:
                            break
                elif kind in ('slice', 'trim'):
                    shift = self._rank(current.children[0].content, current.start)
                    branches.append((current.children[0], shift + lo, shift + hi))
                elif kind == 'prune':
                    child = current.children[0]
                    _, changed = self.rope.prune(child.content)
                    branches.append((self._split_prune(current) if changed else child, lo, hi))
                else:
                    raise AssertionError(f'Unknown trace kind {kind}')
                stack.extend(('enter', child, a, b, result) for child, a, b in reversed(branches))
                continue
            if lo == 0 and hi == width and not result['unknown']:
                self.full_counts[current.uid] = result.copy()
            merge(parent, result)
        if sum(answer[key] for key in keys[:4]) != stop - start:
            raise AssertionError('Causal counts do not partition requested support')
        return answer

    def hybrid(self, view, ram_chars=30_000_000_000, max_chunk=500_000_000, overlap=10_000):
        """Preserve the audited input-overlap / post-prune-trim schedule."""
        if not 0 < overlap < max_chunk or ram_chars < 1:
            raise ValueError('Invalid historical geometry')
        size, pos = self.rope.nodes[view.content].chars, 0
        blocks = []
        while pos < size:
            self.rope.guard()
            end = min(pos + ram_chars, size)
            data = self.slice(view, pos, end)
            cut = self.rope.last_prefix_depth(data.content) if end - pos == ram_chars else end - pos
            cut = cut or end - pos
            part = self.slice(data, 0, cut)
            inner, local = [], 0
            part_size = self.rope.nodes[part.content].chars
            while local < part_size:
                chunk_end = min(local + max_chunk, part_size)
                output = self.prune(self.slice(part, local, chunk_end))
                out_size = self.rope.nodes[output.content].chars
                if local > 0 and out_size > overlap:
                    output = self.slice(output, overlap, out_size, kind='trim')
                inner.append(output)
                local = chunk_end - overlap if chunk_end < part_size else chunk_end
            blocks.append(self.concat(inner))
            pos += cut
        return self.concat(blocks)
