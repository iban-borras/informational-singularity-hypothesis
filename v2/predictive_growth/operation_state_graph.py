"""Budgeted shared operation states. No source constructor or filesystem access."""
from collections import Counter, defaultdict
import struct

from . import operation_state as op


HEADER = struct.Struct('<8sIIII')
PAIR = struct.Struct('<II')
MAGIC = b'HSIOPSD2'
EMPTY, OPEN, CLOSE, RUN, OPAQUE, CONCAT = range(6)
SIZES = (1, 1, 1, 17, 83, 9)


class Unresolved(Exception):
    pass


class Graph:
    """Arena IDs preserve equality of shared opaque words, not just summaries."""
    def __init__(self):
        self.nodes, self.summaries = [], []
        self.cats = {}
        self.orders = {}
        self.slices, self.pruned, self.depths = {}, {}, {}
        self.root = self.add(EMPTY)

    def add(self, tag, data=None):
        if tag == EMPTY:
            s = op.Summary()
        elif tag in (OPEN, CLOSE):
            s = op.token_summary('(' if tag == OPEN else ')')
        elif tag == RUN:
            value = op.Run(*data)
            s = op.run_summary(value.bits, value.ones)
        elif tag == OPAQUE:
            if not isinstance(data, op.Summary) or not data.chars or not data.first:
                raise ValueError('Opaque record requires a nonempty structural summary')
            if data.chars == 1:
                raise ValueError('Single-character opaque record is noncanonical')
            s = data
        elif tag == CONCAT:
            if any(type(i) is not int or not 0 <= i < len(self.nodes) for i in data):
                raise ValueError('Forward or invalid child reference')
            a, b = (self.summaries[i] for i in data)
            if not a.chars or not b.chars:
                raise ValueError('Empty concat child is noncanonical')
            s = op.join(a, b)
        else:
            raise ValueError('Unknown graph tag')
        self.nodes.append((tag, data))
        self.summaries.append(s)
        return len(self.nodes) - 1

    def cat(self, left, right):
        if not self.summaries[left].chars:
            return right
        if not self.summaries[right].chars:
            return left
        key = left, right
        if key not in self.cats:
            self.cats[key] = self.add(CONCAT, key)
        return self.cats[key]

    def join(self, parts):
        parts = [p for p in parts if self.summaries[p].chars]
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def order(self, root=None):
        root = self.root if root is None else root
        if root in self.orders:
            return self.orders[root]
        seen, order, stack = set(), [], [(root, False)]
        while stack:
            i, returning = stack.pop()
            if returning:
                order.append(i)
            elif i not in seen:
                seen.add(i)
                stack.append((i, True))
                tag, data = self.nodes[i]
                if tag == CONCAT:
                    stack.extend(((data[1], False), (data[0], False)))
        self.orders[root] = order
        return order

    def encode(self, budget, root=None):
        order = self.order(root)
        ids = {old: new for new, old in enumerate(order)}
        size = HEADER.size + sum(SIZES[self.nodes[i][0]] for i in order)
        if size > budget:
            raise Unresolved('output-byte-budget-exceeded')
        out = bytearray(HEADER.pack(MAGIC, 1, len(order), len(order)-1, 0))
        for i in order:
            tag, value = self.nodes[i]
            out.append(tag)
            if tag == RUN:
                out.extend(op.COUNTS.pack(*value))
            elif tag == OPAQUE:
                out.extend(op._pack_summary(value))
            elif tag == CONCAT:
                out.extend(PAIR.pack(*(ids[c] for c in value)))
        return bytes(out)

    def sub(self, root, start, stop):
        s = self.summaries[root]
        if not 0 <= start <= stop <= s.chars:
            raise ValueError('Structural slice outside domain')
        if start == stop:
            return 0
        if start == 0 and stop == s.chars:
            return root
        key = root, start, stop
        if key in self.slices:
            return self.slices[key]
        tag, value = self.nodes[root]
        if tag == RUN and s.ones in (0, s.bits):
            out = self.add(RUN, (stop-start, stop-start if s.ones else 0))
        elif tag == CONCAT:
            a, b = value
            cut = self.summaries[a].chars
            if stop <= cut:
                out = self.sub(a, start, stop)
            elif start >= cut:
                out = self.sub(b, start-cut, stop-cut)
            else:
                out = self.cat(self.sub(a, start, cut), self.sub(b, 0, stop-cut))
        else:
            raise Unresolved('mixed-run-or-opaque-structural-slice')
        self.slices[key] = out
        return out

    def prune(self, root):
        if root in self.pruned:
            return self.pruned[root]
        tag, value = self.nodes[root]
        s = self.summaries[root]
        if tag == OPAQUE:
            if (s.chars == s.bits+2 and s.bits > 0 and s.first == '('
                    and s.last == ')' and s.head == s.tail == 0):
                out = self.add(RUN, (1, int(s.ones == s.bits)))
            else:
                raise Unresolved('opaque-interior-pruning-not-determined')
        elif tag == CONCAT:
            left, right = value
            a, b = self.prune(left), self.prune(right)
            x, y = self.summaries[left], self.summaries[right]
            # INPUT eligibility prevents newly exposed parents collapsing this pass.
            if x.last == '(' and y.first == ')' and x.tail+y.head > 0:
                bit = int(x.tail_ones+y.head_ones == x.tail+y.head)
                a = self.sub(a, 0, self.summaries[a].chars-x.tail-1)
                b = self.sub(b, y.head+1, self.summaries[b].chars)
                out = self.join([a, self.add(RUN, (1, bit)), b])
            else:
                out = self.cat(a, b)
        else:
            out = root
        self.pruned[root] = out
        return out

    def last_depth(self, root, target=0):
        key = root, target
        if key in self.depths:
            return self.depths[key]
        s = self.summaries[root]
        if not s.low <= target <= s.high:
            out = None
        elif s.delta == target:
            out = s.chars
        elif s.chars <= 1:
            out = 0 if target == 0 else None
        elif self.nodes[root][0] == CONCAT:
            a, b = self.nodes[root][1]
            x = self.summaries[a]
            found = self.last_depth(b, target-x.delta)
            out = x.chars+found if found is not None else self.last_depth(a, target)
        else:
            raise Unresolved('opaque-last-depth-zero-not-determined')
        self.depths[key] = out
        return out

    def hybrid(self, root, outer, inner, overlap, guard=lambda: None):
        if not 0 < overlap < inner or outer < 1:
            raise ValueError('Invalid historical geometry')
        size, pos, parts = self.summaries[root].chars, 0, []
        while pos < size:
            guard()
            end = min(pos+outer, size)
            block = self.sub(root, pos, end)
            cut = (self.last_depth(block) or end-pos) if end-pos == outer else end-pos
            block = self.sub(block, 0, cut)
            local, chunks = 0, []
            while local < cut:
                guard()
                stop = min(local+inner, cut)
                out = self.prune(self.sub(block, local, stop))
                if local and self.summaries[out].chars > overlap:
                    out = self.sub(out, overlap, self.summaries[out].chars)
                chunks.append(out)
                local = stop-overlap if stop < cut else stop
            parts.append(self.join(chunks))
            pos += cut
        return self.join(parts)

    def count(self, intervals, units='observable-bits'):
        """Combine repeated references before taking count-only extrema."""
        if units != 'observable-bits':
            raise ValueError('Count selectors require observable-bit coordinates')
        n = self.summaries[self.root].bits
        weighted_bounds(n, 0, 0, intervals)  # validate even the empty query
        pending = {self.root: list(intervals)}
        lower = upper = 0
        for i in reversed(self.order()):
            selected = pending.pop(i, [])
            if not selected:
                continue
            s = self.summaries[i]
            tag, data = self.nodes[i]
            if tag != CONCAT:
                lo, hi = weighted_bounds(s.bits, s.ones, s.ones, selected)
                lower += lo
                upper += hi
                continue
            a, b = data
            cut = self.summaries[a].bits
            for start, stop, weight in coalesce(s.bits, selected):
                if start == 0 and stop == s.bits:
                    lower += weight*s.ones
                    upper += weight*s.ones
                    continue
                if start < cut:
                    pending.setdefault(a, []).append((start, min(stop, cut), weight))
                if stop > cut:
                    pending.setdefault(b, []).append((max(start, cut)-cut, stop-cut, weight))
        return lower, upper


def decode(payload, budget):
    if type(payload) is not bytes or len(payload) > budget or len(payload) > 16*2**20:
        raise ValueError('Invalid state bytes or byte budget')
    g, pos = Graph(), HEADER.size
    def take(fmt):
        nonlocal pos
        value = fmt.unpack_from(payload, pos)
        pos += fmt.size
        return value
    try:
        magic, version, count, root, flags = HEADER.unpack_from(payload)
        if magic != MAGIC or version != 1 or flags or count < 1 or root != count-1:
            raise ValueError('Invalid graph header')
        if count > len(payload)-HEADER.size:
            raise ValueError('Invalid graph node count')
        ids = []
        for i in range(count):
            tag = payload[pos]
            pos += 1
            value = None
            if tag == RUN:
                value = take(op.COUNTS)
            elif tag == OPAQUE:
                v = take(op.J_RECORD)
                value = op.Summary(*v[:10], op.PARENS[v[10]], op.PARENS[v[11]])
            elif tag == CONCAT:
                a, b = take(PAIR)
                if a >= i or b >= i:
                    raise ValueError('Forward child reference')
                value = ids[a], ids[b]
            ids.append(g.add(tag, value))
        g.root = ids[root]
        if pos != len(payload) or g.encode(budget) != payload:
            raise ValueError('Noncanonical graph, unreachable records or trailing bytes')
        return g
    except (IndexError, struct.error) as exc:
        raise ValueError('Truncated or malformed graph') from exc


def coalesce(n, intervals):
    events = defaultdict(int)
    for start, stop, weight in intervals:
        if (any(type(x) is not int for x in (start, stop, weight))
                or not 0 <= start <= stop <= n or weight < 0):
            raise ValueError('Invalid weighted observable interval')
        events[start] += weight
        events[stop] -= weight
    level, previous, out = 0, 0, []
    for position in sorted(events):
        if position > previous and level:
            out.append((previous, position, level))
        level += events[position]
        previous = position
    return out


def weighted_bounds(n, minimum_ones, maximum_ones, intervals):
    if (any(type(x) is not int for x in (n, minimum_ones, maximum_ones))
            or not 0 <= minimum_ones <= maximum_ones <= n):
        raise ValueError('Invalid count support')
    levels = Counter()
    for start, stop, weight in coalesce(n, intervals):
        levels[weight] += stop-start
    levels[0] += n-sum(levels.values())
    def extreme(ones, reverse):
        total = 0
        for weight in sorted(levels, reverse=reverse):
            used = min(ones, levels[weight])
            total += used*weight
            ones -= used
        return total
    return extreme(minimum_ones, False), extreme(maximum_ones, True)


def inventory(g, budget):
    order = g.order()
    tags = Counter(g.nodes[i][0] for i in order)
    uses = Counter({g.root: 1})
    opaque_bits = 0
    for i in reversed(order):
        tag, data = g.nodes[i]
        if tag == CONCAT:
            for child in data:
                uses[child] += uses[i]
        elif tag == OPAQUE:
            opaque_bits += uses[i]*g.summaries[i].bits
    lossy = any(g.nodes[i][0] == OPAQUE or
                (g.nodes[i][0] == RUN and 0 < g.summaries[i].ones < g.summaries[i].bits)
                for i in order)
    return dict(budget_bytes=budget, actual_bytes=len(g.encode(budget)),
                reachable_nodes=len(order), tag_counts=dict(sorted(tags.items())),
                shared_references=sum(max(0, uses[i]-1) for i in order),
                opaque_observable_mass=opaque_bits,
                representation='potentially-lossy-code' if lossy else 'lossless-by-construction')


def advance(payload, budget, operator, geometry, annotations=True, guard=lambda: None):
    if operator not in ('P', 'H'):
        raise ValueError('Unknown constituent operator')
    if not annotations:
        return None, 'operation-annotations-withheld'
    g = decode(payload, budget)
    try:
        root = g.prune(g.root) if operator == 'P' else g.hybrid(g.root, *geometry, guard=guard)
        return g.encode(budget, root), ''
    except Unresolved as exc:
        return None, str(exc)
