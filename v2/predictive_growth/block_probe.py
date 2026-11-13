"""Small structural feasibility probe, not a production generator or predictor."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    kind: str
    children: tuple
    bits: int
    ones: int
    height: int
    chars: int


class Blocks:
    def __init__(self):
        self.nodes = []
        self.interned = {}
        self.pruned = {}
        self.empty = self.concat()
        self.zero = self.bit(0)
        self.one = self.bit(1)

    def _add(self, kind, children, bits, ones, height, chars):
        key = kind, children
        if key not in self.interned:
            self.interned[key] = len(self.nodes)
            self.nodes.append(Node(kind, children, bits, ones, height, chars))
        return self.interned[key]

    def bit(self, value):
        if value not in (0, 1):
            raise ValueError('A bit must be 0 or 1')
        return self._add(str(value), (), 1, value, 0, 1)

    def concat(self, *children):
        children = tuple(c for c in children if self.nodes[c].chars)
        if len(children) == 1:
            return children[0]
        ns = [self.nodes[c] for c in children]
        return self._add('concat', children, sum(n.bits for n in ns),
                         sum(n.ones for n in ns), max((n.height for n in ns), default=0),
                         sum(n.chars for n in ns))

    def wrap(self, child):
        n = self.nodes[child]
        if not n.bits:
            raise ValueError('Empty parentheses are outside this probe')
        return self._add('wrap', (child,), n.bits, n.ones, n.height+1, n.chars+2)

    def prune(self, root):
        """One simultaneous innermost pass; newly exposed parents wait one pass."""
        if root in self.pruned:
            return self.pruned[root]
        n = self.nodes[root]
        if n.kind == 'wrap':
            child = self.nodes[n.children[0]]
            out = (self.bit(int(child.ones == child.bits)) if child.height == 0
                   else self.wrap(self.prune(n.children[0])))
        elif n.kind == 'concat':
            out = self.concat(*(self.prune(c) for c in n.children))
        else:
            out = root
        self.pruned[root] = out
        return out

    def prefix_ones(self, root, stop):
        n = self.nodes[root]
        if not 0 <= stop <= n.bits:
            raise ValueError('Prefix outside observable support')
        if stop == 0:
            return 0
        if stop == n.bits:
            return n.ones
        if n.kind == 'wrap':
            return self.prefix_ones(n.children[0], stop)
        count = 0
        for c in n.children:
            child = self.nodes[c]
            take = min(stop, child.bits)
            count += self.prefix_ones(c, take)
            stop -= take
            if stop == 0:
                break
        return count

    def counts(self, root, start, stop, k):
        if not 0 <= start < stop <= self.nodes[root].bits or not 1 <= k <= stop-start:
            raise ValueError('Invalid profile domain')
        edges = [start+j*(stop-start)//k for j in range(k+1)]
        cumulative = [self.prefix_ones(root, x) for x in edges]
        return [b-a for a, b in zip(cumulative, cumulative[1:])]

    def expand(self, root, limit=200_000):
        n = self.nodes[root]
        if n.chars > limit:
            raise ValueError('Synthetic expansion limit exceeded')
        if n.kind in ('0', '1'):
            return n.kind
        if n.kind == 'wrap':
            return '('+self.expand(n.children[0], limit)+')'
        return ''.join(self.expand(c, limit) for c in n.children)

    def toy_snapshots(self, depth=8):
        if not 1 <= depth <= 8:
            raise ValueError('Feasibility probe is restricted to depths 1..8')
        w, state = self.empty, self.zero
        snapshots = []
        for _ in range(depth):
            base = self.concat(w, state)
            frame = self.concat(self.wrap(base), self.one)
            pieces = [base]
            while True:
                pieces.append(frame)
                following = self.prune(frame)
                if following == frame or self.nodes[following].chars == 1:
                    frame = following
                    break
                frame = following
            state = self.bit(int(self.nodes[frame].ones == self.nodes[frame].bits))
            w = self.concat(*pieces)
            snapshots.append(w)
        return snapshots

    def toy_stage_words(self, depth=8):
        """Analytic projected-stage recurrence, with no calls to wrap/prune."""
        if not 1 <= depth <= 8:
            raise ValueError('Feasibility probe is restricted to depths 1..8')
        stages = [(self.empty,)]
        for n in range(depth):
            previous = stages[-1]
            current = []
            for j in range(n+2):
                parts = [previous[min(j, n)], self.zero]
                for q in range(j, n+1):
                    parts.extend((previous[q], self.zero, self.one))
                parts.extend((self.zero, self.one)*(j+1))
                current.append(self.concat(*parts))
            stages.append(tuple(current))
        return stages
