"""B5 relative ancestry trace and descriptive order scores. No data/file access."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from math import fsum
import random
import re
from statistics import median
from typing import NamedTuple

from . import operation_state as op


class Unit(NamedTuple):
    symbol: str
    start: int
    stop: int
    rank: int
    bit_start: int
    bit_stop: int


class Event(NamedTuple):
    start: int
    stop: int
    bit_start: int
    bit_stop: int
    rank: int
    value: int


@dataclass(frozen=True, slots=True)
class Node:
    tag: str
    data: object
    summary: op.Summary
    source_chars: int
    source_bits: int
    rank: int = 0


class Trace:
    """Relative intervals translate at occurrences, never at content IDs."""
    def __init__(self, node_limit=2_000_000, guard=lambda: None):
        self.nodes, self.interned = [], {}
        self.slices, self.pruned = {}, {}
        self.node_limit, self.guard = node_limit, guard
        self.root = self._add(Node('empty', None, op.Summary(), 0, 0))

    def _add(self, node):
        key = node.tag, node.data, node.source_chars, node.source_bits, node.rank
        if key not in self.interned:
            if len(self.nodes) >= self.node_limit:
                raise RuntimeError('Trace node ceiling reached; no expanded fallback')
            if len(self.nodes) % 1024 == 0:
                self.guard()
            self.interned[key] = len(self.nodes)
            self.nodes.append(node)
        return self.interned[key]

    def literal(self, symbol, count=1):
        if symbol not in '01()' or count < 1 or (symbol in '()' and count != 1):
            raise ValueError('Invalid exact literal run')
        s = (op.run_summary(count, count if symbol == '1' else 0)
             if symbol in '01' else op.token_summary(symbol))
        return self._add(Node('literal', (symbol, count), s, count, s.bits))

    def cat(self, left, right):
        a, b = self.nodes[left], self.nodes[right]
        if not a.summary.chars:
            return right
        if not b.summary.chars:
            return left
        return self._add(Node('cat', (left, right), op.join(a.summary, b.summary),
                              a.source_chars+b.source_chars, a.source_bits+b.source_bits))

    def join(self, parts):
        parts = [p for p in parts if self.nodes[p].summary.chars]
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def from_text(self, text):
        if len(text) > 200_000 or set(text)-set('01()'):
            raise ValueError('Explicit synthetic text is limited to 200,000 characters')
        self.root = self.join([self.literal(m[0][0], len(m[0]))
                               for m in re.finditer(r'0+|1+|[()]', text)])
        return self.root

    def from_graph(self, graph):
        """Caller supplies an in-memory exact graph; no constructor or decoder I/O."""
        mapped = {}
        for i in graph.order():
            tag, data = graph.nodes[i]
            if tag == 0:
                mapped[i] = 0
            elif tag in (1, 2):
                mapped[i] = self.literal('(' if tag == 1 else ')')
            elif tag == 3 and data[1] in (0, data[0]):
                mapped[i] = self.literal('1' if data[1] else '0', data[0])
            elif tag == 5:
                mapped[i] = self.cat(*(mapped[c] for c in data))
            else:
                raise ValueError('Trace requires exact homogeneous runs and explicit skeleton')
        self.root = mapped[graph.root]
        return self.root

    def sub(self, root, start, stop):
        if not 0 <= start <= stop <= self.nodes[root].summary.chars:
            raise ValueError('Output-character slice outside trace')
        requested = root, start, stop
        pending = [requested]
        while pending:
            key = pending[-1]
            if key in self.slices:
                pending.pop()
                continue
            i, a, b = key
            n = self.nodes[i]
            if a == b:
                out = 0
            elif (a, b) == (0, n.summary.chars):
                out = i
            elif n.tag == 'literal' and n.data[0] in '01':
                out = self.literal(n.data[0], b-a)
            elif n.tag == 'cat':
                left, right = n.data
                cut = self.nodes[left].summary.chars
                dependencies = ([(left, a, b)] if b <= cut else
                                [(right, a-cut, b-cut)] if a >= cut else
                                [(left, a, cut), (right, 0, b-cut)])
                missing = [k for k in dependencies if k not in self.slices]
                if missing:
                    pending.extend(missing)
                    continue
                out = self.join([self.slices[k] for k in dependencies])
            else:
                raise AssertionError('A one-character trace atom cannot be split')
            self.slices[key] = out
            pending.pop()
        return self.slices[requested]

    def prune(self, root, step):
        if type(step) is not int or step < 1:
            raise ValueError('Expected positive simultaneous pass index')
        pending = [root]
        while pending:
            i = pending[-1]
            if (i, step) in self.pruned:
                pending.pop()
                continue
            n = self.nodes[i]
            out = i
            if n.tag == 'cat':
                left, right = n.data
                missing = [c for c in n.data if (c, step) not in self.pruned]
                if missing:
                    pending.extend(missing)
                    continue
                a, b = self.pruned[left, step], self.pruned[right, step]
                x, y = self.nodes[left].summary, self.nodes[right].summary
                if x.last == '(' and y.first == ')' and x.tail+y.head:
                    na, nb = self.nodes[a].summary.chars, self.nodes[b].summary.chars
                    middle = self.cat(self.sub(a, na-x.tail-1, na), self.sub(b, 0, y.head+1))
                    ancestry = self.nodes[middle]
                    value = int(x.tail_ones+y.head_ones == x.tail+y.head)
                    atom = self._add(Node('event', value, op.run_summary(1, value),
                                          ancestry.source_chars, ancestry.source_bits, step))
                    out = self.join([self.sub(a, 0, na-x.tail-1), atom,
                                     self.sub(b, y.head+1, nb)])
                else:
                    out = self.cat(a, b)
            self.pruned[i, step] = out
            pending.pop()
        return self.pruned[root, step]

    def advance(self, root, horizon):
        if type(horizon) is not int or horizon < 0:
            raise ValueError('Invalid horizon')
        for step in range(1, horizon+1):
            root = self.prune(root, step)
        return root

    def prefix(self, root, count):
        """Original character/bit weight of an output-character prefix."""
        if not 0 <= count <= self.nodes[root].summary.chars:
            raise ValueError('Output prefix outside trace')
        chars = bits = 0
        while count:
            n = self.nodes[root]
            if count == n.summary.chars:
                return chars+n.source_chars, bits+n.source_bits
            if n.tag == 'cat':
                a, b = n.data
                left = self.nodes[a]
                if count <= left.summary.chars:
                    root = a
                else:
                    chars += left.source_chars
                    bits += left.source_bits
                    count -= left.summary.chars
                    root = b
            elif n.tag == 'literal' and n.data[0] in '01':
                return chars+count, bits+count
            else:
                raise AssertionError('Prefix cannot cut a one-character atom')
        return chars, bits

    def bit_position(self, root, index):
        if not 0 <= index < self.nodes[root].summary.bits:
            raise ValueError('Observable bit index outside trace')
        offset = 0
        while self.nodes[root].tag == 'cat':
            a, b = self.nodes[root].data
            if index < self.nodes[a].summary.bits:
                root = a
            else:
                index -= self.nodes[a].summary.bits
                offset += self.nodes[a].summary.chars
                root = b
        if self.nodes[root].tag not in ('literal', 'event'):
            raise AssertionError('Bit selector reached a non-binary atom')
        return offset+index

    def bit_cut(self, root, index, ownership):
        n = self.nodes[root]
        if n.source_chars != n.summary.chars or not 0 < index < n.summary.bits:
            raise ValueError('Bit cuts require an unpruned original word and interior index')
        if ownership == 'right':
            return self.bit_position(root, index)
        if ownership == 'left':
            return self.bit_position(root, index-1)+1
        raise ValueError('Unknown parenthesis ownership')

    def events(self, root, cuts):
        result = {}
        size = self.nodes[root].source_chars
        for c in sorted(set(cuts)):
            if type(c) is not int or not 0 < c < size:
                raise ValueError('Expected interior original-character cuts')
            i, a, ba, local = root, 0, 0, c
            while self.nodes[i].tag == 'cat':
                left, right = self.nodes[i].data
                n = self.nodes[left]
                if local == n.source_chars:
                    i = 0
                    break
                if local < n.source_chars:
                    i = left
                else:
                    local -= n.source_chars
                    a += n.source_chars
                    ba += n.source_bits
                    i = right
            n = self.nodes[i]
            if n.tag == 'event':
                event = Event(a, a+n.source_chars, ba, ba+n.source_bits, n.rank, n.data)
                result[a, event.stop] = event
        return sorted(result.values())

    def units(self, root, offset=0, bit_offset=0, limit=200_000):
        if self.nodes[root].summary.chars > limit:
            raise ValueError('Explicit trace output ceiling; use compressed queries')
        result, pending = [], [(root, offset, bit_offset)]
        while pending:
            i, a, ba = pending.pop()
            n = self.nodes[i]
            if n.tag == 'cat':
                left, right = n.data
                x = self.nodes[left]
                pending.extend([(right, a+x.source_chars, ba+x.source_bits), (left, a, ba)])
            elif n.tag == 'event':
                result.append(Unit(str(n.data), a, a+n.source_chars, n.rank, ba, ba+n.source_bits))
            elif n.tag == 'literal':
                c, count = n.data
                bit = int(c in '01')
                result.extend(Unit(c, a+j, a+j+1, 0, ba+j*bit, ba+(j+1)*bit)
                              for j in range(count))
        return result

    def last_depth(self, root, target=0):
        pending = [(root, target, 0)]
        while pending:
            i, wanted, offset = pending.pop()
            n, s = self.nodes[i], self.nodes[i].summary
            if not s.low <= wanted <= s.high:
                continue
            if s.delta == wanted:
                return offset+s.chars
            if n.tag == 'cat':
                a, b = n.data
                x = self.nodes[a].summary
                pending.extend([(a, wanted, offset), (b, wanted-x.delta, offset+x.chars)])
            elif wanted == 0:
                return offset
        return None


def dispatch(trace, root, outer, inner, overlap):
    if not 0 < overlap < inner or outer < 1:
        raise ValueError('Invalid historical geometry')
    result, pos, size = [], 0, trace.nodes[root].summary.chars
    while pos < size:
        end = min(pos+outer, size)
        block = trace.sub(root, pos, end)
        cut = (trace.last_depth(block) or end-pos) if end-pos == outer else end-pos
        local = 0
        while local < cut:
            stop = min(local+inner, cut)
            result.append((pos+local, pos+stop, local > 0))
            local = stop-overlap if stop < cut else stop
        pos += cut
    return result


def hybrid(trace, root, geometry, cuts=()):
    """Small synthetic H ledger; output occurrences keep separate original origins."""
    if trace.nodes[root].source_chars != trace.nodes[root].summary.chars:
        raise ValueError('H ledger requires original-coordinate input')
    coupled, separated, ledger = [], [], []
    for chunk, (a, b, trim) in enumerate(dispatch(trace, root, *geometry)):
        input_root = trace.sub(root, a, b)
        points = [a, *sorted(c for c in set(cuts) if a < c < b), b]
        hc = trace.prune(input_root, 1)
        hb = trace.join([trace.prune(trace.sub(root, x, y), 1)
                         for x, y in zip(points, points[1:])])
        pre_events = trace.events(hc, [c-a for c in points[1:-1]])
        row = dict(chunk=chunk, start=a, stop=b, trim=trim,
                   pretrim_events=[list(e) for e in pre_events])
        for name, output, destination in (('coupled', hc, coupled), ('separated', hb, separated)):
            dropped = geometry[2] if trim and trace.nodes[output].summary.chars > geometry[2] else 0
            da, db = trace.prefix(output, dropped)
            row[name+'_dropped_chars'] = dropped
            row[name+'_dropped_original_chars'] = da
            row[name+'_dropped_original_bits'] = db
            output = trace.sub(output, dropped, trace.nodes[output].summary.chars)
            _, bit_start = trace.prefix(root, a)
            destination.extend((chunk, u) for u in trace.units(output, a+da, bit_start+db))
        ledger.append(row)
    return coupled, separated, ledger


def token(event, ell):
    if ell < 1 or not 1 <= event.rank <= 32:
        raise ValueError('Event rank/width outside fixed alphabet')
    d = event.bit_stop-event.bit_start
    if d <= 0 or event.value not in (0, 1):
        raise ValueError('Invalid event support/value')
    rank = next(i for i, bound in enumerate((1, 2, 4, 8, 16, 32)) if event.rank <= bound)
    span = (0 if 4*d < ell else 1 if 2*d < ell else 2 if d < ell else
            3 if d < 2*ell else 4 if d < 4*ell else 5)
    return rank, span, event.value


def packages(tokens, q):
    if q not in (1, 4, 16, 64):
        raise ValueError('Unknown fixed word size')
    words = [tuple(tokens[i:i+q]) for i in range(0, len(tokens)-q+1, q)]
    counts = Counter(words)
    retained = {w: i for i, w in enumerate(sorted(w for w, n in counts.items() if n >= 4))}
    labels = [retained.get(w, len(retained)) for w in words]
    return dict(words=words, labels=labels, retained_types=len(retained),
                dictionary=[dict(word=w, count=counts[w], label=retained.get(w, len(retained)),
                                 rare=w not in retained) for w in sorted(counts)],
                rare_words=sum(n for w, n in counts.items() if w not in retained),
                tail_events=len(tokens)-q*len(words))


class PairMean:
    def __init__(self, labels, strata=None):
        self.m, self.counts = len(labels), Counter(labels)
        self.cache = {}
        self.groups = self.sizes = self.edges = None
        if strata is not None:
            if len(strata) != len(labels):
                raise ValueError('Stratum domain differs')
            self.groups = defaultdict(Counter)
            for a, g in zip(labels, strata):
                self.groups[g][a] += 1
            self.sizes = Counter(strata)
            self.edges = Counter(zip(strata, strata[1:]))

    def at(self, a, b):
        if self.m < 2:
            raise ValueError('No pair distribution with fewer than two words')
        if (a, b) not in self.cache:
            if self.groups is None:
                value = self.counts[a]*(self.counts[b]-(a == b))/(self.m*(self.m-1))
            else:
                terms = []
                for (g, t), edges in self.edges.items():
                    ng, nt = self.groups[g], self.groups[t]
                    mg, mt = self.sizes[g], self.sizes[t]
                    value = (ng[a]*(ng[b]-(a == b))/(mg*(mg-1)) if g == t
                             else ng[a]*nt[b]/(mg*mt))
                    terms.append(edges*value)
                value = fsum(terms)/(self.m-1)
            self.cache[a, b] = value
        return self.cache[a, b]

    def score(self, labels):
        if len(labels) != self.m or Counter(labels) != self.counts:
            raise ValueError('Reference inventory changed')
        if self.m < 2:
            return None
        pairs = Counter(zip(labels, labels[1:]))
        result = 1-fsum(min(n/(self.m-1), self.at(a, b)) for (a, b), n in pairs.items())
        if not -1e-12 <= result <= 1+1e-12:
            raise ArithmeticError('TV outside tolerance')
        return min(1.0, max(0.0, result))


def arrange(labels, namespace, seed, strata=None):
    if not 1 <= seed <= 31:
        raise ValueError('Expected one of the 31 fixed reference seeds')
    if strata is not None and len(strata) != len(labels):
        raise ValueError('Stratum domain differs')
    rng = random.Random(int.from_bytes(hashlib.sha256(f'B5|{namespace}|{seed}'.encode()).digest(), 'big'))
    groups = defaultdict(list)
    for i, g in enumerate([0]*len(labels) if strata is None else strata):
        groups[g].append(i)
    result = list(labels)
    for slots in groups.values():
        for i in range(len(slots)-1, 0, -1):
            j = rng.randrange(i+1)  # CPython getrandbits rejection, no modulo bias.
            a, b = slots[i], slots[j]
            result[a], result[b] = result[b], result[a]
    return result


def reference_report(package, namespace, strata=None):
    labels = package['labels']
    expected = PairMean(labels, strata)
    observed = expected.score(labels)
    values = [expected.score(arrange(labels, namespace, seed, strata)) for seed in range(1, 32)]
    flags = []
    if len(labels) < 64:
        flags.append('low-count')
    if package['retained_types'] < 2:
        flags.append('low-recurrence')
    groups = defaultdict(set)
    for a, g in zip(labels, [0]*len(labels) if strata is None else strata):
        groups[g].add(a)
    if all(len(v) <= 1 for v in groups.values()):
        flags.append('reference-immobile')
    elif observed is not None and max(values)-min(values) <= 1e-12:
        flags.append('reference-empirically-flat')
    return dict(score=observed, reference_scores=values, flags=flags,
                reference_min=min(values) if observed is not None else None,
                reference_max=max(values) if observed is not None else None,
                observed_minus_median=observed-median(values) if observed is not None else None)
