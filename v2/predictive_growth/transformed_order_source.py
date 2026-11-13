"""B6g retained-source query adapter. No source generator, fitting or scores.

The immutable interval codec stays the ancestry authority. Numeric content
summaries are packed once; a P output interval uses its COMPLETE input preimage.
"""
from bisect import bisect_right
import json
from types import SimpleNamespace

import numpy as np
from numba import njit

from . import operation_state as op
from . import transformed_order as core
from .ordered_provenance import CapabilityLimit, View, natural


N, B, O, D, LOW, HIGH, HEAD, HEAD_O, TAIL, TAIL_O, FIRST, LAST, EMPTY_PAIR = range(13)
MAX_NODES = 8_000_000
MAX_BYTES = 512 << 20


@njit(cache=True)
def _join(a, b):
    if a[N] == 0:
        return b.copy()
    if b[N] == 0:
        return a.copy()
    if a[N] > 9223372036854775807-b[N]:
        raise ValueError('B6g content exceeds signed coordinate capacity')
    c = np.empty(13, np.int64)
    c[N], c[B], c[O], c[D] = a[N]+b[N], a[B]+b[B], a[O]+b[O], a[D]+b[D]
    c[LOW], c[HIGH] = min(a[LOW], a[D]+b[LOW]), max(a[HIGH], a[D]+b[HIGH])
    c[HEAD] = a[HEAD] if a[FIRST] else a[N]+b[HEAD]
    c[HEAD_O] = a[HEAD_O] if a[FIRST] else a[O]+b[HEAD_O]
    c[TAIL] = b[TAIL] if b[LAST] else a[TAIL]+b[N]
    c[TAIL_O] = b[TAIL_O] if b[LAST] else a[TAIL_O]+b[O]
    c[FIRST] = a[FIRST] if a[FIRST] else b[FIRST]
    c[LAST] = b[LAST] if b[LAST] else a[LAST]
    c[EMPTY_PAIR] = int(a[EMPTY_PAIR] or b[EMPTY_PAIR] or
                        (a[TAIL] == b[HEAD] == 0 and a[LAST] == 1 and b[FIRST] == 2))
    return c


@njit(cache=True)
def _fold(nodes):
    summaries = np.zeros((len(nodes), 13), np.int64)
    for i in range(len(nodes)):
        tag, x, y = nodes[i]
        s = summaries[i]
        if tag == 1 or tag == 2:
            s[N], s[D], s[LOW], s[HIGH] = 1, 1 if tag == 1 else -1, -int(tag == 2), int(tag == 1)
            s[FIRST] = s[LAST] = tag
        elif tag == 3:
            s[N] = s[B] = s[HEAD] = s[TAIL] = x
            s[O] = s[HEAD_O] = s[TAIL_O] = y
        elif tag == 5:
            summaries[i] = _join(summaries[x], summaries[y])
    return summaries


@njit(cache=True)
def _rank(nodes, sums, node, stop):
    count = 0
    while stop:
        if stop == sums[node, N]:
            return count+sums[node, B]
        tag, x, y = nodes[node]
        if tag == 3:
            return count+stop
        if tag != 5:
            raise ValueError('B6g invalid structural rank atom')
        cut = sums[x, N]
        if stop <= cut:
            node = x
        else:
            count += sums[x, B]
            node, stop = y, stop-cut
    return count


@njit(cache=True)
def _bit_boundary(nodes, sums, node, count):
    offset = 0
    while True:
        tag, x, y = nodes[node]
        if tag == 3:
            return offset+count
        if tag != 5:
            raise ValueError('B6g bit boundary without binary content')
        if count <= sums[x, B] and sums[x, B] > 0:
            node = x
        else:
            count -= sums[x, B]
            offset += sums[x, N]
            node = y


@njit(cache=True)
def _fragment(nodes, sums, root, lo, hi):
    result = np.zeros(13, np.int64)
    stack = [(root, lo, hi)]
    while stack:
        node, a, b = stack.pop()
        if a == b:
            continue
        if a == 0 and b == sums[node, N]:
            result = _join(result, sums[node])
            continue
        tag, x, y = nodes[node]
        if tag == 3:
            s = np.zeros(13, np.int64)
            s[N] = s[B] = s[HEAD] = s[TAIL] = b-a
            s[O] = s[HEAD_O] = s[TAIL_O] = b-a if y else 0
            result = _join(result, s)
        elif tag == 5:
            cut = sums[x, N]
            if b > cut:
                stack.append((y, max(0, a-cut), b-cut))
            if a < cut:
                stack.append((x, a, min(b, cut)))
        else:
            raise ValueError('B6g invalid partial content atom')
    return result


class _Nodes:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        tag, x, y = map(int, self.rows[i])
        return tag, (x, y) if tag in (3, 5) else None


class _Summaries:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, i):
        s = list(map(int, self.rows[i, :12]))
        return op.Summary(*s[:10], op.PARENS[s[FIRST]], op.PARENS[s[LAST]])


class _Templates:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return SimpleNamespace(**self.rows[i])


class Arena:
    """Read-only numeric representation of a previously identified exact codec."""
    def __init__(self, payload, guard=lambda: None):
        if not isinstance(payload, bytes) or len(payload) > MAX_BYTES:
            raise CapabilityLimit('B6g source codec byte ceiling')
        v = json.loads(payload)
        if (set(v) != {'schema', 'graph_root', 'graph', 'views', 'templates', 'roots'}
                or v['schema'] != 'hsi-interval-provenance-v1'
                or not v['graph'] or v['graph'][0] != [0, None]):
            raise ValueError('B6g source codec schema differs')
        if sum(len(v[k]) for k in ('graph', 'views', 'templates')) >= MAX_NODES:
            raise CapabilityLimit('B6g source codec node ceiling')
        rows = np.zeros((len(v['graph']), 3), np.int64)
        for i, (tag, data) in enumerate(v.pop('graph')):
            if i % 4096 == 0:
                guard()
            if type(tag) is not int or tag not in (0, 1, 2, 3, 5) or (tag == 0 and i != 0):
                raise ValueError('B6g opaque content is not certified')
            rows[i, 0] = tag
            if tag in (3, 5):
                if not isinstance(data, list) or len(data) != 2:
                    raise ValueError('B6g content record shape')
                x, y = map(natural, data)
                if tag == 3 and (x == 0 or y not in (0, x)):
                    raise ValueError('B6g content run is not homogeneous')
                if tag == 5 and (x >= i or y >= i):
                    raise ValueError('B6g content is not a preceding-node DAG')
                rows[i, 1:] = x, y
            elif data is not None:
                raise ValueError('B6g atomic content record')
        guard()
        self.nodes, self.sums = rows, _fold(rows)
        self.g = SimpleNamespace(nodes=_Nodes(rows), summaries=_Summaries(self.sums))
        self.views = []
        for i, n in enumerate(v['views']):
            if (set(n) != {'kind', 'content', 'parents', 'data'}
                    or not 0 <= natural(n['content']) < len(rows)
                    or any(not 0 <= natural(p) < i for p in n['parents'])):
                raise ValueError('B6g source view references')
            self.views.append(View(n['kind'], n['content'], tuple(n['parents']), tuple(n['data'])))
        self.templates, self.roots = _Templates(v['templates']), tuple(v['roots'])
        if any(not 0 <= natural(r) < len(self.views) for r in self.roots):
            raise ValueError('B6g source root reference')
        guard()

    def size(self, view):
        return int(self.sums[self.views[view].content, N])

    def rank(self, view, stop):
        if not 0 <= natural(stop) <= self.size(view):
            raise ValueError('B6g source rank bounds')
        return int(_rank(self.nodes, self.sums, self.views[view].content, stop))

    def bit_boundary(self, view, count):
        root = self.views[view].content
        total = int(self.sums[root, B])
        if not 0 <= natural(count) <= total:
            raise ValueError('B6g source bit boundary bounds')
        # Interior boundaries are just after the kth bit. The two endpoints
        # include leading/trailing orphan parentheses, so pieces partition chars.
        if count == 0:
            return 0
        if count == total:
            return self.size(view)
        return int(_bit_boundary(self.nodes, self.sums, root, count))

    def fragment(self, view, lo, hi):
        if not 0 <= natural(lo) <= natural(hi) <= self.size(view):
            raise ValueError('B6g source fragment bounds')
        return _fragment(self.nodes, self.sums, self.views[view].content, lo, hi)


class Queries(core.Queries):
    """Same certificates as the literal kernel, without enumerating P leaves."""
    def __init__(self, arena, guard=lambda: None, limit=1_000_000):
        super().__init__(arena, guard, limit)
        self.hybrid_ends = {}

    def endpoint(self, tid, pos, right):
        self.account()
        t = self.p.templates[tid]
        length = self.p.g.summaries[t.output].chars
        if not 0 <= pos < length:
            raise ValueError('B6g template endpoint outside output')
        cursor = 0
        for part in t.parts:
            kind = part[0]
            count = part[3]-part[2] if kind == 'child' else part[2]-part[1] if kind == 'copy' else 1
            if cursor <= pos < cursor+count:
                if kind == 'child':
                    return part[4]+self.endpoint(part[1], part[2]+pos-cursor, right)
                if kind == 'copy':
                    return part[1]+pos-cursor+int(right)
                if kind == 'collapse':
                    return part[3] if right else part[2]
                raise ValueError('B6g unknown template route')
            cursor += count
        raise ValueError('B6g incomplete endpoint coverage')

    def template(self, parent, tid, lo, hi, shift, operation):
        key = ('t', parent, tid, lo, hi, shift, operation)
        if key in self.memo:
            return self.memo[key]
        self.account()
        t = self.p.templates[tid]
        if not 0 <= lo <= hi <= self.p.g.summaries[t.output].chars:
            raise ValueError('B6g template output bounds')
        if lo == hi:
            out = core.Span()
        else:
            a, b = self.endpoint(tid, lo, False), self.endpoint(tid, hi-1, True)
            parents = self.view(parent, shift+a, shift+b)
            if b-a == hi-lo:
                out = parents
            elif b-a > hi-lo:
                out = core.Span(hi-lo, None, tuple(sorted(set(parents.flags)|{'collapse'})),
                                parents.hulls, tuple(sorted(set(parents.operations)|{operation})))
            else:
                raise ValueError('B6g P preimage cannot expand output')
        self.memo[key] = out
        return out

    def view(self, v, lo, hi):
        n = self.p.views[v]
        if n.kind != 'hybrid' or lo == hi:
            return super().view(v, lo, hi)
        key = ('v', v, lo, hi)
        if key in self.memo:
            return self.memo[key]
        self.account()
        if not 0 <= lo <= hi <= self.p.size(v):
            raise ValueError('B6g query outside physical support')
        if v not in self.hybrid_ends:
            self.hybrid_ends[v] = [row[8] for row in n.data[4]]
        schedule = n.data[4]
        index = bisect_right(self.hybrid_ends[v], lo)
        out = []
        while index < len(schedule) and schedule[index][7] < hi:
            pos, _, _, a, _, drop, tid, begin, end = schedule[index]
            left, right = max(lo, begin), min(hi, end)
            if left < right:
                out.append(self.template(n.parents[0], tid, drop+left-begin,
                    drop+right-begin, a, f'{n.data[0]}/b{pos}/c{a-pos}'))
            index += 1
        result = core.joined(out)
        if result.chars != hi-lo:
            raise ValueError('B6g hybrid query omitted characters')
        self.memo[key] = result
        return result


def certify_event(arena, view, event):
    a, b, ba, bb, height, value = map(int, event[:6])
    if not 0 <= a < b <= arena.size(view) or height < 1 or value not in (0, 1):
        raise ValueError('B6g operational event domain')
    s = arena.fragment(view, a, b)
    interior = arena.fragment(view, a+1, b-1) if b-a >= 2 else np.zeros(13, np.int64)
    left, right = arena.fragment(view, a, a+1), arena.fragment(view, b-1, b)
    if ([arena.rank(view, x) for x in (a, b)] != [ba, bb] or s[B] == 0
            or left[FIRST] != 1 or right[LAST] != 2 or s[EMPTY_PAIR]
            or interior[D] or interior[LOW] < 0 or s[D] or s[LOW] < 0
            or s[HIGH] != height or int(s[O] == s[B]) != value):
        raise ValueError('B6g saved response rank/value/support differs')
    return dict(status='certified-operational-response', rank=height, value=value, bits=int(s[B]))


def physical_pieces(arena, view, width, guard=lambda: None, limit=1_000_000):
    """Whole-view physical partition; no sampling or placeholder ancestry."""
    if natural(width) == 0:
        raise ValueError('B6g piece width must be positive')
    bits = int(arena.sums[arena.views[view].content, B])
    if not bits:
        raise ValueError('B6g operational track needs observable bits')
    q, result = Queries(arena, guard, limit), []
    start = 0
    for position, bit_start in enumerate(range(0, bits, width)):
        stop_bit = min(bit_start+width, bits)
        stop = arena.bit_boundary(view, stop_bit)
        cert = q.certificate(view, start, stop)
        result.append(dict(position=position, bits=stop_bit-bit_start,
                           bit_start=bit_start, bit_stop=stop_bit, certificate=cert))
        start = stop
        guard()
    if start != arena.size(view) or sum(r['bits'] for r in result) != bits:
        raise ValueError('B6g physical partition did not close')
    return dict(width_bits=width, view=view, pieces=result, query_states=q.states,
                boundary_policy='interior-after-kth-bit; endpoints-include-orphans')


def bind_events(arena, view, events, source_view, guard=lambda: None, limit=1_000_000):
    """Preserve every saved row; ancestry and operational response are separate.

    A row's complete expression is (identified arena, view, events[row, :2]).
    The arrays below are attributes of that handle, not replacement parent lists.
    Root coordinates become local B23 coordinates ONLY for the declared source.
    """
    if (events.dtype != np.dtype('int64') or events.ndim != 2 or events.shape[1] != 9
            or len(events) > 1 << 22):
        raise ValueError('B6g saved event shape/dtype/capacity differs')
    root = arena.views[source_view]
    if root.kind != 'source':
        raise ValueError('B6g counterpart origin must be a declared source view')
    origin, char_base, _ = root.data
    classes = np.empty(len(events), np.uint8)
    flags = np.zeros(len(events), np.uint8)
    counterparts = np.full((len(events), 6), -1, np.int64)
    q = Queries(arena, guard, limit)
    previous_char = previous_bit = 0
    for i, event in enumerate(events):
        a, b, ba, bb = map(int, event[:4])
        if a < previous_char or ba < previous_bit or int(event[7]) != a-previous_char or int(event[8]) != ba-previous_bit:
            raise ValueError('B6g saved event order/gap differs')
        certify_event(arena, view, event)
        c = q.certificate(view, a, b)
        classes[i] = ('C', 'A', 'U').index(c['physical_class'])
        flags[i] = sum(1 << j for j, name in enumerate(core.FLAGS) if name in c['flags'])
        affine = c['affine']
        if affine and affine[0] == origin:
            lo, hi = affine[1]-char_base, affine[2]-char_base
            if not 0 <= lo < hi <= arena.size(source_view):
                raise ValueError('B6g affine event lies outside declared B23 origin')
            counterparts[i] = (lo, hi, arena.rank(source_view, lo), arena.rank(source_view, hi),
                               int(event[4]), int(event[5]))
        previous_char, previous_bit = b, bb
        if i % 256 == 0:
            guard()
    return dict(classes=classes, flags=flags, counterpart_keys=counterparts,
                expression_view=view, expression_support='unchanged-saved-event-char-columns',
                class_labels=['C', 'A', 'U'], flag_labels=list(core.FLAGS),
                query_states=q.states, response_rows_verified=len(events))


def counterparts(source_events, target_events, bound):
    """Exact selected-event counterpart, not ancestry equality or word equality."""
    if len(target_events) != len(bound['classes']) or bound['counterpart_keys'].shape != (len(target_events), 6):
        raise ValueError('B6g counterpart ledger row domain differs')
    source_index = {tuple(map(int, row[:6])): i for i, row in enumerate(source_events)}
    if len(source_index) != len(source_events):
        raise ValueError('B6g selected source event keys are not unique')
    indices = np.full(len(target_events), -1, np.int64)
    status = np.empty(len(target_events), np.uint8)
    for i, (kind, key) in enumerate(zip(bound['classes'], bound['counterpart_keys'])):
        # A is a complete expression, never an affine representative. A missing
        # selected B23 response is censored, not permission to join neighbours.
        if kind == 1:
            status[i] = 1
        elif kind == 2:
            status[i] = 2
        elif kind == 0:
            indices[i] = source_index.get(tuple(map(int, key)), -1)
            status[i] = 0 if indices[i] >= 0 else 3
        else:
            raise ValueError('B6g invalid event provenance class')
    return dict(indices=indices, status=status,
                labels=['exact-selected-counterpart', 'complete-noncopy-expression',
                        'unresolved-provenance', 'selection-or-phase-censored'],
                rows_preserved=len(target_events))
