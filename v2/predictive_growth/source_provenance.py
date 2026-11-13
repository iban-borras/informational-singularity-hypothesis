"""Retained-source adapter and exact fragment witnesses; no raw snapshot reads."""
import time

from . import operation_state_graph as graph
from . import interval_provenance as interval
from .ordered_provenance import CapabilityLimit, rank


MAX_NODES = 8_000_000
MAX_BYTES = 512 << 20
MAX_RECORDS = 1_000_000
GEOMETRY = (30_000_000_000, 500_000_000, 10_000)


class PeriodicGuard:
    """Keep cheap deadline checks hot; sample process RSS at bounded intervals."""
    def __init__(self, budget, interval_seconds=.25, process_limit=4 << 30):
        self.budget, self.interval, self.process_limit = budget, interval_seconds, process_limit
        self.next_sample, self.calls, self.samples = 0., 0, 0

    def __call__(self):
        self.calls += 1
        if self.budget.elapsed > self.budget.seconds:
            raise CapabilityLimit('active-time-ceiling')
        now = time.monotonic()
        if now >= self.next_sample:
            rss = self.budget.sample()
            self.samples += 1
            self.next_sample = now+self.interval
            if rss > self.process_limit:
                raise CapabilityLimit('sequential-process-rss-ceiling')


class Equality:
    """Search an exact, postordered split proof, not a probabilistic word hash."""
    def __init__(self, left, right, guard=lambda: None, records=None, limit=MAX_RECORDS):
        self.graphs, self.guard, self.limit = (left, right), guard, limit
        self.records = list(records or [])
        self.memo = {(tuple(r['left']), tuple(r['right'])): i for i, r in enumerate(self.records)}
        self.intern, self.ids = {}, [[], []]

    def refresh(self):
        for side, g in enumerate(self.graphs):
            ids = self.ids[side]
            for i in range(len(ids), len(g.nodes)):
                if i % 4096 == 0:
                    self.guard()
                tag, data = g.nodes[i]
                if tag == graph.CONCAT:
                    s = g.summaries[i]
                    key = (graph.RUN, s.bits, s.ones) if s.chars == s.bits and s.ones in (0, s.bits) else (
                        tag, ids[data[0]], ids[data[1]])
                elif tag == graph.RUN:
                    if data[1] not in (0, data[0]):
                        raise ValueError('Mixed exact-source run')
                    key = (tag, *data)
                elif tag in (graph.EMPTY, graph.OPEN, graph.CLOSE):
                    key = (tag,)
                else:
                    raise ValueError('Opaque source equality is not supported')
                ids.append(self.intern.setdefault(key, len(self.intern)))

    def norm(self, f):
        side, node, lo, hi = f
        g = self.graphs[side]
        if not 0 <= lo <= hi <= g.summaries[node].chars:
            raise ValueError('Equality fragment outside content')
        while g.nodes[node][0] == graph.CONCAT and lo < hi:
            a, b = g.nodes[node][1]
            cut = g.summaries[a].chars
            if hi <= cut:
                node = a
            elif lo >= cut:
                node, lo, hi = b, lo-cut, hi-cut
            else:
                break
        return side, node, lo, hi

    def prove(self, left, right):
        self.refresh()
        return self._prove(self.norm(left), self.norm(right))

    def _prove(self, a, b):
        if a[3]-a[2] != b[3]-b[2]:
            raise ValueError('Unequal fragment lengths')
        key = a, b
        if key in self.memo:
            return self.memo[key]
        self.guard()
        ga, gb = (self.graphs[f[0]] for f in (a, b))
        sa, sb = ga.summaries[a[1]], gb.summaries[b[1]]
        n = a[3]-a[2]
        children = []
        if not n:
            kind = 'empty'
        elif (a[2] == b[2] == 0 and a[3] == sa.chars and b[3] == sb.chars
              and self.ids[a[0]][a[1]] == self.ids[b[0]][b[1]]):
            kind = 'structure'
        elif (sa.chars == sa.bits and sb.chars == sb.bits and sa.ones in (0, sa.bits)
              and sb.ones in (0, sb.bits) and bool(sa.ones) == bool(sb.ones)):
            kind = 'run'
        else:
            cuts = []
            for f, g in ((a, ga), (b, gb)):
                tag, data = g.nodes[f[1]]
                if tag == graph.CONCAT:
                    cut = g.summaries[data[0]].chars-f[2]
                    if 0 < cut < n:
                        cuts.append(cut)
            if not cuts:
                raise ValueError('Ordered source content differs')
            cut = min(cuts)
            for lo, hi in ((0, cut), (cut, n)):
                children.append(self._prove(self.norm((*a[:2], a[2]+lo, a[2]+hi)),
                                            self.norm((*b[:2], b[2]+lo, b[2]+hi))))
            kind = 'split'
        if len(self.records) >= self.limit:
            raise CapabilityLimit('equality-proof-record-ceiling')
        out = len(self.records)
        self.records.append(dict(left=a, right=b, kind=kind, children=children))
        self.memo[key] = out
        return out


def start(source, origin, guard=lambda: None, max_nodes=MAX_NODES):
    p = interval.Demand(source, max_nodes=max_nodes, guard=guard)
    s = p.source(source.root, origin)
    base = p.concat(s, p.literal('0', 'B24/base/state-bit'))
    frame = p.join((p.literal('(', 'B24/frame/open'), base,
                    p.literal(')', 'B24/frame/close'), p.literal('1', 'B24/frame/state-bit')))
    return p, s, base, frame


def query_inventory(partition):
    """Fixed interface queries, including duplicate/empty supports; no selection."""
    result = []
    for row in partition:
        n, frame = row['chars'], row['frame']
        mid = n//2
        for label, lo, hi in (('whole', 0, n), ('left', 0, mid), ('right', mid, n),
                ('empty', 0, 0), ('head', 0, min(3, n)), ('tail', max(0, n-3), n),
                ('middle', mid, min(mid+1, n)), ('empty-end', n, n)):
            result.append(dict(id=f'F{frame:02d}/{label}', frame=frame, query_chars=[lo, hi]))
    return result


def closure(p, view, lo, hi):
    """A closed denotational dependency, never a truncated list of parent leaves."""
    content = p.views[view].content
    if not 0 <= lo <= hi <= p.size(view):
        raise ValueError('Query outside bound view')
    return dict(schema='hsi-source-closed-query-v1', view=view, query_chars=[lo, hi],
                query_bits=[rank(p.g, content, lo), rank(p.g, content, hi)],
                parent_semantics='complete-ordered-interval-DAG',
                leaf_materialization='not-requested')


def frontier(p, view, lo, hi):
    """Expose ordered source interfaces; leave complete prune parents as DAG references."""
    rows, pending = [], [(view, lo, hi)]
    while pending:
        v, start, stop = pending.pop()
        if start == stop:
            continue
        n = p.views[v]
        if n.kind == 'concat':
            left, right = n.parents
            cut = p.size(left)
            if stop > cut:
                pending.append((right, max(0, start-cut), stop-cut))
            if start < cut:
                pending.append((left, start, min(stop, cut)))
            continue
        if n.kind in ('slice', 'trim'):
            pending.append((n.parents[0], n.data[0]+start, n.data[0]+stop))
            continue
        if n.kind in ('source', 'literal', 'unknown'):
            row = dict(kind=n.kind, view=v, chars=[start, stop])
            if n.kind == 'source':
                row.update(origin=n.data[0], source_chars=[n.data[1]+start, n.data[1]+stop],
                    source_bits=[n.data[2]+rank(p.g, n.content, x) for x in (start, stop)])
            else:
                row['role' if n.kind == 'literal' else 'reason'] = n.data[0]
            rows.append(row)
        elif n.kind == 'pass':
            rows.append(dict(kind='template-interval', view=v, parent=n.parents[0], operation=n.data[0],
                             template=n.data[1], template_output=[start, stop], input_shift=0))
        elif n.kind == 'hybrid':
            for pos, end, cut, a, b, drop, tid, out_a, out_b in n.data[4]:
                l, r = max(start, out_a), min(stop, out_b)
                if l < r:
                    rows.append(dict(kind='template-interval', view=v, parent=n.parents[0],
                        operation=f'{n.data[0]}/b{pos}/c{a-pos}', template=tid,
                        template_output=[drop+l-out_a, drop+r-out_a], input_shift=a))
        else:
            raise ValueError('Unknown source interface kind')
        if len(rows) > MAX_RECORDS:
            raise CapabilityLimit('query-frontier-record-ceiling')
        p.guard()
    return rows
