"""Ordered occurrence provenance over exact graphs; no files or HSI constructors."""
from dataclasses import dataclass
import json

from . import operation_state_graph as graph


SCHEMA = 'hsi-ordered-provenance-v1'


class CapabilityLimit(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class View:
    kind: str
    content: int
    parents: tuple = ()
    data: tuple = ()


def natural(n):
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError('Expected a nonnegative 63-bit coordinate')
    return n


def rank(g, root, stop):
    """Observable rank at a structural boundary, including orphan parentheses."""
    if not 0 <= stop <= g.summaries[root].chars:
        raise ValueError('Structural rank outside content')
    bits = 0
    while stop:
        s = g.summaries[root]
        if stop == s.chars:
            return bits+s.bits
        tag, data = g.nodes[root]
        if tag == graph.CONCAT:
            a, b = data
            cut = g.summaries[a].chars
            if stop <= cut:
                root = a
            else:
                bits += g.summaries[a].bits
                stop -= cut
                root = b
        elif tag == graph.RUN:
            return bits+stop
        else:
            raise ValueError('Cannot split this structural atom')
    return bits


class Provenance:
    def __init__(self, content=None, max_nodes=250_000, guard=lambda: None):
        self.g = content if content is not None else graph.Graph()
        self.max_nodes, self.guard = max_nodes, guard
        self.views = [View('empty', 0)]
        self.cats, self.slices = {}, {}

    def _add(self, kind, content, parents=(), data=()):
        if len(self.views)+len(self.g.nodes) >= self.max_nodes:
            raise CapabilityLimit('provenance-node-ceiling')
        if len(self.views) % 1024 == 0:
            self.guard()
        self.views.append(View(kind, content, tuple(parents), tuple(data)))
        return len(self.views)-1

    def size(self, view):
        return self.g.summaries[self.views[view].content].chars

    def source(self, content, origin, char_base=0, bit_base=0):
        if not isinstance(origin, str) or not origin:
            raise ValueError('Source needs an explicit identity')
        s = self.g.summaries[content]
        natural(natural(char_base)+s.chars)
        natural(natural(bit_base)+s.bits)
        for i in self.g.order(content):
            tag, data = self.g.nodes[i]
            if tag == graph.OPAQUE or (tag == graph.RUN and data[1] not in (0, data[0])):
                raise ValueError('Exact provenance rejects opaque or mixed-run content')
        # Source occurrences are not interned by their content or identity.
        return self._add('source', content, data=(origin, char_base, bit_base))

    def literal(self, symbol, role, count=1):
        natural(count)
        if symbol not in ('0', '1', '(', ')') or count < 1 or not isinstance(role, str) or not role:
            raise ValueError('Invalid literal insertion')
        if symbol in '()' and count != 1:
            raise ValueError('Parenthesis literals are individual structural atoms')
        content = self.g.add(graph.RUN, (count, count*int(symbol == '1'))) if symbol in '01' else self.g.add(
            graph.OPEN if symbol == '(' else graph.CLOSE)
        return self._add('literal', content, data=(role,))

    def concat(self, a, b):
        if not self.size(a):
            return b
        if not self.size(b):
            return a
        if (a, b) not in self.cats:
            content = self.g.cat(self.views[a].content, self.views[b].content)
            self.cats[a, b] = self._add('concat', content, (a, b))
        return self.cats[a, b]

    def join(self, views):
        parts = [v for v in views if self.size(v)]
        while len(parts) > 1:
            parts = [self.concat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def slice(self, view, start, stop, kind='slice'):
        if kind not in ('slice', 'trim') or not 0 <= natural(start) <= natural(stop) <= self.size(view):
            raise ValueError('Invalid output-character slice')
        if start == stop:
            return 0
        if (start, stop) == (0, self.size(view)) and kind == 'slice':
            return view
        key = view, start, stop, kind
        if key not in self.slices:
            content = self.g.sub(self.views[view].content, start, stop)
            self.slices[key] = self._add(kind, content, (view,), (start, stop))
        return self.slices[key]

    def unknown(self, view, reason):
        if not isinstance(reason, str) or not reason:
            raise ValueError('Unknown provenance needs a reason')
        return self._add('unknown', self.views[view].content, data=(reason,))

    def prune(self, view, operation):
        if not isinstance(operation, str) or not operation:
            raise ValueError('A pass needs its operation identity')

        def visit(v, offset):
            node = self.views[v]
            tag, data = self.g.nodes[node.content]
            if tag != graph.CONCAT or not self.g.summaries[node.content].first:
                return v
            left, right = data
            x, y = self.g.summaries[left], self.g.summaries[right]
            a = visit(self.slice(v, 0, x.chars), offset)
            b = visit(self.slice(v, x.chars, x.chars+y.chars), offset+x.chars)
            # Eligibility and AND use INPUT summaries, never newly exposed parents.
            if x.last == '(' and y.first == ')' and x.tail+y.head:
                lo, hi = x.chars-x.tail-1, x.chars+y.head+1
                support = self.slice(v, lo, hi)
                value = int(x.tail_ones+y.head_ones == x.tail+y.head)
                atom = self.g.add(graph.RUN, (1, value))
                collapse = self._add('collapse', atom, (support,), (operation, offset+lo, offset+hi))
                return self.join((self.slice(a, 0, self.size(a)-x.tail-1), collapse,
                                  self.slice(b, y.head+1, self.size(b))))
            return self.concat(a, b)

        out = visit(view, 0)
        return self._add('pass', self.views[out].content, (view, out), (operation,))

    def hybrid(self, view, geometry, operation):
        outer, inner, overlap = geometry
        if any(type(n) is not int for n in geometry) or not 0 < overlap < inner or outer < 1:
            raise ValueError('Invalid historical geometry')
        pos, outputs, schedule, parents = 0, [], [], [view]
        output_pos = 0
        while pos < self.size(view):
            self.guard()
            end = min(pos+outer, self.size(view))
            block = self.slice(view, pos, end)
            content = self.views[block].content
            cut = (self.g.last_depth(content) or end-pos) if end-pos == outer else end-pos
            local = 0
            while local < cut:
                stop = min(local+inner, cut)
                chunk = self.slice(view, pos+local, pos+stop)
                name = f'{operation}/b{pos}/c{local}'
                before = self.prune(chunk, name)
                drop = overlap if local and self.size(before) > overlap else 0
                kept = self.slice(before, drop, self.size(before), 'trim') if drop else before
                schedule.append((pos, end, pos+cut, pos+local, pos+stop, drop,
                                 before, kept, output_pos, output_pos+self.size(kept)))
                output_pos += self.size(kept)
                parents.extend((before, kept))
                outputs.append(kept)
                local = stop-overlap if stop < cut else stop
            pos += cut
        out = self.join(outputs)
        return self._add('hybrid', self.views[out].content, (*parents, out),
                         (operation, outer, inner, overlap, tuple(schedule)))

    def certificate(self, view, start=0, stop=None, max_rows=250_000):
        """Ordered RLE atoms with recursively composed collapse parents."""
        stop = self.size(view) if stop is None else stop
        if not 0 <= natural(start) <= natural(stop) <= self.size(view):
            raise ValueError('Certificate query outside content')
        emitted = 0

        def leaves(content, lo, hi, char_offset=0):
            tag, data = self.g.nodes[content]
            if lo == hi:
                return
            if tag == graph.CONCAT:
                a, b = data
                cut = self.g.summaries[a].chars
                if lo < cut:
                    yield from leaves(a, lo, min(hi, cut), char_offset)
                if hi > cut:
                    yield from leaves(b, max(0, lo-cut), hi-cut, char_offset+cut)
            else:
                symbol = ('1' if data[1] else '0') if tag == graph.RUN else '(' if tag == graph.OPEN else ')'
                yield symbol, hi-lo, char_offset+lo

        def rows(v, lo, hi):
            nonlocal emitted
            n = self.views[v]
            if lo == hi:
                return []
            if n.kind in ('concat',):
                a, b = n.parents
                cut = self.size(a)
                return ((rows(a, lo, min(hi, cut)) if lo < cut else [])+
                        (rows(b, max(0, lo-cut), hi-cut) if hi > cut else []))
            if n.kind in ('slice', 'trim'):
                return rows(n.parents[0], n.data[0]+lo, n.data[0]+hi)
            if n.kind in ('pass', 'hybrid'):
                return rows(n.parents[-1], lo, hi)
            if n.kind == 'collapse':
                if (lo, hi) != (0, 1):
                    raise ValueError('A collapse output is indivisible')
                support = n.parents[0]
                result = [dict(kind='collapse', symbol=str(self.g.summaries[n.content].ones), count=1,
                    operation=n.data[0], input_chars=list(n.data[1:]),
                    parents=rows(support, 0, self.size(support)))]
            else:
                result = []
                for symbol, count, offset in leaves(n.content, lo, hi):
                    row = dict(kind='copied' if n.kind == 'source' else n.kind, symbol=symbol, count=count)
                    if n.kind == 'source':
                        row.update(origin=n.data[0], char_start=n.data[1]+offset,
                                   bit_start=n.data[2]+rank(self.g, n.content, offset))
                    elif n.kind == 'literal':
                        row['role'] = n.data[0]
                    elif n.kind == 'unknown':
                        row['reason'] = n.data[0]
                    else:
                        raise ValueError('Unsupported certificate view')
                    result.append(row)
            emitted += len(result)
            if emitted > max_rows:
                raise CapabilityLimit('certificate-row-ceiling')
            if emitted % 1024 == 0:
                self.guard()
            return result

        atoms = rows(view, start, stop)
        if sum(r['count'] for r in atoms) != stop-start:
            raise AssertionError('Ordered certificate omitted output characters')
        return dict(query_chars=[start, stop], query_bits=[rank(self.g, self.views[view].content, start),
                    rank(self.g, self.views[view].content, stop)], atoms=atoms, emitted_rows=emitted)

    def encode(self, roots, max_bytes=32 << 20):
        value = dict(schema=SCHEMA, graph_root=self.g.root, graph=self.g.nodes,
                     views=[dict(kind=n.kind, content=n.content, parents=n.parents, data=n.data) for n in self.views],
                     roots=list(roots))
        payload = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        if len(payload) > max_bytes:
            raise CapabilityLimit('provenance-byte-ceiling')
        return payload


def freeze(value):
    return tuple(freeze(x) for x in value) if isinstance(value, list) else value


def decode(payload, max_bytes=32 << 20, max_nodes=250_000):
    if not isinstance(payload, bytes) or len(payload) > max_bytes:
        raise ValueError('Invalid provenance bytes/size')
    value = json.loads(payload)
    if set(value) != {'schema', 'graph_root', 'graph', 'views', 'roots'} or value['schema'] != SCHEMA:
        raise ValueError('Unknown provenance schema')
    if len(value['graph'])+len(value['views']) >= max_nodes:
        raise ValueError('Provenance node ceiling')
    g = graph.Graph()
    if not value['graph'] or value['graph'][0] != [graph.EMPTY, None]:
        raise ValueError('Expected canonical empty content')
    for tag, data in value['graph'][1:]:
        data = freeze(data)
        if tag not in (graph.OPEN, graph.CLOSE, graph.RUN, graph.CONCAT):
            raise ValueError('Provenance requires exact content records')
        if tag == graph.RUN and (data[1] not in (0, data[0]) or data[0] < 1):
            raise ValueError('Mixed or empty content run')
        g.add(tag, data)
    g.cats = {data: i for i, (tag, data) in enumerate(g.nodes) if tag == graph.CONCAT}
    if type(value['graph_root']) is not int or not 0 <= value['graph_root'] < len(g.nodes):
        raise ValueError('Invalid graph root')
    g.root = value['graph_root']
    p = Provenance(g, max_nodes)
    p.views = []
    for i, item in enumerate(value['views']):
        if set(item) != {'kind', 'content', 'parents', 'data'}:
            raise ValueError('Unknown view fields')
        n = View(item['kind'], item['content'], freeze(item['parents']), freeze(item['data']))
        arity = {'empty': 0, 'source': 0, 'literal': 0, 'unknown': 0,
                 'concat': 2, 'slice': 1, 'trim': 1, 'collapse': 1, 'pass': 2}
        if (n.kind not in (*arity, 'hybrid') or type(n.content) is not int or not 0 <= n.content < len(g.nodes)
                or any(type(x) is not int or not 0 <= x < i for x in n.parents)
                or (n.kind in arity and len(n.parents) != arity[n.kind])
                or (n.kind == 'hybrid' and len(n.parents) < 2)):
            raise ValueError('Invalid or forward provenance parent')
        p.views.append(n)
        if n.kind == 'concat':
            p.cats[n.parents] = i
        if n.kind in ('slice', 'trim'):
            if len(n.data) != 2 or not 0 <= natural(n.data[0]) < natural(n.data[1]) <= p.size(n.parents[0]):
                raise ValueError('Invalid provenance slice')
            p.slices[n.parents[0], *n.data, n.kind] = i
        if n.kind == 'source':
            if len(n.data) != 3 or not isinstance(n.data[0], str) or not n.data[0]:
                raise ValueError('Invalid source identity')
            natural(natural(n.data[1])+p.size(i))
            natural(natural(n.data[2])+g.summaries[n.content].bits)
    if not p.views or p.views[0] != View('empty', 0):
        raise ValueError('Invalid empty view')
    roots = value['roots']
    if not roots or any(type(x) is not int or not 0 <= x < len(p.views) for x in roots):
        raise ValueError('Invalid provenance roots')
    if p.encode(roots, max_bytes) != payload:
        raise ValueError('Noncanonical provenance encoding')
    return p, roots
