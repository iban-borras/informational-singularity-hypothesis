"""Demanded ordered ancestry with shared relative prune templates; no I/O."""
from dataclasses import dataclass
import json

from . import operation_state_graph as graph
from .ordered_provenance import CapabilityLimit, Provenance, View, natural, rank


SCHEMA = 'hsi-interval-provenance-v1'


@dataclass(frozen=True, slots=True)
class Template:
    input: int
    output: int
    parts: tuple


class Demand(Provenance):
    def __init__(self, content=None, max_nodes=250_000, guard=lambda: None):
        super().__init__(content, max_nodes, guard)
        self.templates, self.template_ids = [], {}
        self.last_query_stats = {}

    def check_size(self):
        if len(self.g.nodes)+len(self.views)+len(self.templates) >= self.max_nodes:
            raise CapabilityLimit('interval-node-ceiling')
        self.guard()

    def _add(self, kind, content, parents=(), data=()):
        self.check_size()
        if len(self.g.nodes)+len(self.views)+len(self.templates)+1 >= self.max_nodes:
            raise CapabilityLimit('interval-node-ceiling')
        return super()._add(kind, content, parents, data)

    def template(self, content):
        if content in self.template_ids:
            return self.template_ids[content]
        self.check_size()
        tag, data = self.g.nodes[content]
        s = self.g.summaries[content]
        if tag != graph.CONCAT or not s.first:
            output, parts = content, (('copy', 0, s.chars),) if s.chars else ()
        else:
            left, right = data
            x, y = self.g.summaries[left], self.g.summaries[right]
            a, b = self.template(left), self.template(right)
            la, lb = (self.g.summaries[self.templates[t].output].chars for t in (a, b))
            if x.last == '(' and y.first == ')' and x.tail+y.head:
                lo, hi = x.chars-x.tail-1, x.chars+y.head+1
                bit = int(x.tail_ones+y.head_ones == x.tail+y.head)
                al, bl = la-x.tail-1, y.head+1
                parts = (('child', a, 0, al, 0), ('collapse', bit, lo, hi),
                         ('child', b, bl, lb, x.chars))
                output = self.g.join((self.g.sub(self.templates[a].output, 0, al),
                    self.g.add(graph.RUN, (1, bit)), self.g.sub(self.templates[b].output, bl, lb)))
            else:
                parts = (('child', a, 0, la, 0), ('child', b, 0, lb, x.chars))
                output = self.g.cat(self.templates[a].output, self.templates[b].output)
        index = len(self.templates)
        self.templates.append(Template(content, output, parts))
        self.template_ids[content] = index
        self.check_size()
        return index

    def prune(self, view, operation):
        if not isinstance(operation, str) or not operation:
            raise ValueError('A pass needs its operation identity')
        template = self.template(self.views[view].content)
        return self._add('pass', self.templates[template].output, (view,), (operation, template))

    def hybrid(self, view, geometry, operation):
        if (len(geometry) != 3 or any(type(n) is not int for n in geometry)
                or not 0 < geometry[2] < geometry[1] or geometry[0] < 1
                or not isinstance(operation, str) or not operation):
            raise ValueError('Invalid historical H declaration')
        outer, inner, overlap = geometry
        content = self.views[view].content
        size, pos, output_pos, outputs, schedule = self.size(view), 0, 0, [], []
        while pos < size:
            self.check_size()
            end = min(pos+outer, size)
            block = self.g.sub(content, pos, end)
            cut = (self.g.last_depth(block) or end-pos) if end-pos == outer else end-pos
            local = 0
            while local < cut:
                self.check_size()
                stop = min(local+inner, cut)
                template = self.template(self.g.sub(content, pos+local, pos+stop))
                before = self.templates[template].output
                length = self.g.summaries[before].chars
                drop = overlap if local and length > overlap else 0
                outputs.append(self.g.sub(before, drop, length))
                schedule.append((pos, end, pos+cut, pos+local, pos+stop, drop,
                                 template, output_pos, output_pos+length-drop))
                output_pos += length-drop
                local = stop-overlap if stop < cut else stop
            pos += cut
        return self._add('hybrid', self.g.join(outputs), (view,),
                         (operation, outer, inner, overlap, tuple(schedule)))

    def routes(self, index, lo, hi, offset=0):
        t = self.templates[index]
        if not 0 <= lo <= hi <= self.g.summaries[t.output].chars:
            raise ValueError('Template output query outside domain')
        if lo == hi:
            return
        self.last_query_stats['template_fragments'] += 1
        cursor = 0
        for part in t.parts:
            kind = part[0]
            length = part[3]-part[2] if kind == 'child' else part[2]-part[1] if kind == 'copy' else 1
            a, b = max(lo, cursor), min(hi, cursor+length)
            if a < b:
                if kind == 'child':
                    yield from self.routes(part[1], part[2]+a-cursor, part[2]+b-cursor, offset+part[4])
                elif kind == 'copy':
                    yield ('copy', offset+part[1]+a-cursor, offset+part[1]+b-cursor)
                else:
                    yield ('collapse', part[1], offset+part[2], offset+part[3])
            cursor += length

    def certificate(self, view, start=0, stop=None, max_rows=250_000):
        stop = self.size(view) if stop is None else stop
        if not 0 <= natural(start) <= natural(stop) <= self.size(view):
            raise ValueError('Demand query outside content')
        self.last_query_stats = dict(template_fragments=0, collapse_parent_chars=0)
        emitted = 0

        def account(result):
            nonlocal emitted
            emitted += len(result)
            if emitted > max_rows:
                raise CapabilityLimit('interval-certificate-row-ceiling')
            if emitted % 256 == 0:
                self.guard()
            return result

        def leaves(content, lo, hi, offset=0):
            if lo == hi:
                return
            tag, data = self.g.nodes[content]
            if tag == graph.CONCAT:
                a, b = data
                cut = self.g.summaries[a].chars
                if lo < cut:
                    yield from leaves(a, lo, min(hi, cut), offset)
                if hi > cut:
                    yield from leaves(b, max(0, lo-cut), hi-cut, offset+cut)
            else:
                symbol = ('1' if data[1] else '0') if tag == graph.RUN else '(' if tag == graph.OPEN else ')'
                yield symbol, hi-lo, offset+lo

        def transformed(parent, template, lo, hi, operation, shift=0):
            result = []
            for route in self.routes(template, lo, hi):
                if route[0] == 'copy':
                    result.extend(rows(parent, shift+route[1], shift+route[2]))
                else:
                    _, bit, a, b = route
                    self.last_query_stats['collapse_parent_chars'] += b-a
                    parents = rows(parent, shift+a, shift+b)
                    result.extend(account([dict(kind='collapse', symbol=str(bit), count=1,
                        operation=operation, input_chars=[a, b], parents=parents)]))
            return result

        def rows(v, lo, hi):
            if lo == hi:
                return []
            n = self.views[v]
            if n.kind == 'concat':
                a, b = n.parents
                cut = self.size(a)
                return ((rows(a, lo, min(hi, cut)) if lo < cut else [])+
                        (rows(b, max(0, lo-cut), hi-cut) if hi > cut else []))
            if n.kind in ('slice', 'trim'):
                return rows(n.parents[0], n.data[0]+lo, n.data[0]+hi)
            if n.kind == 'pass':
                return transformed(n.parents[0], n.data[1], lo, hi, n.data[0])
            if n.kind == 'hybrid':
                result = []
                operation = n.data[0]
                for pos, end, cut, a, b, drop, template, out_a, out_b in n.data[4]:
                    if max(lo, out_a) < min(hi, out_b):
                        result.extend(transformed(n.parents[0], template,
                            drop+max(lo, out_a)-out_a, drop+min(hi, out_b)-out_a,
                            f'{operation}/b{pos}/c{a-pos}', a))
                return result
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
                    raise ValueError('Unsupported demanded history')
                result.extend(account([row]))
            return result

        atoms = rows(view, start, stop)
        if sum(r['count'] for r in atoms) != stop-start:
            raise AssertionError('Demand omitted output characters')
        return dict(query_chars=[start, stop], query_bits=[rank(self.g, self.views[view].content, start),
                    rank(self.g, self.views[view].content, stop)], atoms=atoms, emitted_rows=emitted)

    def encode(self, roots, max_bytes=32 << 20):
        self.check_size()
        value = dict(schema=SCHEMA, graph_root=self.g.root, graph=self.g.nodes,
            views=[dict(kind=n.kind, content=n.content, parents=n.parents, data=n.data) for n in self.views],
            templates=[dict(input=t.input, output=t.output, parts=t.parts) for t in self.templates], roots=list(roots))
        payload = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        if len(payload) > max_bytes:
            raise CapabilityLimit('interval-codec-byte-ceiling')
        return payload


def decode(payload, max_bytes=32 << 20, max_nodes=250_000):
    if not isinstance(payload, bytes) or len(payload) > max_bytes:
        raise ValueError('Interval codec byte ceiling')
    value = json.loads(payload)
    if set(value) != {'schema', 'graph_root', 'graph', 'views', 'templates', 'roots'} or value['schema'] != SCHEMA:
        raise ValueError('Unknown interval codec')
    if len(value['graph'])+len(value['views'])+len(value['templates']) >= max_nodes:
        raise ValueError('Interval codec node ceiling')
    g = graph.Graph()
    if not value['graph'] or value['graph'][0] != [graph.EMPTY, None]:
        raise ValueError('Invalid empty content')
    for tag, data in value['graph'][1:]:
        if tag not in (graph.OPEN, graph.CLOSE, graph.RUN, graph.CONCAT):
            raise ValueError('Interval codec requires exact content')
        if tag == graph.RUN and (len(data) != 2 or data[1] not in (0, data[0]) or not 0 < natural(data[0])):
            raise ValueError('Invalid exact content run')
        g.add(tag, tuple(data) if isinstance(data, list) else data)
    def index(i, stop):
        return type(i) is int and 0 <= i < stop
    if not index(value['graph_root'], len(g.nodes)):
        raise ValueError('Invalid content root')
    g.root = value['graph_root']
    g.cats = {data: i for i, (tag, data) in enumerate(g.nodes) if tag == graph.CONCAT}
    p = Demand(g, max_nodes)
    for i, t in enumerate(value['templates']):
        if set(t) != {'input', 'output', 'parts'} or any(not index(t[k], len(g.nodes)) for k in ('input', 'output')):
            raise ValueError('Invalid template content')
        for part in t['parts']:
            if (not part or part[0] not in ('copy', 'collapse', 'child')
                    or len(part) != {'copy': 3, 'collapse': 4, 'child': 5}[part[0]]
                    or any(type(x) is not int or x < 0 for x in part[1:])
                    or (part[0] == 'child' and not index(part[1], i))):
                raise ValueError('Invalid or forward template part')
        p.templates.append(Template(t['input'], t['output'], tuple(map(tuple, t['parts']))))
        p.template_ids[t['input']] = i
    p.views = []
    for i, n in enumerate(value['views']):
        arities = {'empty': 0, 'source': 0, 'literal': 0, 'unknown': 0, 'concat': 2,
                   'slice': 1, 'trim': 1, 'pass': 1, 'hybrid': 1}
        if (set(n) != {'kind', 'content', 'parents', 'data'} or n['kind'] not in arities
                or len(n['parents']) != arities[n['kind']] or not index(n['content'], len(g.nodes))
                or any(not index(x, i) for x in n['parents'])):
            raise ValueError('Invalid or forward interval view')
        data = tuple(tuple(map(tuple, x)) if isinstance(x, list) and x and isinstance(x[0], list) else x for x in n['data'])
        p.views.append(View(n['kind'], n['content'], tuple(n['parents']), data))
        if n['kind'] == 'concat':
            p.cats[tuple(n['parents'])] = i
        if n['kind'] in ('slice', 'trim'):
            if len(data) != 2 or not 0 <= natural(data[0]) < natural(data[1]) <= p.size(n['parents'][0]):
                raise ValueError('Invalid interval slice')
            p.slices[n['parents'][0], *data, n['kind']] = i
        if n['kind'] == 'source':
            if len(data) != 3 or not isinstance(data[0], str) or not data[0]:
                raise ValueError('Invalid interval source')
            natural(natural(data[1])+p.size(i))
            natural(natural(data[2])+g.summaries[n['content']].bits)
        if n['kind'] == 'pass' and (len(data) != 2 or not index(data[1], len(p.templates))):
            raise ValueError('Invalid pass template')
    if not p.views or p.views[0] != View('empty', 0):
        raise ValueError('Invalid empty interval view')
    roots = value['roots']
    if not roots or any(not index(x, len(p.views)) for x in roots) or p.encode(roots, max_bytes) != payload:
        raise ValueError('Invalid roots or noncanonical interval codec')
    return p, roots
