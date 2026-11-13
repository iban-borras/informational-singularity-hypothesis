"""Independent interval-codec replay: standard library and literal oracle only."""
import json

from .ordered_provenance_oracle import (LIMIT, expected, expand_atoms, hybrid, norm,
    prune, prune_rle, rle_slice, source)


def queries(a, b):
    mid = (a+b)//2
    return [('primary', a, b), ('left', a, mid), ('right', mid, b), ('empty', a, a),
            ('head', a, min(a+3, b)), ('tail', max(a, b-3), b),
            ('middle', mid, min(mid+1, b)), ('empty-end', b, b)]


def compact(routes):
    result = []
    for route in routes:
        if route[0] == 'copy' and route[1] == route[2]:
            continue
        if result and result[-1][0] == route[0] == 'copy' and result[-1][2] == route[1]:
            result[-1] = ('copy', result[-1][1], route[2])
        else:
            result.append(tuple(route))
    return result


def mapping(parts):
    if sum(n if c in '()' else 1 for c, n in parts) > LIMIT:
        raise ValueError('Independent structural mapping limit')
    units = [pair for c, n in parts for pair in ([(c, 1)]*n if c in '()' else [(c, n)])]
    result, i, offset = [], 0, 0
    while i < len(units):
        c, n = units[i]
        j, length, ones = i+1, 1, True
        if c == '(':
            while j < len(units) and units[j][0] in '01':
                length += units[j][1]
                ones = ones and units[j][0] == '1'
                j += 1
            if j > i+1 and j < len(units) and units[j][0] == ')':
                length += 1
                result.append(('collapse', int(ones), offset, offset+length))
                i, offset = j+1, offset+length
                continue
        result.append(('copy', offset, offset+n))
        i, offset = i+1, offset+n
    return compact(result)


def selected(routes, a, b):
    cursor = 0
    for r in routes:
        length = r[2]-r[1] if r[0] == 'copy' else 1
        lo, hi = max(a, cursor), min(b, cursor+length)
        if lo < hi:
            yield ('copy', r[1]+lo-cursor, r[1]+hi-cursor) if r[0] == 'copy' else r
        cursor += length


class Reader:
    def __init__(self, payload):
        if len(payload) > 32 << 20:
            raise ValueError('Independent interval byte ceiling')
        self.value = v = json.loads(payload)
        if set(v) != {'schema', 'graph', 'graph_root', 'views', 'templates', 'roots'} or v['schema'] != 'hsi-interval-provenance-v1':
            raise ValueError('Unknown interval schema')
        if sum(len(v[k]) for k in ('graph', 'views', 'templates')) >= 250_000 or not v['graph'] or v['graph'][0] != [0, None]:
            raise ValueError('Independent interval node domain')
        self.sizes, self.bits, self.cache, self.maps, self.words = [], [], {}, [], {}
        for i, (tag, data) in enumerate(v['graph']):
            if tag == 0 and i == 0 and data is None:
                n, bits = 0, 0
            elif tag in (1, 2) and data is None:
                n, bits = 1, 0
            elif tag == 3 and len(data) == 2 and all(type(x) is int for x in data) and 0 < data[0] < 2**63 and data[1] in (0, data[0]):
                n, bits = data[0], data[0]
            elif tag == 5 and len(data) == 2 and all(self.index(x, i) for x in data):
                n, bits = sum(self.sizes[x] for x in data), sum(self.bits[x] for x in data)
            else:
                raise ValueError('Invalid exact interval graph')
            if not 0 <= bits <= n < 2**63:
                raise ValueError('Interval graph overflow')
            self.sizes.append(n); self.bits.append(bits)
        if not self.index(v['graph_root'], len(self.sizes)):
            raise ValueError('Invalid graph root')
        for i, t in enumerate(v['templates']):
            if set(t) != {'input', 'output', 'parts'} or any(not self.index(t[k], len(self.sizes)) for k in ('input', 'output')):
                raise ValueError('Invalid template records')
            routes = []
            for part in t['parts']:
                if not part or part[0] not in ('child', 'copy', 'collapse') or len(part) != {'child': 5, 'copy': 3, 'collapse': 4}[part[0]]:
                    raise ValueError('Invalid template part')
                if any(type(x) is not int or x < 0 for x in part[1:]):
                    raise ValueError('Invalid template coordinates')
                if part[0] == 'child':
                    _, child, a, b, offset = part
                    if not self.index(child, i) or not 0 <= a <= b <= self.sizes[v['templates'][child]['output']]:
                        raise ValueError('Forward/outside template child')
                    for r in selected(self.maps[child], a, b):
                        routes.append(('copy', r[1]+offset, r[2]+offset) if r[0] == 'copy' else
                                      ('collapse', r[1], r[2]+offset, r[3]+offset))
                else:
                    routes.append(tuple(part))
            routes = compact(routes)
            if routes != mapping(self.rle(t['input'])) or self.rle(t['output']) != prune_rle(self.rle(t['input'])):
                raise ValueError('Independent relative template mapping differs')
            self.maps.append(routes)
        for i, n in enumerate(v['views']):
            self.check_view(i, n)
        if not v['roots'] or any(not self.index(x, len(v['views'])) for x in v['roots']):
            raise ValueError('Invalid demanded roots')
        if (json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode() != payload:
            raise ValueError('Noncanonical interval codec')

    @staticmethod
    def index(x, n):
        return type(x) is int and 0 <= x < n

    def rle(self, index):
        if index not in self.cache:
            tag, data = self.value['graph'][index]
            if tag == 5:
                result = norm(self.rle(data[0])+self.rle(data[1]))
            else:
                result = [] if tag == 0 else [('1' if data[1] else '0', data[0])] if tag == 3 else [('(' if tag == 1 else ')', 1)]
            if len(result) > LIMIT:
                raise ValueError('Independent RLE record ceiling')
            self.cache[index] = result
        return self.cache[index]

    def text(self, content):
        if self.sizes[content] > LIMIT:
            raise ValueError('Literal H verification limit; no expansion fallback')
        return ''.join(c*n for c, n in self.rle(content))

    def check_view(self, i, n):
        arities = {'empty': 0, 'source': 0, 'literal': 0, 'unknown': 0, 'concat': 2,
                   'slice': 1, 'trim': 1, 'pass': 1, 'hybrid': 1}
        if (set(n) != {'kind', 'content', 'parents', 'data'} or n['kind'] not in arities
                or not self.index(n['content'], len(self.sizes)) or len(n['parents']) != arities[n['kind']]
                or any(not self.index(x, i) for x in n['parents'])):
            raise ValueError('Invalid/forward demanded view')
        kind, content, parents, data = (n[k] for k in ('kind', 'content', 'parents', 'data'))
        pc = [self.value['views'][p]['content'] for p in parents]
        target = None
        if kind == 'empty':
            if i or content or parents or data:
                raise ValueError('Invalid empty demand')
        elif kind == 'source':
            if len(data) != 3 or not isinstance(data[0], str) or not data[0] or any(type(x) is not int or x < 0 for x in data[1:]):
                raise ValueError('Invalid demanded source')
            if data[1]+self.sizes[content] >= 2**63 or data[2]+self.bits[content] >= 2**63:
                raise ValueError('Source coordinate overflow')
        elif kind in ('literal', 'unknown'):
            if len(data) != 1 or not isinstance(data[0], str) or not data[0]:
                raise ValueError('Invalid insertion/unknown')
            if kind == 'literal' and len(self.rle(content)) != 1:
                raise ValueError('Invalid literal content')
        elif kind == 'concat':
            if data:
                raise ValueError('Invalid concat data')
            target = norm(self.rle(pc[0])+self.rle(pc[1]))
        elif kind in ('slice', 'trim'):
            if len(data) != 2 or any(type(x) is not int for x in data) or not 0 <= data[0] < data[1] <= self.sizes[pc[0]]:
                raise ValueError('Invalid demanded slice')
            target = rle_slice(self.rle(pc[0]), *data)
        elif kind == 'pass':
            if len(data) != 2 or not isinstance(data[0], str) or not data[0] or not self.index(data[1], len(self.maps)):
                raise ValueError('Invalid pass declaration')
            t = self.value['templates'][data[1]]
            if t['input'] != pc[0] or t['output'] != content:
                raise ValueError('Pass template binding differs')
            target = prune_rle(self.rle(pc[0]))
        else:
            if len(data) != 5 or not isinstance(data[0], str) or not data[0] or any(type(x) is not int for x in data[1:4]) or not 0 < data[3] < data[2] or data[1] < 1:
                raise ValueError('Invalid H declaration')
            operation, outer, inner, overlap, schedule = data
            word, declared = hybrid(source(self.text(pc[0]), 'dispatch-check'), (outer, inner, overlap), operation)
            if any(len(row) != 9 or any(type(x) is not int or x < 0 for x in row) for row in schedule):
                raise ValueError('Invalid H witness')
            if [row[:6]+row[7:] for row in schedule] != declared:
                raise ValueError('Independent historical H dispatch differs')
            for row in schedule:
                if not self.index(row[6], len(self.maps)):
                    raise ValueError('H template missing')
                t = self.value['templates'][row[6]]
                if self.rle(t['input']) != rle_slice(self.rle(pc[0]), row[3], row[4]):
                    raise ValueError('H template input differs')
            target = norm((t['symbol'], 1) for t in word)
        if target is not None and self.rle(content) != target:
            raise ValueError('Independent demanded view value differs')

    def word(self, index):
        if index not in self.words:
            n = self.value['views'][index]
            kind, content, parents, data = (n[k] for k in ('kind', 'content', 'parents', 'data'))
            self.text(content)  # Explicit ceiling before any literal materialization.
            if kind == 'concat':
                result = self.word(parents[0])+self.word(parents[1])
            elif kind in ('slice', 'trim'):
                result = self.word(parents[0])[data[0]:data[1]]
            elif kind == 'pass':
                result = prune(self.word(parents[0]), data[0])
            elif kind == 'hybrid':
                result, _ = hybrid(self.word(parents[0]), data[1:4], data[0])
            elif kind == 'source':
                result = source(self.text(content), *data)
            elif kind == 'empty':
                result = []
            else:
                field = 'role' if kind == 'literal' else 'reason'
                result = [dict(kind=kind, symbol=c, **{field: data[0]}) for c in self.text(content)]
            self.words[index] = result
        return self.words[index]

    def replay(self, index, a, b, budget=None):
        budget = [0] if budget is None else budget
        n = self.value['views'][index]
        kind, content, parents, data = (n[k] for k in ('kind', 'content', 'parents', 'data'))
        if not 0 <= a <= b <= self.sizes[content]:
            raise ValueError('Independent query outside view')
        if a == b:
            return []
        if self.sizes[content] <= LIMIT:
            return self.word(index)[a:b]
        budget[0] += b-a
        if budget[0] > 16*LIMIT:
            raise ValueError('Independent dependency closure limit')
        if kind == 'concat':
            cut = self.sizes[self.value['views'][parents[0]]['content']]
            return ((self.replay(parents[0], a, min(b, cut), budget) if a < cut else [])+
                    (self.replay(parents[1], max(0, a-cut), b-cut, budget) if b > cut else []))
        if kind in ('slice', 'trim'):
            return self.replay(parents[0], a+data[0], b+data[0], budget)
        if kind == 'pass':
            pc = self.value['views'][parents[0]]['content']
            out = []
            # Deliberately ignore the producer's templates when replaying ancestry.
            for r in selected(mapping(self.rle(pc)), a, b):
                if r[0] == 'copy':
                    out.extend(self.replay(parents[0], r[1], r[2], budget))
                else:
                    out.append(dict(kind='collapse', symbol=str(r[1]), operation=data[0],
                                    input_chars=list(r[2:]), parents=self.replay(parents[0], r[2], r[3], budget)))
            return out
        if kind == 'hybrid':
            pc = self.value['views'][parents[0]]['content']
            word = self.replay(parents[0], 0, self.sizes[pc], budget)
            out, _ = hybrid(word, data[1:4], data[0])
            return out[a:b]
        text = ''.join(c*n for c, n in rle_slice(self.rle(content), a, b))
        if kind == 'source':
            bits = sum(n for c, n in rle_slice(self.rle(content), 0, a) if c in '01')
            return source(text, data[0], data[1]+a, data[2]+bits)
        field = 'role' if kind == 'literal' else 'reason'
        return [dict(kind=kind, symbol=c, **{field: data[0]}) for c in text]


def verify(case, payload, bundle):
    reader = Reader(payload)
    root = reader.value['roots'][-1]
    content = reader.value['views'][root]['content']
    a, b = case.get('query', [0, reader.sizes[content]])
    plan = queries(a, b)
    if set(bundle) != {'queries', 'eager_reference'} or len(bundle['queries']) != len(plan) or len(bundle['eager_reference']) != len(plan):
        raise ValueError('Incomplete demanded query bundle')
    target, method = expected(case)
    expanded, total_rows = {}, 0
    for item, reference, (label, lo, hi) in zip(bundle['queries'], bundle['eager_reference'], plan):
        if set(item) != {'label', 'certificate'} or item['label'] != label:
            raise ValueError('Query labels/order differ')
        cert = item['certificate']
        if set(cert) != {'query_chars', 'query_bits', 'atoms', 'emitted_rows'} or cert['query_chars'] != [lo, hi]:
            raise ValueError('Query domain/schema differs')
        bits = lambda z: sum(n for c, n in rle_slice(reader.rle(content), 0, z) if c in '01')
        if cert['query_bits'] != [bits(lo), bits(hi)] or reference['query_chars'] != [lo, hi] or reference['query_bits'] != cert['query_bits']:
            raise ValueError('Query bit/structural coordinates differ')
        obtained = expand_atoms(cert['atoms'])
        if (obtained != target[lo-a:hi-a] or obtained != reader.replay(root, lo, hi)
                or obtained != expand_atoms(reference['atoms'])):
            raise ValueError('Independent demanded ordered parents differ')
        def count(rows):
            return sum(1+count(r.get('parents', [])) for r in rows)
        if cert['emitted_rows'] != count(cert['atoms']) or reference['emitted_rows'] != count(reference['atoms']):
            raise ValueError('Demanded certificate row accounting differs')
        total_rows += cert['emitted_rows']
        expanded[label] = obtained
    if expanded['left']+expanded['right'] != expanded['primary']:
        raise ValueError('Query partition changed ancestry')
    return dict(status='verified', name=case['name'], method=method, queries=len(plan),
        certificate_rows=total_rows, input_chars=reader.sizes[reader.value['views'][reader.value['roots'][0]]['content']],
        graph_nodes=len(reader.value['graph']), provenance_nodes=len(reader.value['views']),
        template_nodes=len(reader.value['templates']), codec_bytes=len(payload))
