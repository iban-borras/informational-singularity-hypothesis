"""Independent bounded literal oracle/reader. Standard library only."""
import json
import re


LIMIT = 200_000
MATCH = re.compile(r'\([01]+\)')


def source(text, origin, char_base=0, bit_base=0):
    if len(text) > LIMIT:
        raise ValueError('Explicit oracle input limit')
    result, bit = [], bit_base
    for i, symbol in enumerate(text):
        result.append(dict(kind='copied', symbol=symbol, origin=origin, char=char_base+i, bit=bit))
        bit += symbol in '01'
    return result


def prune(word, operation, offset=0):
    text = ''.join(t['symbol'] for t in word)
    result, cursor = [], 0
    for m in MATCH.finditer(text):
        result.extend(word[cursor:m.start()])
        result.append(dict(kind='collapse', symbol=str(int('0' not in m[0][1:-1])),
                           operation=operation, input_chars=[offset+m.start(), offset+m.end()],
                           parents=word[m.start():m.end()]))
        cursor = m.end()
    return result+word[cursor:]


def hybrid(word, geometry, operation):
    outer, inner, overlap = geometry
    out, schedule, pos = [], [], 0
    while pos < len(word):
        end = min(pos+outer, len(word))
        cut = end-pos
        if cut == outer:
            depth, last = 0, 0
            for i, t in enumerate(word[pos:end], 1):
                depth += (t['symbol'] == '(')-(t['symbol'] == ')')
                if depth == 0:
                    last = i
            cut = last or cut
        local = 0
        while local < cut:
            stop = min(local+inner, cut)
            full = prune(word[pos+local:pos+stop], f'{operation}/b{pos}/c{local}')
            drop = overlap if local > 0 and len(full) > overlap else 0
            schedule.append([pos, end, pos+cut, pos+local, pos+stop, drop, len(out), len(out)+len(full)-drop])
            out.extend(full[drop:])
            local = stop-overlap if stop < cut else stop
        pos += cut
    return out, schedule


def expected(case):
    if 'analytic_prefix' in case:
        n = case['analytic_prefix']
        # The huge zero run has no '(' and cannot interact with the bounded tail.
        word = source('(11)001', case['sources'][0]['origin'], n, n)
        return prune(word, 'P1', n), 'analytic-rle-boundary'
    sources = {s['name']: source(s['text'], s['origin'], s['char_base'], s['bit_base']) for s in case['sources']}

    def expression(e):
        if e[0] == 'source':
            return sources[e[1]]
        if e[0] == 'literal':
            return [dict(kind='literal', symbol=e[1], role=e[2])]
        if e[0] == 'concat':
            return [t for child in e[1:] for t in expression(child)]
        raise ValueError('Unknown synthetic expression')

    word = expression(case['expression'])
    for step in case['steps']:
        if step['op'] == 'prune':
            word = prune(word, step['label'])
        elif step['op'] in ('hybrid', 'append_hybrid'):
            following, _ = hybrid(word, step['geometry'], step['label'])
            word = word+following if step['op'] == 'append_hybrid' else following
        elif step['op'] == 'unknown':
            word = [dict(kind='unknown', symbol=t['symbol'], reason=step['reason']) for t in word]
        else:
            raise ValueError('Unknown synthetic step')
    a, b = case.get('query', [0, len(word)])
    return word[a:b], 'literal-composed-parents'


def expand_atoms(rows, budget=None):
    budget = [0] if budget is None else budget
    result = []
    for r in rows:
        count = r['count']
        if type(count) is not int or count < 1 or r['symbol'] not in '01()':
            raise ValueError('Invalid ordered atom')
        budget[0] += count
        if budget[0] > 4*LIMIT:
            raise ValueError('Explicit certificate replay limit')
        fields = {'kind', 'symbol', 'count'}
        if r['kind'] == 'copied':
            fields |= {'origin', 'char_start', 'bit_start'}
            for i in range(count):
                result.append(dict(kind='copied', symbol=r['symbol'], origin=r['origin'],
                    char=r['char_start']+i, bit=r['bit_start']+i*int(r['symbol'] in '01')))
        elif r['kind'] == 'literal':
            fields.add('role')
            result.extend(dict(kind='literal', symbol=r['symbol'], role=r['role']) for _ in range(count))
        elif r['kind'] == 'unknown':
            fields.add('reason')
            result.extend(dict(kind='unknown', symbol=r['symbol'], reason=r['reason']) for _ in range(count))
        elif r['kind'] == 'collapse':
            fields |= {'operation', 'input_chars', 'parents'}
            if count != 1:
                raise ValueError('Collapse cannot be an anonymous run')
            result.append(dict(kind='collapse', symbol=r['symbol'], operation=r['operation'],
                input_chars=r['input_chars'], parents=expand_atoms(r['parents'], budget)))
        else:
            raise ValueError('Unknown provenance classification')
        if set(r) != fields:
            raise ValueError('Unexpected/missing ordered atom fields')
    return result


def norm(parts):
    out = []
    for c, n in parts:
        if n:
            if out and out[-1][0] == c:
                out[-1] = c, out[-1][1]+n
            else:
                out.append((c, n))
    return out


def rle_slice(parts, a, b):
    out, cursor = [], 0
    for symbol, count in parts:
        lo, hi = max(a, cursor), min(b, cursor+count)
        if lo < hi:
            out.append((symbol, hi-lo))
        cursor += count
    return norm(out)


def prune_rle(parts):
    if sum(n if c in '()' else 1 for c, n in parts) > LIMIT:
        raise ValueError('RLE structural oracle limit')
    atoms = [pair for c, n in parts for pair in ([(c, 1)]*n if c in '()' else [(c, n)])]
    if len(atoms) > LIMIT:
        raise ValueError('RLE structural oracle limit')
    text = ''.join(c for c, _ in atoms)
    out, cursor = [], 0
    for m in MATCH.finditer(text):
        out.extend(atoms[cursor:m.start()])
        out.append((str(int('0' not in m[0])), 1))
        cursor = m.end()
    return norm(out+atoms[cursor:])


class Reader:
    """Independent format reader and value checks; no producer/Graph imports."""
    def __init__(self, payload):
        if len(payload) > 32 << 20:
            raise ValueError('Codec byte ceiling')
        self.value = json.loads(payload)
        v = self.value
        if set(v) != {'schema', 'graph', 'graph_root', 'views', 'roots'} or v['schema'] != 'hsi-ordered-provenance-v1':
            raise ValueError('Unknown codec')
        if len(v['graph'])+len(v['views']) >= 250_000 or v['graph'][0] != [0, None]:
            raise ValueError('Graph domain/size differs')
        self.sizes, self.bits, self.texts, self.rles, self.prefixes = [], [], [], {}, {}
        for i, (tag, data) in enumerate(v['graph']):
            if tag == 0 and i == 0:
                n, b, text = 0, 0, ''
            elif tag in (1, 2) and data is None:
                n, b, text = 1, 0, '(' if tag == 1 else ')'
            elif tag == 3 and all(type(x) is int for x in data) and 0 < data[0] < 2**63 and data[1] in (0, data[0]):
                n, b = data[0], data[0]
                text = ('1' if data[1] else '0')*n if n <= LIMIT else None
            elif tag == 5 and all(type(x) is int and 0 <= x < i for x in data) and len(data) == 2:
                a, z = data
                n, b = self.sizes[a]+self.sizes[z], self.bits[a]+self.bits[z]
                text = self.texts[a]+self.texts[z] if n <= LIMIT else None
            else:
                raise ValueError('Invalid exact graph record')
            if not 0 <= b <= n < 2**63:
                raise ValueError('Graph coordinate overflow')
            self.sizes.append(n); self.bits.append(b); self.texts.append(text)
        for i, n in enumerate(v['views']):
            if set(n) != {'kind', 'content', 'parents', 'data'} or not self.index(n['content'], len(self.sizes)):
                raise ValueError('Invalid view record')
            if any(not self.index(p, i) for p in n['parents']):
                raise ValueError('Forward provenance reference')
            self.check_view(i)
        if not v['roots'] or any(not self.index(i, len(v['views'])) for i in v['roots']):
            raise ValueError('Invalid provenance root')
        if (json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode() != payload:
            raise ValueError('Noncanonical codec')

    @staticmethod
    def index(i, stop):
        return type(i) is int and 0 <= i < stop

    def rle(self, content):
        if content not in self.rles:
            tag, data = self.value['graph'][content]
            if tag == 5:
                result = norm(self.rle(data[0])+self.rle(data[1]))
            else:
                result = [] if tag == 0 else [('1' if data[1] else '0', data[0])] if tag == 3 else [('(' if tag == 1 else ')', 1)]
            self.rles[content] = result
        return self.rles[content]

    def check_view(self, i):
        n = self.value['views'][i]
        kind, content, parents, data = (n[k] for k in ('kind', 'content', 'parents', 'data'))
        pc = [self.value['views'][p]['content'] for p in parents]
        text, expected = self.texts[content], None
        if kind == 'empty':
            if i or content or parents or data:
                raise ValueError('Invalid empty provenance')
        elif kind == 'source':
            if parents or len(data) != 3 or not isinstance(data[0], str) or not data[0] or any(
                    type(x) is not int or x < 0 for x in data[1:]):
                raise ValueError('Invalid source declaration')
        elif kind in ('literal', 'unknown'):
            if parents or len(data) != 1 or not isinstance(data[0], str) or not data[0]:
                raise ValueError('Invalid literal/unknown declaration')
        elif kind == 'concat' and len(pc) == 2 and not data:
            expected = self.texts[pc[0]]+self.texts[pc[1]] if self.sizes[content] <= LIMIT else None
            if expected is None and self.rle(content) != norm(self.rle(pc[0])+self.rle(pc[1])):
                raise ValueError('Concat content differs')
        elif kind in ('slice', 'trim') and len(pc) == 1 and len(data) == 2:
            a, b = data
            if any(type(x) is not int for x in data) or not 0 <= a < b <= self.sizes[pc[0]]:
                raise ValueError('Slice outside parent')
            if self.texts[pc[0]] is not None:
                expected = self.texts[pc[0]][a:b]
            elif self.rle(content) != rle_slice(self.rle(pc[0]), a, b):
                raise ValueError('Large slice differs')
        elif kind == 'collapse' and len(pc) == 1 and len(data) == 3:
            parts = self.rle(pc[0])
            if (not parts or parts[0] != ('(', 1) or parts[-1] != (')', 1) or len(parts) < 3
                    or any(c not in '01' for c, _ in parts[1:-1]) or data[2]-data[1] != self.sizes[pc[0]]):
                raise ValueError('Collapse eligibility/support differs')
            expected = str(int(all(c == '1' for c, _ in parts[1:-1])))
        elif kind == 'pass' and len(pc) == 2 and len(data) == 1:
            if self.texts[pc[0]] is not None:
                expected = MATCH.sub(lambda m: str(int('0' not in m[0])), self.texts[pc[0]])
            elif self.rle(content) != prune_rle(self.rle(pc[0])):
                raise ValueError('Large pass differs')
            if pc[-1] != content:
                raise ValueError('Pass output binding differs')
        elif kind == 'hybrid' and len(pc) >= 2 and len(data) == 5:
            operation, outer, inner, overlap, schedule = data
            word = source(self.texts[pc[0]], 'value-check')
            transformed, declared = hybrid(word, (outer, inner, overlap), operation)
            expected = ''.join(t['symbol'] for t in transformed)
            projected = []
            for row in schedule:
                if len(row) != 10 or row[6] not in parents or row[7] not in parents:
                    raise ValueError('Hybrid witness parent differs')
                projected.append(row[:6]+row[8:])
                if self.value['views'][row[6]]['kind'] != 'pass':
                    raise ValueError('Expected a prune pass in dispatch')
            if projected != declared or pc[-1] != content:
                raise ValueError('Historical dispatch differs')
        else:
            raise ValueError('Unknown view/arity')
        if expected is not None and expected != text:
            raise ValueError(f'Independent content differs at view {i}: {kind}')

    def replay(self, index, a, b, budget=None):
        budget = [0] if budget is None else budget
        n = self.value['views'][index]
        kind, content, parents, data = (n[k] for k in ('kind', 'content', 'parents', 'data'))
        if not 0 <= a <= b <= self.sizes[content]:
            raise ValueError('Replay outside encoded content')
        if a == b:
            return []
        if kind == 'concat':
            cut = self.sizes[self.value['views'][parents[0]]['content']]
            return ((self.replay(parents[0], a, min(b, cut), budget) if a < cut else [])+
                    (self.replay(parents[1], max(0, a-cut), b-cut, budget) if b > cut else []))
        if kind in ('slice', 'trim'):
            return self.replay(parents[0], a+data[0], b+data[0], budget)
        if kind in ('pass', 'hybrid'):
            return self.replay(parents[-1], a, b, budget)
        budget[0] += b-a
        if budget[0] > 4*LIMIT:
            raise ValueError('Independent parent replay limit')
        if kind == 'collapse':
            p = self.value['views'][parents[0]]['content']
            return [dict(kind='collapse', symbol=self.texts[content], operation=data[0],
                         input_chars=data[1:], parents=self.replay(parents[0], 0, self.sizes[p], budget))]
        full = self.texts[content]
        text = full[a:b] if full is not None else ''.join(c*length for c, length in rle_slice(self.rle(content), a, b))
        if kind == 'source':
            if full is not None:
                if content not in self.prefixes:
                    counts = [0]
                    for c in full:
                        counts.append(counts[-1]+int(c in '01'))
                    self.prefixes[content] = counts
                bit = self.prefixes[content][a]
            else:
                bit = sum(length for c, length in rle_slice(self.rle(content), 0, a) if c in '01')
            return source(text, data[0], data[1]+a, data[2]+bit)
        if kind == 'literal':
            return [dict(kind=kind, symbol=c, role=data[0]) for c in text]
        if kind == 'unknown':
            return [dict(kind=kind, symbol=c, reason=data[0]) for c in text]
        raise ValueError('Unsupported independent replay view')


def verify(case, payload, certificate):
    reader = Reader(payload)
    root = reader.value['roots'][-1]
    content = reader.value['views'][root]['content']
    a, b = certificate['query_chars']
    if [a, b] != case.get('query', [0, reader.sizes[content]]):
        raise ValueError('Query changed')
    before = rle_slice(reader.rle(content), 0, a)
    through = rle_slice(reader.rle(content), 0, b)
    bits = lambda parts: sum(n for c, n in parts if c in '01')
    if certificate['query_bits'] != [bits(before), bits(through)]:
        raise ValueError('Structural/bit coordinates differ')
    obtained = expand_atoms(certificate['atoms'])
    if obtained != reader.replay(root, a, b):
        raise ValueError('Certificate parents differ from the encoded provenance graph')
    target, method = expected(case)
    if obtained != target:
        for i, (x, y) in enumerate(zip(obtained, target)):
            if x != y:
                raise ValueError(f'Independent ordered parents differ at atom {i}')
        raise ValueError('Independent ordered atom domain differs')
    output = ''.join(t['symbol'] for t in obtained)
    if norm((c, 1) for c in output) != rle_slice(reader.rle(content), a, b):
        raise ValueError('Certificate is not the encoded output')
    def rows(atoms):
        return sum(1+rows(r.get('parents', [])) for r in atoms)
    count = rows(certificate['atoms'])
    if certificate['emitted_rows'] != count:
        raise ValueError('Certificate row accounting differs')
    initial = reader.value['views'][reader.value['roots'][0]]['content']
    seen, stack = set(), [initial]
    while stack:
        index = stack.pop()
        if index not in seen:
            seen.add(index)
            tag, data = reader.value['graph'][index]
            if tag == 5:
                stack.extend(data)
    return dict(status='verified', method=method, output_atoms=len(obtained),
                input_chars=reader.sizes[initial], input_content_nodes=len(seen),
                views=len(reader.value['views']), graph_nodes=len(reader.value['graph']),
                codec_bytes=len(payload), certificate_rows=count)
