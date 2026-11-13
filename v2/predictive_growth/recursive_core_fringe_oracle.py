"""B6m proof checker: independent rule verification, not producer traversal."""
from functools import lru_cache
import json
import sqlite3
from collections import namedtuple

from . import fixed_policy_oracle as fixed
from . import operation_state_graph as graph


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA query_only=ON'); db.execute('PRAGMA cache_size=-32768')
    return db


class Reader(fixed.Oracle):
    def __init__(self, source, certificate, work, g, guard=lambda: None):
        self.certificate = readonly(certificate)
        super().__init__(source, work, g, guard)
        self.work.executescript('''
          CREATE TABLE IF NOT EXISTS same(a,b,answer,PRIMARY KEY(a,b));
          CREATE TABLE IF NOT EXISTS checked(kind TEXT,id INTEGER,PRIMARY KEY(kind,id));
        ''')

    def _term(self, i):
        if i <= -(1 << 61):
            number = -i-(1 << 61); k, code = divmod(number, 8); size = 1 << k
            return i, k, code, -1, -1, size if code in (0, 1, 4) else 0, size if code == 1 else 0, i
        if i >= 0:
            return super()._term(i)
        r = self.certificate.execute('SELECT * FROM aux WHERE id=?', (i,)).fetchone()
        if r is None:
            raise ValueError('Oracle auxiliary term absent')
        return r

    def virtual(self, k, code):
        return -(1 << 61)-8*k-code

    def length(self, roots):
        return sum(1 << self.term(i)[1] for i in roots)

    def pieces(self, roots, lo, hi):
        if not 0 <= lo <= hi <= self.length(roots):
            raise ValueError('Oracle slice outside word')
        def visit(i, start):
            self.tick(); r = self.term(i); end = start+(1 << r[1])
            if end <= lo or start >= hi:
                return
            if lo <= start and end <= hi:
                out.append(i)
            elif r[2] >= 0:
                n = min(hi, end)-max(lo, start)
                for k in reversed(range(n.bit_length())):
                    if n & (1 << k):
                        out.append(self.virtual(k, r[2]))
            else:
                visit(r[3], start); visit(r[4], start+(1 << (r[1]-1)))
        out, pos = [], 0
        for i in roots:
            visit(i, pos); pos += 1 << self.term(i)[1]
        return tuple(out)

    def same_term(self, a, b):
        self.tick()
        if a == b:
            return True
        x, y = self.term(a), self.term(b)
        if x[1] != y[1]:
            raise ValueError('Oracle dyadic alignment differs')
        if x[2] >= 0 and y[2] >= 0:
            return x[2] == y[2]
        old = self.work.execute('SELECT answer FROM same WHERE a=? AND b=?', (a, b)).fetchone()
        if old is not None:
            return bool(old[0])
        if not x[1]:
            raise ValueError('Oracle invalid atom')
        left = (self.virtual(x[1]-1, x[2]),)*2 if x[2] >= 0 else x[3:5]
        right = (self.virtual(y[1]-1, y[2]),)*2 if y[2] >= 0 else y[3:5]
        answer = all(self.same_term(p, q) for p, q in zip(left, right))
        self.work.execute('INSERT INTO same VALUES(?,?,?)', (a, b, int(answer)))
        return answer

    def boundary(self, roots, lo, hi, reverse=False):
        """Independent recursive search for a zero-balance boundary."""
        def visit(i, start, balance):
            self.tick(); r, s = self.term(i), self.shape(i)
            if start+s[0] < lo or start > hi or not balance+s[2] <= 0 <= balance+s[3]:
                return None
            if r[2] >= 0:
                if r[2] in (2, 3):
                    p = start-balance*(1 if r[2] == 2 else -1)
                    return p if max(start, lo) <= p <= min(start+s[0], hi) else None
                if balance == 0:
                    return min(start+s[0], hi) if reverse else max(start, lo)
                return None
            a = self.shape(r[3]); children = [(r[3], start, balance), (r[4], start+a[0], balance+a[1])]
            for child in reversed(children) if reverse else children:
                p = visit(*child)
                if p is not None:
                    return p
            return None
        blocks, offset, balance = [], 0, 0
        for i in roots:
            blocks.append((i, offset, balance)); s = self.shape(i)
            offset += s[0]; balance += s[1]
        for block in reversed(blocks) if reverse else blocks:
            p = visit(*block)
            if p is not None:
                return p
        return None

    def same(self, left, right):
        if self.length(left) != self.length(right):
            return False
        a, b = list(reversed(left)), list(reversed(right))
        while a and b:
            self.tick(); x, y = a.pop(), b.pop(); p, q = self.term(x), self.term(y)
            if p[1] == q[1]:
                if not self.same_term(x, y):
                    return False
            elif p[1] > q[1]:
                children = (self.virtual(p[1]-1, p[2]),)*2 if p[2] >= 0 else p[3:5]
                a.extend(reversed(children)); b.append(y)
            else:
                children = (self.virtual(q[1]-1, q[2]),)*2 if q[2] >= 0 else q[3:5]
                b.extend(reversed(children)); a.append(x)
        return not a and not b

    def auxiliaries(self):
        for r in self.certificate.execute('SELECT * FROM aux ORDER BY id DESC'):
            self.tick(); i, k, code, a, b, bits, ones, mask = r
            if not 0 <= k <= 62 or not -1 <= code <= 4:
                raise ValueError('Oracle invalid auxiliary definition')
            if code >= 0:
                if (a, b) != (-1, -1) or bits != ((1 << k) if code in (0, 1, 4) else 0) or ones != ((1 << k) if code == 1 else 0):
                    raise ValueError('Oracle auxiliary uniform counts differ')
                if not self.same([mask], [self.virtual(k, 4 if code < 2 else code)]):
                    raise ValueError('Oracle auxiliary uniform mask differs')
            else:
                x, y = self.term(a), self.term(b)
                if k < 1 or x[1] != k-1 or y[1] != k-1 or a < 0 and a <= i or b < 0 and b <= i:
                    raise ValueError('Oracle auxiliary topology differs')
                if (bits, ones) != (x[5]+y[5], x[6]+y[6]) or not self.same([mask], [x[7], y[7]]):
                    raise ValueError('Oracle auxiliary counts/mask differ')
        self.work.commit()

    def close(self):
        super().close(); self.certificate.close()


class Check:
    def __init__(self, reader, frozen, candidates):
        self.r, self.db, self.frozen, self.candidates = reader, reader.certificate, frozen, candidates
        self.grammar = lru_cache(32768)(self._grammar)

    def _grammar(self, i):
        row = self.db.execute('SELECT * FROM grammar WHERE id=?', (i,)).fetchone()
        if row is None:
            raise ValueError('Oracle grammar node absent')
        return dict(id=row[0], kind=row[1], value=json.loads(row[2]), chars=row[3], bits=row[4],
                    core_chars=row[5], core_bits=row[6], cores=row[7], types=json.loads(row[8]))

    def grammars(self):
        for row in self.db.execute('SELECT id FROM grammar ORDER BY id'):
            n = self.grammar(row[0]); self.r.tick()
            if n['kind'] == 'run':
                c, size = n['value']
                if c not in '*()' or size < 1:
                    raise ValueError('Oracle fringe run invalid')
                expected = (size, size if c == '*' else 0, 0, 0, 0, {})
            elif n['kind'] == 'core':
                key = tuple(n['value'])
                if key not in self.candidates:
                    raise ValueError('Oracle core outside library')
                s = self.r.g.summaries[self.candidates[key]]
                expected = s.chars, s.bits, s.chars, s.bits, 1, {','.join(map(str, key)): 1}
            elif n['kind'] == 'cat':
                if any(c >= n['id'] for c in n['value']):
                    raise ValueError('Oracle grammar topology differs')
                a, b = (self.grammar(c) for c in n['value']); types = dict(a['types'])
                for t, count in b['types'].items():
                    types[t] = types.get(t, 0)+count
                expected = tuple(a[k]+b[k] for k in ('chars', 'bits', 'core_chars', 'core_bits', 'cores'))+(types,)
            else:
                raise ValueError('Oracle grammar operator invalid')
            if tuple(n[k] for k in ('chars', 'bits', 'core_chars', 'core_bits', 'cores', 'types')) != expected:
                raise ValueError('Oracle grammar accounting differs')

    def want(self, kind, value):
        r = self.db.execute('SELECT id FROM grammar WHERE kind=? AND value=?',
                            (kind, json.dumps(value, separators=(',', ':')))).fetchone()
        if r is None:
            raise ValueError('Oracle missing semantic grammar constructor')
        return r[0]

    def cat(self, a, b):
        if a is None:
            return b
        if b is None:
            return a
        x, y = self.grammar(a), self.grammar(b)
        if x['kind'] == y['kind'] == 'run' and x['value'][0] == y['value'][0]:
            return self.want('run', [x['value'][0], x['chars']+y['chars']])
        return self.want('cat', [a, b])

    def plan(self, i):
        done = self.r.work.execute("SELECT 1 FROM checked WHERE kind='plan' AND id=?", (i,)).fetchone()
        row = self.db.execute('SELECT roots,kind,cut,children,gid,candidate,difference FROM plans WHERE id=?', (i,)).fetchone()
        if row is None:
            raise ValueError('Oracle plan absent')
        roots, kind, cut, children, gid, candidate, difference = row
        roots, children, candidate, difference = map(json.loads, (roots, children, candidate, difference))
        if any(not isinstance(child, int) or not 0 < child < i for child in children):
            raise ValueError('Oracle plan topology differs')
        if done:
            return roots, gid
        n = self.r.length(roots); s = self.r.prefix(roots, n)
        if s[1] or s[2]:
            raise ValueError('Oracle plan is not balanced')
        if kind == 'empty':
            if n or gid is not None or children:
                raise ValueError('Oracle empty plan differs')
            expected = None
        elif kind == 'bits':
            if not n or s[3] or children:
                raise ValueError('Oracle bit fringe differs')
            expected = self.want('run', ['*', n])
        elif kind == 'split':
            if len(children) != 2 or not 0 < cut < n or self.r.prefix(roots, cut)[1] != 0:
                raise ValueError('Oracle balanced split differs')
            middle = n//2
            choices = [p for p in (self.r.boundary(roots, 1, middle, True),
                                   self.r.boundary(roots, middle, n-1)) if p is not None]
            if not choices or cut != min(choices, key=lambda p: (abs(p-middle), p)):
                raise ValueError('Oracle canonical balanced split differs')
            a, ag = self.plan(children[0]); b, bg = self.plan(children[1])
            if not self.r.same(roots, [*a, *b]) or self.r.length(a) != cut:
                raise ValueError('Oracle split coverage differs')
            expected = self.cat(ag, bg)
        elif kind in ('hit', 'miss'):
            # Primitive iff the interior's minimum prefix depth is at least 0
            # after removing its own outer pair. This checks all boundaries.
            interior = self.r.pieces(roots, 1, n-1)
            ins = self.r.prefix(interior, n-2)
            ends = self.r.pieces(roots, 0, 1)+self.r.pieces(roots, n-1, n)
            if (n < 2 or ins[1] or ins[2] or not self.r.same(ends,
                    [self.r.virtual(0, 2), self.r.virtual(0, 3)])):
                raise ValueError('Oracle group primitive boundary differs')
            H, q = s[3], self.r.prefix(roots, n-1)[5]
            matches = []
            for key, model in self.candidates.items():
                ni, j = key
                expected_q = self.frozen['leaf_lengths'][ni] if ni == j else 2*j+3+self.frozen['policy'][ni-1]
                if ni-j+1 == H and expected_q == q:
                    matches.append(key)
            key = matches[0] if matches else None
            diff = self.r.difference(roots, self.candidates[key], True) if key is not None else None
            if candidate != (list(key) if key is not None else None) or difference != diff:
                raise ValueError('Oracle full-mask candidate/witness differs')
            if kind == 'hit':
                if key is None or diff is not None or children:
                    raise ValueError('Oracle false ideal hit')
                expected = self.want('core', list(key))
            else:
                if key is not None and diff is None or len(children) != 1:
                    raise ValueError('Oracle omitted maximal ideal core')
                body, child = self.plan(children[0])
                if not self.r.same(body, interior):
                    raise ValueError('Oracle group interior coverage differs')
                expected = self.cat(self.cat(self.want('run', ['(', 1]), child), self.want('run', [')', 1]))
        else:
            raise ValueError('Oracle plan rule invalid')
        if gid != expected:
            raise ValueError('Oracle skeleton derivation differs')
        self.r.work.execute("INSERT INTO checked VALUES('plan',?)", (i,))
        return roots, gid

    def score(self, i):
        row = self.db.execute('SELECT gid,roots,children,matched,mismatched,witness FROM scores WHERE id=?', (i,)).fetchone()
        if row is None:
            raise ValueError('Oracle score absent')
        gid, roots, children, matched, mismatched, witness = row
        roots, children, witness = map(json.loads, (roots, children, witness))
        if any(not isinstance(child, int) or not 0 < child < i for child in children):
            raise ValueError('Oracle score topology differs')
        if self.r.work.execute("SELECT 1 FROM checked WHERE kind='score' AND id=?", (i,)).fetchone():
            return roots, gid
        n = self.grammar(gid); m, bad, diff = 0, 0, None
        if self.r.length(roots) != n['chars']:
            raise ValueError('Oracle score length differs')
        if n['kind'] == 'core':
            diff = self.r.difference(roots, self.candidates[tuple(n['value'])], False)
            m, bad = int(diff is None), int(diff is not None)
        elif n['kind'] == 'run':
            c = n['value'][0]
            if c == '*':
                if sum(self.r.term(j)[5] for j in roots) != n['chars']:
                    raise ValueError('Oracle unexplained fringe is not bits')
            elif not self.r.same(roots, [self.r.virtual(k, 2 if c == '(' else 3)
                    for k in reversed(range(n['chars'].bit_length())) if n['chars'] & (1 << k)]):
                raise ValueError('Oracle literal fringe differs')
        else:
            if len(children) != 2:
                raise ValueError('Oracle score children differ')
            a, ag = self.score(children[0]); b, bg = self.score(children[1])
            if [ag, bg] != n['value'] or not self.r.same(roots, [*a, *b]):
                raise ValueError('Oracle score source coverage differs')
            for index, child in enumerate(children):
                x, y, w = self.db.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?', (child,)).fetchone()
                m += x; bad += y
                if diff is None and w != 'null':
                    diff = json.loads(w); diff['offset_char'] += self.r.length(a) if index else 0
        if (matched, mismatched, witness) != (m, bad, diff) or m+bad != n['cores']:
            raise ValueError('Oracle content partition/witness differs')
        self.r.work.execute("INSERT INTO checked VALUES('score',?)", (i,))
        return roots, gid


def decode(bits, library):
    """Independent literal decoder for small synthetic code streams."""
    pos = 0
    def take(n):
        nonlocal pos
        value = bits[pos:pos+n]; pos += n
        if len(value) != n:
            raise ValueError('Truncated codec')
        return value
    def number():
        zeros = 0
        while take(1) == '0':
            zeros += 1
        return int('1'+take(zeros), 2)
    if number() != 1:
        raise ValueError('Unknown codec version')
    count, roots = number()-1, number()-1
    nodes = []
    for i in range(count):
        tag = take(2)
        if tag == '00':
            c = int(take(2), 2); n = number()
            if c > 2:
                raise ValueError('Invalid codec alphabet')
            nodes.append('*()'[c]*n)
        elif tag == '01':
            a, b = i-number(), i-number()
            if not 0 <= a < i or not 0 <= b < i:
                raise ValueError('Invalid codec backreference')
            nodes.append(nodes[a]+nodes[b])
        elif tag == '10':
            nodes.append(library[number()-1, number()-1])
        else:
            raise ValueError('Reserved codec tag')
        if len(nodes[-1]) > 1_000_000:
            raise ValueError('Literal decoder ceiling')
    result = [nodes[count-number()] for _ in range(roots)]
    if pos != len(bits):
        raise ValueError('Trailing codec bits')
    return result


def verify_codec(reader, mode, namespace, classes, expected, library_bits, ordinal):
    """Decode large code DAGs virtually and count every prefix-code bit anew."""
    name = namespace+'/'+mode; base_graph = reader.g
    offset = (1 << 40)+ordinal*(1 << 32)
    reader.work.execute('CREATE TABLE IF NOT EXISTS codec_meta(name TEXT,id INTEGER,n,bits,ones,d,'
                        'PRIMARY KEY(name,id))')
    def integer(n):
        if n < 1:
            raise ValueError('Oracle invalid gamma integer')
        return 2*(n.bit_length()-1)+1
    body, count = 0, 0
    for i, kind, raw, claimed in reader.certificate.execute('SELECT id,kind,value,bits FROM codec WHERE name=? ORDER BY id', (name,)):
        reader.tick(); value = json.loads(raw)
        if i != count:
            raise ValueError('Oracle codec node domain differs')
        if kind == 'run':
            c, n = value
            if c not in '*()' or n < 1:
                raise ValueError('Oracle codec run invalid')
            summary = n, n if c == '*' else 0, 0, n if c == '(' else -n if c == ')' else 0
            cost = 4+integer(n)
        elif kind == 'cat':
            if len(value) != 2 or any(not 0 <= child < i for child in value):
                raise ValueError('Oracle codec topology invalid')
            a, b = [reader.work.execute('SELECT n,bits,ones,d FROM codec_meta WHERE name=? AND id=?', (name, child)).fetchone() for child in value]
            summary = tuple(x+y for x, y in zip(a, b))
            cost = 2+sum(integer(i-child) for child in value)
        elif kind == 'core':
            key = tuple(value)
            if mode != 'reference' or key not in reader.codec_candidates:
                raise ValueError('Oracle forbidden codec core')
            s = base_graph.summaries[reader.codec_candidates[key]]
            summary = s.chars, s.bits, s.ones, s.delta
            cost = 2+integer(value[0]+1)+integer(value[1]+1)
        else:
            raise ValueError('Oracle codec reserved operator')
        if cost != claimed:
            raise ValueError('Oracle prefix-code definition length differs')
        reader.work.execute('INSERT OR REPLACE INTO codec_meta VALUES(?,?,?,?,?,?)', (name, i, *summary))
        body += cost; count += 1
    roots = expected['roots']
    if len(roots) != len(classes) or any(not 0 <= r < count for r in roots):
        raise ValueError('Oracle codec root table differs')
    header = integer(1)+integer(count+1)+integer(len(roots)+1)
    root_bits = sum(integer(count-r) for r in roots)
    overhead = library_bits if mode == 'reference' else 0
    calculated = dict(nodes=count, roots=roots, header_bits=header, definition_bits=body,
        root_bits=root_bits, recipe_bits=header+body+root_bits, library_bits=overhead,
        total_bits=header+body+root_bits+overhead)
    if calculated != expected:
        raise ValueError('Oracle complete codec accounting differs')
    Summary = namedtuple('MaskSummary', 'chars bits ones delta')
    class Access:
        @lru_cache(16384)
        def __getitem__(self, node):
            if node < offset:
                return base_graph.nodes[node]
            r = reader.certificate.execute('SELECT kind,value FROM codec WHERE name=? AND id=?', (name, node-offset)).fetchone()
            if r is None:
                raise ValueError('Oracle code node absent')
            kind, value = r[0], json.loads(r[1])
            if kind == 'run':
                c, n = value
                return (graph.RUN, (n, 0)) if c == '*' else (graph.OPEN if c == '(' else graph.CLOSE, None)
            if kind == 'core':
                return base_graph.nodes[reader.codec_candidates[tuple(value)]]
            return graph.CONCAT, tuple(offset+c for c in value)
    class Summaries:
        @lru_cache(16384)
        def __getitem__(self, node):
            if node < offset:
                return base_graph.summaries[node]
            r = reader.work.execute('SELECT n,bits,ones,d FROM codec_meta WHERE name=? AND id=?', (name, node-offset)).fetchone()
            return Summary(*r)
    class Virtual:
        nodes, summaries = Access(), Summaries()
    reader.g = Virtual()
    try:
        for c, root in zip(classes, roots):
            if reader.difference(c['masks'], offset+root, True) is not None:
                raise ValueError('Oracle decoded mask differs: '+c['key'])
    finally:
        reader.g = base_graph
    return calculated
