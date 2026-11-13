"""B6l fixed pre-hybrid model and exact read-only canonical-word comparisons."""
from functools import lru_cache
import sqlite3

from . import module_mobility as dyadic
from . import operation_state_graph as graph
from .runtime import digest


DEPTH = 21
THRESHOLD = 100_000_000
STATES = ('outside-model-index', 'outside-model-mask',
          'model-compatible-identical-word', 'same-mask-content-mismatch', 'unresolved')


def model(depth=DEPTH, threshold=THRESHOLD, policy=None):
    if not 0 <= depth <= DEPTH:
        raise ValueError('Model depth outside declared family')
    g = graph.Graph()
    zero, one, opening, closing = (g.add(t, d) for t, d in
        ((graph.RUN, (1, 0)), (graph.RUN, (1, 1)), (graph.OPEN, None), (graph.CLOSE, None)))
    stages, roots, choices = [[zero]], {(0, 0): g.join([opening, zero, closing])}, []
    suffix = [g.cat(zero, one)]
    for j in range(depth):
        suffix.append(g.cat(suffix[-1], suffix[0]))
    for n in range(1, depth+1):
        a = policy[n-1] if policy is not None else 1+int(g.summaries[stages[-1][0]].chars+3 <= threshold)
        if a not in (1, 2):
            raise ValueError('Policy symbol outside {1,2}')
        choices.append(a)
        previous = stages[-1]
        tails = [0]*(n+1)
        for j in range(n-1, -1, -1):
            tails[j] = g.join([opening, previous[j], closing, one, tails[j+1]])
        current = [g.join([previous[min(j, n-1)], tails[j], suffix[j],
                          g.add(graph.RUN, (a, 0))]) for j in range(n+1)]
        stages.append(current)
        for j, node in enumerate(current):
            roots[n, j] = g.join([opening, node, closing])
    leaves = [g.summaries[row[-1]].chars for row in stages]
    return g, roots, dict(depth=depth, threshold_chars=threshold, seed=0, absolute_suffix=1,
                         policy=choices, leaf_lengths=leaves,
                         types=[dict(n=n, j=j, chars=g.summaries[r].chars) for (n, j), r in roots.items()])


def infer(height, tail, frozen):
    if height < 1 or tail < 1:
        return None, 'invalid-H-q'
    if height == 1:
        try:
            n = frozen['leaf_lengths'].index(tail)
        except ValueError:
            return None, 'leaf-length-outside-library'
        return (n, n), None
    a = 1 if tail % 2 == 0 else 2
    j = (tail-3-a)//2
    n = j+height-1
    if not 0 <= j < n <= frozen['depth']:
        return None, 'index-outside-library'
    if frozen['policy'][n-1] != a:
        return None, 'policy-value-differs'
    return (n, j), None


# Shape summary: chars, signed balance, minimum, maximum, head bits, tail bits.
EMPTY = (0, 0, 0, 0, 0, 0)


def uniform(code, size):
    if code in (0, 1, 4):
        return size, 0, 0, 0, size, size
    if code == 2:
        return size, size, 0, size, 0, 0
    if code == 3:
        return size, -size, -size, 0, 0, 0
    raise ValueError('Invalid canonical symbol')


def combine(a, b):
    return (a[0]+b[0], a[1]+b[1], min(a[2], a[1]+b[2]), max(a[3], a[1]+b[3]),
            a[4] if a[4] < a[0] else a[0]+b[4], b[5] if b[5] < b[0] else a[5]+b[0])


class Source:
    def __init__(self, path, work, guard=lambda: None):
        self.guard, self.calls = guard, 0
        self.db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
        self.db.execute('PRAGMA query_only=ON')
        self.db.execute('PRAGMA cache_size=-65536')
        self.work = sqlite3.connect(work)
        self.work.execute('PRAGMA cache_size=-32768')
        self.work.execute('PRAGMA synchronous=FULL')
        self.work.executescript('''
          CREATE TABLE IF NOT EXISTS shapes(id INTEGER PRIMARY KEY,n INTEGER,d INTEGER,lo INTEGER,hi INTEGER,h INTEGER,t INTEGER);
          CREATE TABLE IF NOT EXISTS bridge(masked INTEGER,node INTEGER,lo INTEGER,k INTEGER,term INTEGER,
            PRIMARY KEY(masked,node,lo,k));
          CREATE TABLE IF NOT EXISTS model_binding(key TEXT PRIMARY KEY,value TEXT);
        ''')
        self.term = lru_cache(32768)(self._term)
        self.shape = lru_cache(32768)(self._shape)
        self.lookup = lru_cache(32768)(self._lookup)

    def tick(self):
        self.calls += 1
        if self.calls % 1024 == 1:
            self.guard()

    def _term(self, i):
        r = self.db.execute('SELECT * FROM terms WHERE id=?', (i,)).fetchone()
        if r is None or not 0 <= r[1] <= 62 or not -1 <= r[2] <= 4:
            raise ValueError('Missing/invalid source canonical term')
        return r

    def _lookup(self, k, code, a, b):
        r = self.db.execute('SELECT id FROM terms WHERE level=? AND code=? AND a=? AND b=?',
                            (k, code, a, b)).fetchone()
        return None if r is None else r[0]

    def shapes(self, progress=lambda *a: None):
        last = self.work.execute('SELECT COALESCE(MAX(id),-1) FROM shapes').fetchone()[0]
        count = self.work.execute('SELECT COUNT(*) FROM shapes').fetchone()[0]
        for r in self.db.execute('SELECT * FROM terms WHERE id=mask AND id>? ORDER BY id', (last,)):
            self.tick()
            i, k, code, a, b, _, _, mask = r
            if code in (2, 3, 4):
                s = uniform(code, 1 << k)
            elif code == -1 and 0 <= a < i and 0 <= b < i:
                s = combine(self.shape(a), self.shape(b))
            else:
                raise ValueError('Invalid complete-mask term')
            if s[0] != 1 << k or mask != i:
                raise ValueError('Mask length/identity differs')
            self.work.execute('INSERT INTO shapes VALUES(?,?,?,?,?,?,?)', (i, *s))
            count += 1
            if count % 4096 == 0:
                self.work.commit(); progress(count)
        self.work.commit(); progress(count)
        return count

    def _shape(self, i):
        r = self.work.execute('SELECT n,d,lo,hi,h,t FROM shapes WHERE id=?', (i,)).fetchone()
        if r is None:
            raise ValueError('Missing source mask summary')
        return r

    def prefix(self, roots, stop):
        out, todo = EMPTY, list(reversed(roots))
        while todo and stop:
            self.tick()
            r = self.term(todo.pop()); n = 1 << r[1]
            if stop >= n:
                out = combine(out, self.shape(r[0])); stop -= n
            elif r[2] >= 0:
                out = combine(out, uniform(r[2], stop)); stop = 0
            else:
                todo.extend((r[4], r[3]))
        if stop:
            raise ValueError('Mask prefix outside forest')
        return out

    def features(self, roots, size):
        whole = self.prefix(roots, size)
        if whole[0] != size or whole[1] != 0 or whole[2] != 0 or whole[3] < 1:
            raise ValueError('Previously matched source module is not balanced')
        if self.at(roots, 0) != '(' or self.at(roots, size-1) != ')':
            raise ValueError('Source module outer delimiters differ')
        return dict(chars=size, H=whole[3], q=self.prefix(roots, size-1)[5])

    def at(self, roots, pos):
        for i in roots:
            r = self.term(i); n = 1 << r[1]
            if pos >= n:
                pos -= n; continue
            while r[2] < 0:
                half = 1 << (r[1]-1)
                r = self.term(r[3] if pos < half else r[4]); pos %= half
            return '01()*'[r[2]]
        raise ValueError('Character outside source forest')

    def close(self):
        self.work.rollback(); self.work.close(); self.db.close()
        for f in (self.term, self.shape, self.lookup):
            f.cache_clear()


class Compare:
    def __init__(self, source, g):
        self.s, self.g = source, g
        binding = digest(g.nodes)
        old = source.work.execute("SELECT value FROM model_binding WHERE key='model'").fetchone()
        if old != (binding,):
            source.work.execute('DELETE FROM bridge')
            source.work.execute("INSERT OR REPLACE INTO model_binding VALUES('model',?)", (binding,))
        self.uniform_part = lru_cache(32768)(self._uniform_part)

    def norm(self, node, lo, k):
        return dyadic.norm(self.g, node, lo, 1 << k)

    def code(self, node, masked):
        s = self.g.summaries[node]
        if s.bits == s.chars and (masked or s.ones in (0, s.bits)):
            return 4 if masked else int(s.ones > 0)
        if s.delta == s.chars:
            return 2
        if s.delta == -s.chars:
            return 3
        return None

    def bridge(self, node, lo, k, masked):
        node, lo = self.norm(node, lo, k)
        s = self.s; s.tick()
        old = s.work.execute('SELECT term FROM bridge WHERE masked=? AND node=? AND lo=? AND k=?',
                             (int(masked), node, lo, k)).fetchone()
        if old is not None:
            return old[0]
        code = self.code(node, masked)
        if code is not None:
            out = s.lookup(k, code, -1, -1)
        else:
            if k == 0:
                raise ValueError('Unknown model atom')
            a = self.bridge(node, lo, k-1, masked)
            b = self.bridge(node, lo+(1 << (k-1)), k-1, masked) if a is not None else None
            if a is None or b is None:
                out = None
            else:
                x, y = s.term(a), s.term(b)
                out = s.lookup(k, x[2], -1, -1) if x[2] == y[2] and x[2] >= 0 else s.lookup(k, -1, a, b)
        s.work.execute('INSERT INTO bridge VALUES(?,?,?,?,?)', (int(masked), node, lo, k, out))
        return out

    def equal_part(self, ref, node, lo, k, masked):
        # A uniform source may have no stored child term; keep it virtual.
        i, code = ref
        node, lo = self.norm(node, lo, k)
        mcode = self.code(node, masked)
        if mcode is not None:
            return code >= 0 and code == mcode
        if code >= 0:
            return self.uniform_part(code, node, lo, k, masked)
        mapped = self.bridge(node, lo, k, masked)
        return mapped is not None and mapped == i

    def _uniform_part(self, code, node, lo, k, masked):
        self.s.tick(); node, lo = self.norm(node, lo, k)
        mcode = self.code(node, masked)
        if mcode is not None:
            return mcode == code
        if not k:
            raise ValueError('Unknown model uniform atom')
        return (self.uniform_part(code, node, lo, k-1, masked)
                and self.uniform_part(code, node, lo+(1 << (k-1)), k-1, masked))

    def difference(self, roots, node, masked):
        size = self.g.summaries[node].chars
        source_size = sum(1 << self.s.term(i)[1] for i in roots)
        limit = min(source_size, size)
        pending = [(i, self.s.term(i)[2], self.s.term(i)[1]) for i in reversed(roots)]
        offset = 0
        while pending and offset < limit:
            root, code, k = pending.pop(); ref = (root, code)
            if offset+(1 << k) > limit:
                if code >= 0:
                    pending.extend([(None, code, k-1)]*2)
                else:
                    r = self.s.term(root)
                    pending.extend((i, self.s.term(i)[2], k-1) for i in (r[4], r[3]))
                continue
            if not self.equal_part(ref, node, offset, k, masked):
                pos, lo = offset, offset
                while k:
                    if ref[1] >= 0:
                        left = right = (None, ref[1])
                    else:
                        t = self.s.term(ref[0])
                        x, y = self.s.term(t[3]), self.s.term(t[4])
                        left, right = (x[0], x[2]), (y[0], y[2])
                    k -= 1
                    if self.equal_part(left, node, lo, k, masked):
                        lo += 1 << k; pos += 1 << k; ref = right
                    else:
                        ref = left
                x = '01()*'[ref[1]]
                mi, _ = self.norm(node, lo, 0)
                y = '01()*'[self.code(mi, masked)]
                if x == y:
                    raise ValueError('Canonical comparison has no differing witness')
                out = dict(kind='symbol', offset_char=pos, source_symbol=x, model_symbol=y)
                if source_size != size:
                    out.update(source_chars=source_size, model_chars=size)
                return out
            offset += 1 << k
        return dict(kind='length', source_chars=source_size, model_chars=size) if source_size != size else None


def descriptor(features, frozen, roots, compare, candidates):
    key, reason = infer(features['H'], features['q'], frozen)
    out = dict(features, n=None, j=None, reason=reason, mask_difference=None)
    if key is None:
        return dict(out, state='outside-model-index')
    out.update(n=key[0], j=key[1])
    mismatch = compare.difference(roots, candidates[key], True)
    return dict(out, state='outside-model-mask' if mismatch else 'mask-compatible', mask_difference=mismatch)


def content_result(desc, roots, compare, candidates):
    out = dict(desc, content_difference=None)
    if desc['state'] != 'mask-compatible':
        return out
    mismatch = compare.difference(roots, candidates[desc['n'], desc['j']], False)
    out.update(state='same-mask-content-mismatch' if mismatch else 'model-compatible-identical-word',
               content_difference=mismatch)
    return out
