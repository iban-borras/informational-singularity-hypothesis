"""B6m: intrinsic balanced decomposition over an immutable canonical dictionary."""
from functools import lru_cache
import json

from . import fixed_policy as fixed


class Source(fixed.Source):
    """Extend the read-only word namespace in a NEW transactional work database.

    Positive IDs stay in the old dictionary; negative IDs are exact auxiliary
    dyadic words. They are representation fragments, never explanatory atoms.
    """
    def __init__(self, path, work, guard=lambda: None):
        super().__init__(path, work, guard)
        self.work.executescript('''
          CREATE TABLE IF NOT EXISTS aux(id INTEGER PRIMARY KEY,level,code,a,b,bits,ones,mask,
            UNIQUE(level,code,a,b));
          CREATE TABLE IF NOT EXISTS ranges(key TEXT PRIMARY KEY,roots TEXT);
          CREATE TABLE IF NOT EXISTS blocks(key TEXT,k INTEGER,term INTEGER,PRIMARY KEY(key,k));
          CREATE INDEX IF NOT EXISTS bridge_misses ON bridge(term) WHERE term IS NULL;
        ''')
        self.next_aux = self.work.execute('SELECT COALESCE(MIN(id),0)-1 FROM aux').fetchone()[0]
        self.parts = lru_cache(16384)(self._parts)
        self.block = lru_cache(16384)(self._block)

    def _term(self, i):
        if i >= 0:
            return super()._term(i)
        r = self.work.execute('SELECT * FROM aux WHERE id=?', (i,)).fetchone()
        if r is None:
            raise ValueError('Missing auxiliary word')
        return r

    def _lookup(self, k, code, a, b):
        if a >= -1 and b >= -1:
            # -1 may also be an auxiliary ID; pair keys with negative children
            # cannot occur in the immutable positive namespace.
            if code >= 0 or a >= 0 and b >= 0:
                old = super()._lookup(k, code, a, b)
                if old is not None:
                    return old
        r = self.work.execute('SELECT id FROM aux WHERE level=? AND code=? AND a=? AND b=?',
                              (k, code, a, b)).fetchone()
        return None if r is None else r[0]

    def intern(self, k, code, a=-1, b=-1):
        old = self._lookup(k, code, a, b)
        if old is not None:
            return old
        if code >= 0:
            bits, ones = ((1 << k) if code in (0, 1, 4) else 0), ((1 << k) if code == 1 else 0)
            mask = self.intern(k, 4) if code < 2 else None
            shape = fixed.uniform(code, 1 << k)
        else:
            x, y = self.term(a), self.term(b)
            if x[1] != k-1 or y[1] != k-1:
                raise ValueError('Auxiliary child level differs')
            if x[2] == y[2] and x[2] >= 0:
                return self.intern(k, x[2])
            bits, ones = x[5]+y[5], x[6]+y[6]
            mask = None if a == x[7] and b == y[7] else self.intern(k, -1, x[7], y[7])
            shape = fixed.combine(self.shape(x[7]), self.shape(y[7]))
        i = self.next_aux; self.next_aux -= 1
        self.work.execute('INSERT INTO aux VALUES(?,?,?,?,?,?,?,?)',
                          (i, k, code, a, b, bits, ones, i if mask is None else mask))
        self.work.execute('INSERT INTO shapes VALUES(?,?,?,?,?,?,?)', (i, *shape))
        return i

    def fresh(self):
        # Auxiliary words grow; cached missing lookups are not immutable facts.
        self.lookup.cache_clear()
        self.work.execute('DELETE FROM bridge WHERE term IS NULL')

    def _parts(self, roots, lo, hi):
        if not 0 <= lo <= hi <= self.length(roots):
            raise ValueError('Source range outside word')
        answer, offset, todo = [], 0, []
        for i in roots:
            todo.append((i, offset)); offset += 1 << self.term(i)[1]
        todo.reverse()
        while todo:
            self.tick(); i, start = todo.pop(); r = self.term(i); size = 1 << r[1]
            if start >= hi or start+size <= lo:
                continue
            if lo <= start and start+size <= hi:
                answer.append(i)
            elif r[2] >= 0:
                n = min(hi, start+size)-max(lo, start)
                answer.extend(self.intern(k, r[2]) for k in range(n.bit_length()-1, -1, -1) if n & (1 << k))
            else:
                todo.extend(((r[4], start+size//2), (r[3], start)))
        return tuple(answer)

    def length(self, roots):
        return sum(1 << self.term(i)[1] for i in roots)

    def sub(self, roots, lo, hi):
        roots = tuple(roots)
        if lo == 0 and hi == self.length(roots):
            return roots
        parts = self.parts(roots, lo, hi)
        key = json.dumps(parts, separators=(',', ':'))
        old = self.work.execute('SELECT roots FROM ranges WHERE key=?', (key,)).fetchone()
        if old is not None:
            return tuple(json.loads(old[0]))
        n, pos, out = hi-lo, 0, []
        for k in range(n.bit_length()-1, -1, -1):
            if n & (1 << k):
                out.append(self.block(self.parts(parts, pos, pos+(1 << k)), k)); pos += 1 << k
        self.work.execute('INSERT OR IGNORE INTO ranges VALUES(?,?)', (key, json.dumps(out)))
        return tuple(out)

    def _block(self, pieces, k):
        self.tick()
        if len(pieces) == 1 and self.term(pieces[0])[1] == k:
            return pieces[0]
        key = json.dumps(pieces, separators=(',', ':'))
        old = self.work.execute('SELECT term FROM blocks WHERE key=? AND k=?', (key, k)).fetchone()
        if old is not None:
            return old[0]
        codes = {self.term(i)[2] for i in pieces}
        if len(codes) == 1 and next(iter(codes)) >= 0:
            out = self.intern(k, next(iter(codes)))
        else:
            if k == 0:
                raise ValueError('Nonatomic one-character range')
            half = 1 << (k-1)
            a = self.block(self.parts(pieces, 0, half), k-1)
            b = self.block(self.parts(pieces, half, 2*half), k-1)
            out = self.intern(k, -1, a, b)
        self.work.execute('INSERT INTO blocks VALUES(?,?,?)', (key, k, out))
        return out

    def find(self, roots, lo, hi, depth=0, reverse=False):
        """First/last inclusive boundary at a signed prefix depth."""
        todo, offset, base = [], 0, 0
        for i in roots:
            s = self.shape(i); todo.append((i, offset, base)); offset += s[0]; base += s[1]
        if not 0 <= lo <= hi <= offset:
            raise ValueError('Boundary search outside word')
        if not reverse:
            todo.reverse()
        while todo:
            self.tick(); i, start, base = todo.pop(); r, s = self.term(i), self.shape(i)
            stop = start+s[0]
            if stop < lo or start > hi or not base+s[2] <= depth <= base+s[3]:
                continue
            if r[2] >= 0:
                if r[2] in (2, 3):
                    pos = start+(depth-base)*(1 if r[2] == 2 else -1)
                    if max(start, lo) <= pos <= min(stop, hi):
                        return pos
                elif base == depth:
                    return min(stop, hi) if reverse else max(start, lo)
            else:
                x = self.shape(r[3]); left = (r[3], start, base)
                right = (r[4], start+x[0], base+x[1])
                todo.extend((left, right) if reverse else (right, left))
        return None

    def close(self):
        self.parts.cache_clear(); self.block.cache_clear(); super().close()


SCHEMA = '''
CREATE TABLE IF NOT EXISTS grammar(id INTEGER PRIMARY KEY,kind TEXT,value TEXT,chars INTEGER,bits INTEGER,
 core_chars INTEGER,core_bits INTEGER,cores INTEGER,types TEXT,UNIQUE(kind,value));
CREATE TABLE IF NOT EXISTS plans(id INTEGER PRIMARY KEY,roots TEXT UNIQUE,kind TEXT,cut INTEGER,
 children TEXT,gid INTEGER,candidate TEXT,difference TEXT);
CREATE TABLE IF NOT EXISTS scores(id INTEGER PRIMARY KEY,gid INTEGER,roots TEXT,children TEXT,
 matched INTEGER,mismatched INTEGER,witness TEXT,UNIQUE(gid,roots));
'''


class Grammar:
    def __init__(self, source, model, candidates):
        self.s, self.g, self.candidates = source, model, candidates
        self.db = source.work; self.db.executescript(SCHEMA)
        self.node = lru_cache(32768)(self._node)

    def _node(self, i):
        r = self.db.execute('SELECT * FROM grammar WHERE id=?', (i,)).fetchone()
        if r is None:
            raise ValueError('Missing skeleton node')
        return dict(id=r[0], kind=r[1], value=json.loads(r[2]), chars=r[3], bits=r[4], core_chars=r[5],
                    core_bits=r[6], cores=r[7], types=json.loads(r[8]))

    def add(self, kind, value):
        self.s.tick()
        key = json.dumps(value, separators=(',', ':'))
        old = self.db.execute('SELECT id FROM grammar WHERE kind=? AND value=?', (kind, key)).fetchone()
        if old is not None:
            return old[0]
        if kind == 'run':
            c, n = value
            if c not in '*()' or n < 1:
                raise ValueError('Invalid fringe run')
            chars, bits, cc, cb, cores, types = n, n if c == '*' else 0, 0, 0, 0, {}
        elif kind == 'core':
            n, j = value; s = self.g.summaries[self.candidates[n, j]]
            chars, bits, cc, cb, cores, types = s.chars, s.bits, s.chars, s.bits, 1, {f'{n},{j}': 1}
        elif kind == 'cat':
            a, b = (self.node(i) for i in value)
            chars, bits = a['chars']+b['chars'], a['bits']+b['bits']
            cc, cb, cores = a['core_chars']+b['core_chars'], a['core_bits']+b['core_bits'], a['cores']+b['cores']
            types = dict(a['types'])
            for t, count in b['types'].items():
                types[t] = types.get(t, 0)+count
        else:
            raise ValueError('Unknown skeleton operator')
        i = self.db.execute('INSERT INTO grammar(kind,value,chars,bits,core_chars,core_bits,cores,types) '
            'VALUES(?,?,?,?,?,?,?,?)', (kind, key, chars, bits, cc, cb, cores, json.dumps(types, sort_keys=True))).lastrowid
        return i

    def cat(self, a, b):
        if a is None:
            return b
        if b is None:
            return a
        x, y = self.node(a), self.node(b)
        if x['kind'] == y['kind'] == 'run' and x['value'][0] == y['value'][0]:
            return self.add('run', [x['value'][0], x['chars']+y['chars']])
        return self.add('cat', [a, b])


class Decompose:
    def __init__(self, source, g, candidates, frozen):
        self.s, self.g, self.candidates, self.frozen = source, g, candidates, frozen
        self.grammar = Grammar(source, g, candidates); self.compare = fixed.Compare(source, g)

    def plan(self, roots):
        roots = tuple(roots); key = json.dumps(roots, separators=(',', ':'))
        old = self.s.work.execute('SELECT id,gid FROM plans WHERE roots=?', (key,)).fetchone()
        if old is not None:
            return old
        self.s.tick(); n = self.s.length(roots)
        shape = self.s.prefix(roots, n)
        if shape[1] or shape[2]:
            raise ValueError('Decomposition needs a balanced sequence')
        children, cut, candidate, difference = [], None, None, None
        if n == 0:
            kind, gid = 'empty', None
        elif shape[3] == 0:
            kind, gid = 'bits', self.grammar.add('run', ['*', n])
        else:
            middle = n//2
            cuts = [v for v in (self.s.find(roots, 1, middle, reverse=True),
                                self.s.find(roots, middle, n-1)) if v is not None]
            if cuts:
                cut = min(cuts, key=lambda v: (abs(v-middle), v))
                left, right = self.plan(self.s.sub(roots, 0, cut)), self.plan(self.s.sub(roots, cut, n))
                kind, children = 'split', [left[0], right[0]]
                gid = self.grammar.cat(left[1], right[1])
            else:
                features = self.s.features(roots, n)
                candidate, _ = fixed.infer(features['H'], features['q'], self.frozen)
                if candidate is not None:
                    self.s.fresh(); difference = self.compare.difference(roots, self.candidates[candidate], True)
                if candidate is not None and difference is None:
                    kind, gid = 'hit', self.grammar.add('core', list(candidate))
                else:
                    child, interior = self.plan(self.s.sub(roots, 1, n-1))
                    children, kind = [child], 'miss'
                    gid = self.grammar.cat(self.grammar.add('run', ['(', 1]), interior)
                    gid = self.grammar.cat(gid, self.grammar.add('run', [')', 1]))
        i = self.s.work.execute('INSERT INTO plans(roots,kind,cut,children,gid,candidate,difference) VALUES(?,?,?,?,?,?,?)',
            (key, kind, cut, json.dumps(children), gid, json.dumps(candidate), json.dumps(difference))).lastrowid
        return i, gid


class Analyse:
    def __init__(self, source, plan_db, g, candidates):
        self.s, self.plan_db = source, plan_db
        self.grammar = Grammar(source, g, candidates)
        # Copy semantic grammar definitions in their original topological order,
        # without copying the old dictionary or using arbitrary nodes as atoms.
        for r in plan_db.execute('SELECT * FROM grammar ORDER BY id'):
            i = self.grammar.add(r[1], json.loads(r[2]))
            if i != r[0]:
                raise ValueError('Frozen skeleton ID domain differs')
        self.compare = fixed.Compare(source, g); self.candidates = candidates

    def score(self, gid, roots):
        key = json.dumps(tuple(roots), separators=(',', ':'))
        old = self.s.work.execute('SELECT id FROM scores WHERE gid=? AND roots=?', (gid, key)).fetchone()
        if old is not None:
            return old[0]
        self.s.tick(); node = self.grammar.node(gid)
        if self.s.length(roots) != node['chars']:
            raise ValueError('Skeleton/content length differs')
        children, matched, mismatched, witness = [], 0, 0, None
        if node['kind'] == 'core':
            self.s.fresh()
            witness = self.compare.difference(roots, self.candidates[tuple(node['value'])], False)
            if witness is None:
                matched = 1
            else:
                mismatched = 1
        elif node['kind'] == 'run':
            c = node['value'][0]
            if c == '*':
                if sum(self.s.term(i)[5] for i in roots) != node['chars']:
                    raise ValueError('Fringe bit-position mask differs')
            elif any(self.s.term(i)[2] != (2 if c == '(' else 3) for i in roots):
                raise ValueError('Fringe parenthesis mask differs')
        else:
            a, b = node['value']; cut = self.grammar.node(a)['chars']
            children = [self.score(a, self.s.sub(roots, 0, cut)), self.score(b, self.s.sub(roots, cut, node['chars']))]
            for index, child in enumerate(children):
                row = self.s.work.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?', (child,)).fetchone()
                matched += row[0]; mismatched += row[1]
                if witness is None and row[2] != 'null':
                    witness = json.loads(row[2])
                    witness['offset_char'] += cut if index else 0
        if matched+mismatched != node['cores']:
            raise ValueError('Core content partition differs')
        return self.s.work.execute('INSERT INTO scores(gid,roots,children,matched,mismatched,witness) VALUES(?,?,?,?,?,?)',
            (gid, key, json.dumps(children), matched, mismatched, json.dumps(witness))).lastrowid
