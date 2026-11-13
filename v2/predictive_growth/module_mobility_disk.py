"""B6i disk revision: one exact, transactional dyadic DAG for every scale."""
from functools import lru_cache
import math
import sqlite3

from . import module_mobility as model
from . import operation_state_graph as graph


SCHEMA = '''
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS terms(
 id INTEGER PRIMARY KEY, level INTEGER NOT NULL, code INTEGER NOT NULL,
 a INTEGER NOT NULL, b INTEGER NOT NULL, bits INTEGER NOT NULL,
 ones INTEGER NOT NULL, mask INTEGER NOT NULL, UNIQUE(level,code,a,b));
CREATE TABLE IF NOT EXISTS fragments(
 id INTEGER PRIMARY KEY, node INTEGER NOT NULL, lo INTEGER NOT NULL,
 level INTEGER NOT NULL, term INTEGER NOT NULL, a INTEGER NOT NULL,
 b INTEGER NOT NULL, UNIQUE(node,lo,level));
CREATE TABLE IF NOT EXISTS modules(
 level INTEGER NOT NULL, module INTEGER NOT NULL, start_char INTEGER NOT NULL,
 stop_char INTEGER NOT NULL, start_bit INTEGER NOT NULL, stop_bit INTEGER NOT NULL,
 mask_root INTEGER NOT NULL, content_root INTEGER NOT NULL, content_proof INTEGER NOT NULL,
 ones INTEGER NOT NULL, PRIMARY KEY(level,module));
'''
MODULE_COLUMNS = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit',
                  'mask_root', 'content_root', 'content_proof', 'ones')


class Sequence:
    def __init__(self, store, counts=False):
        self.store, self.counts = store, counts

    def __getitem__(self, i):
        r = self.store.term(i)
        if self.counts:
            return r[5:7]
        return [r[1], r[2]] if r[2] >= 0 else [r[1], r[3], r[4]]


class Store:
    """Bounded Python caches; exact SQL keys, never word-hash equality.

    A fragment proves its content once. The syntax mask is the deterministic
    homomorphism 0,1 -> *, stored and independently checked for every term.
    """
    def __init__(self, path, g, guard=lambda: None, progress=lambda *a: None, cache=32768):
        self.g, self.guard, self.progress = g, guard, progress
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA cache_size=-65536')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA mmap_size=0')
        self.db.executescript(SCHEMA)
        self.next_term = self.db.execute('SELECT COALESCE(MAX(id)+1,0) FROM terms').fetchone()[0]
        self.next_fragment = self.db.execute('SELECT COALESCE(MAX(id)+1,0) FROM fragments').fetchone()[0]
        self.calls, self.hits = 0, 0
        self.term = lru_cache(cache)(self._term)
        self.find = lru_cache(cache)(self._find)
        self.intern = lru_cache(cache)(self._intern)
        self.terms, self.counts = Sequence(self), Sequence(self, True)

    def _term(self, i):
        row = self.db.execute('SELECT * FROM terms WHERE id=?', (i,)).fetchone()
        if row is None:
            raise ValueError('Absent canonical term')
        return row

    def _intern(self, level, code, a, b, bits, ones, mask):
        old = self.db.execute('SELECT id FROM terms WHERE level=? AND code=? AND a=? AND b=?',
                              (level, code, a, b)).fetchone()
        if old:
            return old[0]
        i = self.next_term
        self.next_term += 1
        self.db.execute('INSERT INTO terms VALUES(?,?,?,?,?,?,?,?)',
                        (i, level, code, a, b, bits, ones, i if mask == -1 else mask))
        return i

    def uniform(self, level, code):
        size = 1 << level
        mask = self.uniform(level, 4) if code < 2 else -1
        return self.intern(level, code, -1, -1, size if code in (0, 1, 4) else 0,
                           size if code == 1 else 0, mask)

    def pair(self, level, a, b, is_mask=False):
        x, y = self.term(a), self.term(b)
        if x[2] == y[2] and x[2] >= 0:
            return self.uniform(level, x[2])
        mask = -1 if is_mask else self.pair(level, x[7], y[7], True)
        return self.intern(level, -1, a, b, x[5]+y[5], x[6]+y[6], mask)

    def build(self, node, lo, level):
        self.calls += 1
        if self.calls % 1024 == 1:
            self.guard()
            self.progress(self)
        size = 1 << level
        node, lo = model.norm(self.g, node, lo, size)
        try:
            old = self.find(node, lo, level)
        except KeyError:
            old = None
        if old is not None:
            self.hits += 1
            return old
        s = self.g.summaries[node]
        tag = self.g.nodes[node][0]
        a = b = -1
        if s.chars == s.bits and s.ones in (0, s.bits):
            term = self.uniform(level, int(s.ones > 0))
        elif not level:
            if tag not in (graph.OPEN, graph.CLOSE):
                raise ValueError('Unknown exact source symbol')
            term = self.uniform(0, 2 if tag == graph.OPEN else 3)
        else:
            a, left = self.build(node, lo, level-1)
            b, right = self.build(node, lo+size//2, level-1)
            term = self.pair(level, left, right)
        i = self.next_fragment
        self.next_fragment += 1
        self.db.execute('INSERT INTO fragments VALUES(?,?,?,?,?,?,?)', (i, node, lo, level, term, a, b))
        return i, term

    def _find(self, node, lo, level):
        row = self.db.execute('SELECT id,term FROM fragments WHERE node=? AND lo=? AND level=?',
                              (node, lo, level)).fetchone()
        if row is None:
            # lru_cache does not cache exceptions, so negative lookups never go stale.
            raise KeyError((node, lo, level))
        return row

    def difference(self, a, b):
        return model.Canonical.difference(self, a, b)

    def module(self, level, j):
        size, start = 1 << level, j << level
        proof, term = self.build(self.g.root, start, level)
        row = dict(module=j, start_char=start, stop_char=start+size,
                   start_bit=model.rank(self.g, start), stop_bit=model.rank(self.g, start+size),
                   mask_root=self.term(term)[7], content_root=term, content_proof=proof,
                   ones=self.term(term)[6])
        self.db.execute('INSERT INTO modules VALUES(?,?,?,?,?,?,?,?,?,?)',
                        (level, *(row[k] for k in MODULE_COLUMNS)))
        self.db.commit()  # A module and all of its shared proof dependencies commit together.
        return row

    def rows(self, level):
        return [dict(zip(MODULE_COLUMNS, r)) for r in self.db.execute(
            'SELECT '+','.join(MODULE_COLUMNS)+' FROM modules WHERE level=? ORDER BY module', (level,))]

    def close(self):
        self.db.rollback()
        self.db.close()
        for f in (self.term, self.find, self.intern):
            f.cache_clear()


def scale(store, level):
    """Same scientific summaries as v1; shared-store counts are global telemetry."""
    g = store.g
    size, total = 1 << level, g.summaries[g.root].chars
    count, rem = divmod(total, size)
    rows = store.rows(level)
    exact = model.exact_source(g)
    if [r['module'] for r in rows] != list(range(len(rows))) or len(rows) > count or (rows and not exact):
        raise ValueError('Committed module prefix differs')
    if exact:
        for j in range(len(rows), count):
            store.guard()
            rows.append(store.module(level, j))
            store.progress(store)
    groups = model.classes(store, rows, level, store.guard)
    mobile = {j for c in groups if c['status'] == 'mobile' for j in c['modules']}
    summary = dict(level=level, width_chars=size, source_chars=total, source_bits=g.summaries[g.root].bits,
        full_modules=count, resolved_modules=len(rows), unresolved_modules=count-len(rows),
        status='closed' if exact else 'unresolved-source',
        unresolved_reason='' if exact else 'opaque-or-mixed-run-source; whole census left unresolved',
        remainder=dict(start_char=count*size, stop_char=total, chars=rem,
                       start_bit=model.rank(g, count*size) if exact else None,
                       stop_bit=g.summaries[g.root].bits, fixed=True),
        classes=len(groups), mobile_classes=sum(c['status'] == 'mobile' for c in groups),
        flat_classes=sum(c['status'] == 'flat' for c in groups),
        singleton_classes=sum(c['status'] == 'singleton' for c in groups),
        mobile_chars=len(mobile)*size,
        mobile_bits=sum(r['stop_bit']-r['start_bit'] for r in rows if r['module'] in mobile),
        structured_mobile_classes=sum(c['status'] == 'mobile' and not c['bit_only'] for c in groups),
        bit_only_mobile_classes=sum(c['status'] == 'mobile' and c['bit_only'] for c in groups),
        arrangements_log2_approx=math.fsum(c['arrangements_log2_approx'] for c in groups) if exact else None,
        counterfactuals_computed=0, scale_units='structural-characters')
    return rows, groups, summary
