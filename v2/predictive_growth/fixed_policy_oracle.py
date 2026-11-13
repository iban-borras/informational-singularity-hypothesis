"""Independent B6l reference: whole-word P, paired bisimulation, own inverse.

Reuses the audited Graph/P kernel and source term format, not the closed-form
model builder, its metadata cache, bridge lookup, or classification functions.
"""
from functools import lru_cache
import sqlite3

from . import operation_state_graph as graph
from .runtime import digest


def reference(depth=21, threshold=100_000_000, policy=None):
    g = graph.Graph()
    z, o = g.add(graph.RUN, (1, 0)), g.add(graph.RUN, (1, 1))
    left, right = g.add(graph.OPEN), g.add(graph.CLOSE)
    wrap = lambda x: g.join([left, x, right])
    a, roots, choices, leaves = z, {(0, 0): wrap(z)}, [], [1]
    for n in range(1, depth+1):
        choice = policy[n-1] if policy is not None else 1+int(g.summaries[a].chars+3 <= threshold)
        choices.append(choice)
        parts, stage = [a], a
        for _ in range(n):
            parts.extend([wrap(stage), o])
            stage = g.prune(stage)
        a = g.join([*parts, z, o, g.add(graph.RUN, (choice, 0))])
        stage = a
        for j in range(n+1):
            roots[n, j] = wrap(stage)
            if j < n:
                stage = g.prune(stage)
        leaves.append(g.summaries[stage].chars)
    return g, roots, dict(depth=depth, threshold_chars=threshold, seed=0, absolute_suffix=1,
                         policy=choices, leaf_lengths=leaves,
                         types=[dict(n=n, j=j, chars=g.summaries[r].chars) for (n, j), r in roots.items()])


class Oracle:
    def __init__(self, source, work, g, guard=lambda: None):
        self.g, self.guard, self.calls = g, guard, 0
        self.db = sqlite3.connect(source.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
        self.db.execute('PRAGMA query_only=ON')
        self.db.execute('PRAGMA cache_size=-32768')
        self.work = sqlite3.connect(work)
        self.work.execute('PRAGMA cache_size=-32768')
        self.work.executescript('''
          CREATE TABLE IF NOT EXISTS shape(i INTEGER PRIMARY KEY,n,d,lo,hi,head,tail);
          CREATE TABLE IF NOT EXISTS eq(i,code,node,pos,k,masked,answer,
            PRIMARY KEY(i,code,node,pos,k,masked));
          CREATE TABLE IF NOT EXISTS binding(key TEXT PRIMARY KEY,value TEXT);
        ''')
        binding = digest(g.nodes)
        if self.work.execute("SELECT value FROM binding WHERE key='model'").fetchone() != (binding,):
            self.work.execute('DELETE FROM eq')
            self.work.execute("INSERT OR REPLACE INTO binding VALUES('model',?)", (binding,))
        self.term = lru_cache(32768)(self._term)
        self.shape = lru_cache(32768)(self._shape)

    def tick(self):
        self.calls += 1
        if self.calls % 1024 == 1:
            self.guard()

    def _term(self, i):
        r = self.db.execute('SELECT * FROM terms WHERE id=?', (i,)).fetchone()
        if r is None:
            raise ValueError('Oracle source term absent')
        return r

    def _shape(self, i):
        self.tick()
        old = self.work.execute('SELECT n,d,lo,hi,head,tail FROM shape WHERE i=?', (i,)).fetchone()
        if old is not None:
            return old
        r = self.term(i); size = 2**r[1]
        if r[2] >= 0:
            d = size if r[2] == 2 else -size if r[2] == 3 else 0
            out = (size, d, min(0, d), max(0, d), size if not d else 0, size if not d else 0)
        else:
            a, b = self.shape(r[3]), self.shape(r[4])
            out = self.join(a, b)
        self.work.execute('INSERT INTO shape VALUES(?,?,?,?,?,?,?)', (i, *out))
        return out

    @staticmethod
    def join(a, b):
        return (a[0]+b[0], a[1]+b[1], min(a[2], a[1]+b[2]), max(a[3], a[1]+b[3]),
                a[4]+b[4] if a[4] == a[0] else a[4], b[5]+a[5] if b[5] == b[0] else b[5])

    def prefix(self, roots, length):
        out = (0, 0, 0, 0, 0, 0)
        def take(i, n):
            r = self.term(i); size = 2**r[1]
            if n == size:
                return self.shape(i)
            if r[2] >= 0:
                d = n if r[2] == 2 else -n if r[2] == 3 else 0
                return (n, d, min(0, d), max(0, d), n if d == 0 else 0, n if d == 0 else 0)
            half = size//2
            return take(r[3], n) if n <= half else self.join(self.shape(r[3]), take(r[4], n-half))
        for i in roots:
            if not length:
                break
            n = min(length, 2**self.term(i)[1]); out = self.join(out, take(i, n)); length -= n
        if length:
            raise ValueError('Oracle prefix outside domain')
        return out

    def normalize(self, node, pos, k):
        size = 2**k
        if pos < 0 or pos+size > self.g.summaries[node].chars:
            raise ValueError('Oracle model slice outside word')
        while self.g.nodes[node][0] == graph.CONCAT:
            a, b = self.g.nodes[node][1]; cut = self.g.summaries[a].chars
            if pos+size <= cut:
                node = a
            elif pos >= cut:
                node, pos = b, pos-cut
            else:
                break
        return node, pos

    def symbol(self, node, masked):
        s = self.g.summaries[node]
        if s.chars == s.bits:
            if masked:
                return 4
            if s.ones == 0 or s.ones == s.bits:
                return int(s.ones != 0)
        if abs(s.delta) == s.chars:
            return 2 if s.delta > 0 else 3
        return -1

    def children(self, i, code):
        if code >= 0:
            return (-1, code), (-1, code)
        r = self.term(i)
        return (r[3], self.term(r[3])[2]), (r[4], self.term(r[4])[2])

    def equal(self, i, code, node, pos, k, masked):
        self.tick(); node, pos = self.normalize(node, pos, k)
        m = self.symbol(node, masked)
        if m >= 0:
            return code >= 0 and code == m
        key = (i, code, node, pos, k, int(masked))
        old = self.work.execute('SELECT answer FROM eq WHERE i=? AND code=? AND node=? AND pos=? AND k=? AND masked=?', key).fetchone()
        if old is not None:
            return bool(old[0])
        if k == 0:
            raise ValueError('Oracle unknown atom')
        a, b = self.children(i, code)
        answer = self.equal(*a, node, pos, k-1, masked) and self.equal(*b, node, pos+2**(k-1), k-1, masked)
        self.work.execute('INSERT INTO eq VALUES(?,?,?,?,?,?,?)', (*key, int(answer)))
        return answer

    def difference(self, roots, node, masked):
        length = sum(2**self.term(i)[1] for i in roots)
        expected = self.g.summaries[node].chars
        limit = min(length, expected)
        offset = 0
        pending = [(i, self.term(i)[2], self.term(i)[1]) for i in reversed(roots)]
        while pending and offset < limit:
            i, code, k = pending.pop(); ref = i, code
            if offset+2**k > limit:
                a, b = self.children(*ref)
                pending.extend([(*b, k-1), (*a, k-1)])
                continue
            if not self.equal(*ref, node, offset, k, masked):
                pos = offset
                while k > 0:
                    a, b = self.children(*ref); k -= 1
                    if self.equal(*a, node, pos, k, masked):
                        ref, pos = b, pos+2**k
                    else:
                        ref = a
                mn, _ = self.normalize(node, pos, 0)
                out = dict(kind='symbol', offset_char=pos, source_symbol='01()*'[ref[1]],
                           model_symbol='01()*'[self.symbol(mn, masked)])
                if length != expected:
                    out.update(source_chars=length, model_chars=expected)
                return out
            offset += 2**k
        return dict(kind='length', source_chars=length, model_chars=expected) if length != expected else None

    def classify(self, masks, contents, size, frozen, candidates):
        shape = self.prefix(masks, size)
        H, q = shape[3], self.prefix(masks, size-1)[5]
        if shape[1] or shape[2] or H < 1:
            raise ValueError('Oracle input not a balanced module')
        key, reason = None, None
        if H < 1 or q < 1:
            reason = 'invalid-H-q'
        elif H == 1:
            for n, length in enumerate(frozen['leaf_lengths']):
                if q == length:
                    key = n, n
            if key is None:
                reason = 'leaf-length-outside-library'
        else:
            a = 2 if q % 2 else 1
            j = (q-3-a)//2; n = H+j-1
            if j < 0 or n <= j or n > frozen['depth']:
                reason = 'index-outside-library'
            elif frozen['policy'][n-1] != a:
                reason = 'policy-value-differs'
            else:
                key = n, j
        result = dict(chars=size, H=H, q=q, n=None, j=None, reason=reason,
                      mask_difference=None, content_difference=None, state='outside-model-index')
        if key is not None:
            result.update(n=key[0], j=key[1])
            mismatch = self.difference(masks, candidates[key], True)
            result.update(mask_difference=mismatch, state='outside-model-mask')
            if mismatch is None:
                mismatch = self.difference(contents, candidates[key], False)
                result.update(content_difference=mismatch,
                              state='same-mask-content-mismatch' if mismatch else 'model-compatible-identical-word')
        return result

    def close(self):
        self.work.rollback(); self.work.close(); self.db.close()
        self.term.cache_clear(); self.shape.cache_clear()
