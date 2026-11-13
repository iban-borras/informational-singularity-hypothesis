"""Versioned B6m oracle: exact canonical ranges, without aligned-leaf replay."""
from functools import lru_cache
import json

from . import recursive_core_fringe_oracle as original


class Words:
    """Independent dyadic word interning in the verifier's private namespace.

    Nonnegative keys reuse the certified immutable source dictionary. Negative
    keys belong ONLY to v_words, never to the certificate's auxiliary table.
    Equality uses exact ordered definitions, not fingerprints or bit counts.
    """
    def __init__(self, reader):
        self.r, self.db = reader, reader.work
        self.calls = self.created = self.normalized = 0
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS v_words(id INTEGER PRIMARY KEY,k,code,a,b,UNIQUE(k,code,a,b));
          CREATE TABLE IF NOT EXISTS v_origins(origin INTEGER PRIMARY KEY,word INTEGER);
          CREATE TABLE IF NOT EXISTS v_slices(word,lo,k,result,PRIMARY KEY(word,lo,k));
          CREATE TABLE IF NOT EXISTS v_blocks(view TEXT,lo,k,result,PRIMARY KEY(view,lo,k));
        ''')
        self.node = lru_cache(32768)(self._node)
        self.source_lookup = lru_cache(32768)(self._source_lookup)
        self.intern = lru_cache(32768)(self._intern)
        self.origin = lru_cache(32768)(self._origin)
        self.slice = lru_cache(32768)(self._slice)
        self.block = lru_cache(16384)(self._block)

    def tick(self):
        self.calls += 1; self.r.tick()

    def _node(self, key):
        if key >= 0:
            row = self.r.term(key)
            return row[1:5]
        row = self.db.execute('SELECT k,code,a,b FROM v_words WHERE id=?', (-key,)).fetchone()
        if row is None:
            raise ValueError('Patch1 canonical word absent')
        return row

    def _source_lookup(self, k, code, a, b):
        if code < 0 and (a < 0 or b < 0):
            return None
        row = self.r.db.execute('SELECT id FROM terms WHERE level=? AND code=? AND a=? AND b=?',
                                (k, code, a, b)).fetchone()
        return None if row is None else row[0]

    def _intern(self, k, code, a=-1, b=-1):
        self.tick()
        if not 0 <= k <= 62 or not -1 <= code <= 4:
            raise ValueError('Patch1 invalid canonical definition')
        if code < 0:
            x, y = self.node(a), self.node(b)
            if k == 0 or x[0] != k-1 or y[0] != k-1:
                raise ValueError('Patch1 canonical child level differs')
            if x[1] == y[1] and x[1] >= 0:
                return self.intern(k, x[1])
        elif (a, b) != (-1, -1):
            raise ValueError('Patch1 uniform word has children')
        old = self.source_lookup(k, code, a, b)
        if old is not None:
            return old
        row = self.db.execute('SELECT id FROM v_words WHERE k=? AND code=? AND a=? AND b=?',
                              (k, code, a, b)).fetchone()
        if row is not None:
            return -row[0]
        self.created += 1
        return -self.db.execute('INSERT INTO v_words(k,code,a,b) VALUES(?,?,?,?)',
                                 (k, code, a, b)).lastrowid

    def _origin(self, i):
        self.tick()
        if i >= 0:
            return i
        old = self.db.execute('SELECT word FROM v_origins WHERE origin=?', (i,)).fetchone()
        if old is not None:
            return old[0]
        r = self.r.term(i); k, code = r[1:3]
        if code >= 0:
            out = self.intern(k, code)
        else:
            if k == 0 or self.r.term(r[3])[1] != k-1 or self.r.term(r[4])[1] != k-1:
                raise ValueError('Patch1 original child level differs')
            out = self.intern(k, -1, self.origin(r[3]), self.origin(r[4]))
        self.db.execute('INSERT INTO v_origins VALUES(?,?)', (i, out))
        return out

    def _slice(self, word, lo, k):
        self.tick(); level, code, a, b = self.node(word); size = 1 << k
        if not 0 <= k <= level or not 0 <= lo <= (1 << level)-size:
            raise ValueError('Patch1 slice outside dyadic word')
        if lo == 0 and k == level:
            return word
        if code >= 0:
            return self.intern(k, code)
        cut = 1 << (level-1)
        if lo+size <= cut:
            return self.slice(a, lo, k)
        if lo >= cut:
            return self.slice(b, lo-cut, k)
        old = self.db.execute('SELECT result FROM v_slices WHERE word=? AND lo=? AND k=?', (word, lo, k)).fetchone()
        if old is not None:
            return old[0]
        if k == 0:
            raise ValueError('Patch1 atomic slice crosses a boundary')
        half = size//2
        result = self.intern(k, -1, self.slice(word, lo, k-1), self.slice(word, lo+half, k-1))
        self.db.execute('INSERT INTO v_slices VALUES(?,?,?,?)', (word, lo, k, result))
        self.normalized += 1
        return result

    def _block(self, keys, lo, k):
        self.tick(); offset = 0; size = 1 << k
        for word in keys:
            length = 1 << self.node(word)[0]
            if offset <= lo and lo+size <= offset+length:
                return self.slice(word, lo-offset, k)
            offset += length
        if not 0 <= lo or lo+size > offset:
            raise ValueError('Patch1 block outside forest')
        view = json.dumps(keys, separators=(',', ':'))
        old = self.db.execute('SELECT result FROM v_blocks WHERE view=? AND lo=? AND k=?', (view, lo, k)).fetchone()
        if old is not None:
            return old[0]
        if k == 0:
            raise ValueError('Patch1 atomic block crosses forest boundaries')
        half = size//2
        out = self.intern(k, -1, self.block(keys, lo, k-1), self.block(keys, lo+half, k-1))
        self.db.execute('INSERT INTO v_blocks VALUES(?,?,?,?)', (view, lo, k, out))
        self.normalized += 1
        return out

    def equal(self, left, right):
        a, b = tuple(map(self.origin, left)), tuple(map(self.origin, right))
        if a == b:
            return True
        n = sum(1 << self.node(w)[0] for w in a)
        if n != sum(1 << self.node(w)[0] for w in b):
            return False
        pos = 0
        for k in reversed(range(n.bit_length())):
            if n & (1 << k):
                if self.block(a, pos, k) != self.block(b, pos, k):
                    return False
                pos += 1 << k
        return True

    def close(self):
        for f in (self.node, self.source_lookup, self.intern, self.origin, self.slice, self.block):
            f.cache_clear()


class Reader(original.Reader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.words = Words(self)

    def same(self, left, right):
        return self.words.equal(left, right)

    def same_term(self, a, b):
        return self.words.origin(a) == self.words.origin(b)

    def close(self):
        self.words.close(); super().close()
