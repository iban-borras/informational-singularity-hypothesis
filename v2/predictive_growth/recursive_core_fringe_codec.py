"""B6m exact mask-code accounting. No target bit values enter this compiler."""
import json
from functools import lru_cache

from . import operation_state_graph as graph


def gamma(n):
    if n < 1:
        raise ValueError('Gamma codes require positive integers')
    return 2*n.bit_length()-1


class Codec:
    def __init__(self, db, mode, namespace='bank'):
        if mode not in ('dyadic', 'inline', 'reference'):
            raise ValueError('Unknown codec')
        self.db, self.mode, self.name = db, mode, namespace+'/'+mode
        self.db.execute('CREATE TABLE IF NOT EXISTS codec(name TEXT,id INTEGER,kind TEXT,value TEXT,'
                        'bits INTEGER,PRIMARY KEY(name,id),UNIQUE(name,kind,value))')
        self.next = self.db.execute('SELECT COALESCE(MAX(id)+1,0) FROM codec WHERE name=?', (self.name,)).fetchone()[0]
        self.node = lru_cache(16384)(self._node)
        self.term = lru_cache(16384)(self._term)
        self.model = lru_cache(16384)(self._model)
        self.skeleton = lru_cache(16384)(self._skeleton)

    def _node(self, i):
        row = self.db.execute('SELECT kind,value FROM codec WHERE name=? AND id=?', (self.name, i)).fetchone()
        if row is None:
            raise ValueError('Missing codec node')
        return row[0], json.loads(row[1])

    def add(self, kind, value):
        raw = json.dumps(value, separators=(',', ':'))
        row = self.db.execute('SELECT id FROM codec WHERE name=? AND kind=? AND value=?', (self.name, kind, raw)).fetchone()
        if row is not None:
            return row[0]
        i = self.next
        if kind == 'run':
            c, n = value
            if c not in '*()' or n < 1:
                raise ValueError('Invalid code run')
            bits = 4+gamma(n)  # tag, alphabet code, positive length
        elif kind == 'cat':
            a, b = value
            if not 0 <= a < i or not 0 <= b < i:
                raise ValueError('Non-topological code references')
            bits = 2+gamma(i-a)+gamma(i-b)
        elif kind == 'core':
            bits = 2+gamma(value[0]+1)+gamma(value[1]+1)
        else:
            raise ValueError('Unknown code operator')
        self.db.execute('INSERT INTO codec VALUES(?,?,?,?,?)', (self.name, i, kind, raw, bits))
        self.next += 1
        return i

    def join(self, nodes):
        nodes = list(nodes)
        while len(nodes) > 1:
            nodes = [self.add('cat', nodes[i:i+2]) if i+1 < len(nodes) else nodes[i] for i in range(0, len(nodes), 2)]
        return nodes[0] if nodes else None

    def _term(self, i):
        self.source.tick(); r = self.source.term(i)
        if r[2] >= 0:
            if r[2] not in (2, 3, 4):
                raise ValueError('Bit value entered mask codec')
            return self.add('run', ['01()*'[r[2]], 1 << r[1]])
        return self.add('cat', [self.term(r[3]), self.term(r[4])])

    def _model(self, node):
        self.source.tick(); tag, value = self.g.nodes[node]
        s = self.g.summaries[node]
        if s.bits == s.chars and s.chars:
            return self.add('run', ['*', s.chars])
        if tag in (graph.OPEN, graph.CLOSE):
            return self.add('run', ['(' if tag == graph.OPEN else ')', 1])
        if tag == graph.CONCAT:
            return self.add('cat', [self.model(i) for i in value])
        raise ValueError('Non-mask model node')

    def _skeleton(self, i):
        self.source.tick(); n = self.grammar.node(i)
        if n['kind'] == 'run':
            return self.add('run', n['value'])
        if n['kind'] == 'cat':
            return self.add('cat', [self.skeleton(c) for c in n['value']])
        if self.mode == 'reference':
            return self.add('core', n['value'])
        return self.model(self.candidates[tuple(n['value'])])

    def compile(self, source, grammar, g, candidates, classes, plans, overhead):
        self.source, self.grammar, self.g, self.candidates = source, grammar, g, candidates
        if self.mode != 'dyadic':
            types = sorted({tuple(map(int, t.split(','))) for c in classes
                            for t in grammar.node(plans[c['key']]['gid'])['types']})
            for key in types:
                if self.mode == 'reference':
                    self.add('core', list(key))
                else:
                    self.model(candidates[key])
        roots = []
        for c in classes:
            if self.mode == 'dyadic':
                roots.append(self.join(self.term(i) for i in c['masks']))
            else:
                roots.append(self.skeleton(plans[c['key']]['gid']))
        count, body = self.db.execute('SELECT COUNT(*),COALESCE(SUM(bits),0) FROM codec WHERE name=?', (self.name,)).fetchone()
        # Version=1; counts use gamma(nonnegative+1). Root distance is positive.
        header = gamma(1)+gamma(count+1)+gamma(len(roots)+1)
        root_bits = sum(gamma(count-i) for i in roots)
        return dict(nodes=count, roots=roots, header_bits=header, definition_bits=body,
                    root_bits=root_bits, recipe_bits=header+body+root_bits,
                    library_bits=overhead if self.mode == 'reference' else 0,
                    total_bits=header+body+root_bits+(overhead if self.mode == 'reference' else 0))


def encode(nodes, roots):
    """Literal reference encoder for bounded synthetic round trips, MSB first."""
    def integer(n):
        return '0'*(n.bit_length()-1)+bin(n)[2:]
    out = integer(1)+integer(len(nodes)+1)+integer(len(roots)+1)
    for i, (kind, value) in enumerate(nodes):
        if kind == 'run':
            out += '00'+format('*()'.index(value[0]), '02b')+integer(value[1])
        elif kind == 'cat':
            out += '01'+integer(i-value[0])+integer(i-value[1])
        elif kind == 'core':
            out += '10'+integer(value[0]+1)+integer(value[1]+1)
        else:
            raise ValueError('Unknown literal code')
    return out+''.join(integer(len(nodes)-i) for i in roots)
