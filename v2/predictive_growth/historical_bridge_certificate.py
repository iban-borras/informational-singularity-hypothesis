"""B6q directed read-only recovery of already verified B6m certificates."""
from functools import lru_cache
import json
import sqlite3


class Limit(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Reader:
    def __init__(self, source, analysis, guard=lambda: None, max_queries=4096):
        self.guard, self.max_queries = guard, max_queries
        self.queries = self.returned_bytes = self.vm_steps = 0
        self.records = []
        self.dbs = {}
        for name, path in [('source', source), ('analysis', analysis)]:
            db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            db.execute('PRAGMA cache_size=-8192')
            db.execute('PRAGMA mmap_size=0')
            db.set_progress_handler(self.progress, 1000)
            self.dbs[name] = db
        self.row = lru_cache(4096)(self._row)
        self.term = lru_cache(4096)(self._term)

    def progress(self):
        self.vm_steps += 1000
        self.guard()
        return int(self.vm_steps > 10_000_000)

    def _row(self, table, ident):
        self.guard()
        require(table in ('scores', 'grammar', 'aux', 'terms'), 'Unknown certificate table')
        if self.queries >= self.max_queries:
            raise Limit('certificate-query-ceiling')
        db = self.dbs['source' if table == 'terms' else 'analysis']
        try:
            raw = db.execute(f'SELECT * FROM {table} WHERE id=?', (ident,)).fetchone()
        except sqlite3.OperationalError:
            self.guard()
            if self.vm_steps > 10_000_000:
                raise Limit('sqlite-vm-ceiling') from None
            raise
        self.queries += 1
        require(raw is not None, f'Missing {table}/{ident}')
        row = dict(raw)
        self.returned_bytes += len(json.dumps(row).encode())
        if self.returned_bytes > 4 << 20:
            raise Limit('certificate-row-byte-ceiling')
        self.records.append(dict(table=table, row=row))
        return row

    def grammar(self, ident):
        row = self.row('grammar', ident)
        require(row['kind'] in ('cat', 'core', 'run'), 'Unknown grammar operator')
        require(0 <= row['bits'] <= row['chars'] and row['chars'] > 0, 'Grammar size')
        return row

    def _term(self, ident):
        row = self.row('terms' if ident >= 0 else 'aux', ident)
        k, c = row['level'], row['code']
        require(0 <= k <= 62 and c in (-1, 0, 1, 2, 3), 'Invalid content term')
        n = 1 << k
        require(0 <= row['ones'] <= row['bits'] <= n, 'Term count range')
        if c >= 0:
            require(row['bits'] == (n if c < 2 else 0) and row['ones'] == (n if c == 1 else 0), 'Uniform counts')
        else:
            require(k > 0, 'Nonuniform atom')
            for child in (row['a'], row['b']):
                require((0 <= child < ident) if ident >= 0 else (child >= 0 or ident < child < 0), 'Term topology')
        return row

    def dimensions(self, roots):
        rows = [self.term(i) for i in roots]
        return sum(1 << r['level'] for r in rows), sum(r['bits'] for r in rows)

    def rank(self, roots, stop):
        require(0 <= stop <= self.dimensions(roots)[0], 'Rank outside roots')
        total, todo = 0, list(reversed(roots))
        while todo and stop:
            row = self.term(todo.pop()); n = 1 << row['level']
            if stop >= n:
                total += row['bits']; stop -= n
            elif row['code'] >= 0:
                total += stop if row['code'] < 2 else 0; stop = 0
            else:
                todo.extend((row['b'], row['a']))
        require(stop == 0, 'Rank incomplete')
        return total

    def expand(self, roots, ceiling=65536):
        n, bits = self.dimensions(roots)
        if n > ceiling:
            raise Limit('core-character-ceiling')
        todo, parts = list(reversed(roots)), []
        while todo:
            row = self.term(todo.pop())
            if row['code'] >= 0:
                parts.append('01()'[row['code']] * (1 << row['level']))
            else:
                a, b = self.term(row['a']), self.term(row['b'])
                require(a['level'] == b['level'] == row['level']-1, 'Child level')
                require(a['bits']+b['bits'] == row['bits'] and a['ones']+b['ones'] == row['ones'], 'Child counts')
                todo.extend((row['b'], row['a']))
        text = ''.join(parts)
        require(len(text) == n and sum(c in '01' for c in text) == bits, 'Expanded counts')
        return text

    def symbol(self, roots, position):
        require(0 <= position < self.dimensions(roots)[0], 'Symbol outside roots')
        for ident in roots:
            row = self.term(ident); n = 1 << row['level']
            if position >= n:
                position -= n
                continue
            while row['code'] < 0:
                half = 1 << (row['level']-1)
                child = row['b'] if position >= half else row['a']
                position %= half
                following = self.term(child)
                require(following['level'] == row['level']-1, 'Symbol child level')
                row = following
            return '01()'[row['code']]
        raise ValueError('Symbol traversal incomplete')

    def recover(self, descriptor, mismatched):
        """All mismatched core occurrences, or the first exact core of a control."""
        root = self.row('scores', descriptor['score_id'])
        require(root['gid'] == descriptor['grammar_root'], 'Root grammar binding')
        require((root['matched'], root['mismatched']) == (descriptor['matched_cores'], descriptor['mismatched_cores']), 'Root score binding')
        cores, path = [], []
        todo = [(root['id'], 0, 0, ())]
        while todo:
            sid, char, bit, ancestry = todo.pop()
            require(sid not in ancestry and len(ancestry) < 256, 'Score topology/depth')
            score = self.row('scores', sid); node = self.grammar(score['gid'])
            require(score['matched']+score['mismatched'] == node['cores'], 'Core partition')
            if mismatched and score['mismatched'] == 0:
                continue
            path.append(dict(score_id=sid, grammar_id=node['id'], start_char=char, start_bit=bit))
            children, value = json.loads(score['children']), json.loads(node['value'])
            if node['kind'] == 'cat':
                require(len(children) == len(value) == 2, 'CAT arity')
                gs = [self.grammar(i) for i in value]; ss = [self.row('scores', i) for i in children]
                require([s['gid'] for s in ss] == value, 'Child grammar binding')
                for k in ('chars', 'bits', 'cores'):
                    require(sum(g[k] for g in gs) == node[k], f'CAT {k}')
                for k in ('matched', 'mismatched'):
                    require(sum(s[k] for s in ss) == score[k], f'CAT {k}')
                todo.append((children[1], char+gs[0]['chars'], bit+gs[0]['bits'], ancestry+(sid,)))
                todo.append((children[0], char, bit, ancestry+(sid,)))
            elif node['kind'] == 'core':
                require(not children and node['cores'] == 1, 'CORE arity')
                roots = json.loads(score['roots'])
                require(self.dimensions(roots) == (node['chars'], node['bits']), 'Core root dimensions')
                witness = json.loads(score['witness'])
                if mismatched:
                    require(witness is not None and 0 <= witness['offset_char'] < node['chars'], 'Core witness')
                cores.append(dict(type=value, score_id=sid, grammar_id=node['id'], roots=roots,
                    start_char=char, stop_char=char+node['chars'], start_bit=bit, stop_bit=bit+node['bits'],
                    chars=node['chars'], bits=node['bits'], witness=witness))
                if not mismatched:
                    break
            else:
                require(not children and node['cores'] == 0, 'RUN arity')
        require(len(cores) == (descriptor['mismatched_cores'] if mismatched else 1), 'Selected core count')
        return dict(class_key=descriptor['key'], cores=cores, path=path)

    def close(self):
        self.row.cache_clear(); self.term.cache_clear()
        for db in self.dbs.values():
            db.close()


def model_text(g, root, ceiling=65536):
    from . import operation_state_graph as graph
    if g.summaries[root].chars > ceiling:
        raise Limit('model-character-ceiling')
    todo, out = [root], []
    while todo:
        tag, data = g.nodes[todo.pop()]
        if tag == graph.CONCAT:
            todo.extend(reversed(data))
        elif tag == graph.RUN:
            require(data[1] in (0, data[0]), 'Mixed model run')
            out.append(str(int(bool(data[1]))) * data[0])
        elif tag in (graph.OPEN, graph.CLOSE):
            out.append('(' if tag == graph.OPEN else ')')
        else:
            require(tag == graph.EMPTY, 'Unknown model token')
    return ''.join(out)


def differences(actual, model):
    require(len(actual) == len(model), 'Model length')
    result, bit = [], 0
    for i, (a, b) in enumerate(zip(actual, model)):
        require((a == b) or (a in '01' and b in '01'), 'Core mask differs')
        if a != b:
            result.append(dict(offset_char=i, offset_bit=bit, source=a, model=b))
        bit += a in '01'
    return result
