"""Independent, disk-streamed B6i proof replay; no producer imports."""
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
import math
import mmap
import sqlite3

from .module_mobility_oracle import Source, require


FIELDS = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit',
          'mask_root', 'content_root', 'content_proof', 'ones')


class Marks:
    def __init__(self, path, count):
        self.file = path.open('w+b')
        self.file.truncate(max(1, count))
        self.map = mmap.mmap(self.file.fileno(), max(1, count))

    def add(self, i):
        require(type(i) is int and 0 <= i < len(self.map), 'mark domain')
        self.map[i] = 1

    def close(self):
        self.map.close()
        self.file.close()


class Replay:
    def __init__(self, path, source, work, guard=lambda: None, progress=lambda *a: None):
        self.db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
        self.db.execute('PRAGMA cache_size=-65536')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA mmap_size=0')
        self.source, self.guard, self.progress = source, guard, progress
        require(self.db.execute('PRAGMA quick_check').fetchone() == ('ok',), 'database integrity')
        self.nt = self.domain('terms')
        self.nf = self.domain('fragments')
        work.mkdir(parents=True, exist_ok=True)
        self.tm, self.fm = Marks(work/'terms.used', self.nt), Marks(work/'fragments.used', self.nf)
        self.term = lru_cache(32768)(self._term)
        self.fragment = lru_cache(32768)(self._fragment)

    def domain(self, table):
        n, low, high = self.db.execute('SELECT COUNT(*),MIN(id),MAX(id) FROM '+table).fetchone()
        require((low, high) == ((0, n-1) if n else (None, None)), 'contiguous '+table)
        return n

    def _term(self, i):
        row = self.db.execute('SELECT * FROM terms WHERE id=?', (i,)).fetchone()
        require(row is not None, 'term reference')
        return row

    def _fragment(self, i):
        row = self.db.execute('SELECT * FROM fragments WHERE id=?', (i,)).fetchone()
        require(row is not None, 'fragment reference')
        return row

    def at(self, root, pos):
        r = self.term(root)
        require(0 <= pos < 1 << r[1], 'witness bounds')
        while r[2] < 0:
            half = 1 << (r[1]-1)
            r = self.term(r[3] if pos < half else r[4])
            pos %= half
        return '01()*'[r[2]]

    def scale(self, folder, level):
        s = self.source
        n, bits, _ = s.sums[s.root]
        width, count = 1 << level, n >> level
        with (folder/'modules.csv').open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            require(tuple(reader.fieldnames) == FIELDS, 'module CSV schema')
            rows = [{k: int(v) for k, v in r.items()} for r in reader]
        require(len(rows) == (count if s.exact else 0), 'complete module domain')
        groups = defaultdict(list)
        for j, r in enumerate(rows):
            if j % 128 == 0:
                self.guard()
            start = j*width
            require(r['module'] == j and [r['start_char'], r['stop_char']] == [start, start+width],
                    'module interval')
            require([r['start_bit'], r['stop_bit']] == [s.bit_rank(start), s.bit_rank(start+width)], 'bit coordinates')
            p = self.fragment(r['content_proof'])
            node, lo = s.normal(s.root, start, width)
            require(p[1:5] == (node, lo, level, r['content_root']), 'module proof binding')
            t = self.term(r['content_root'])
            require(t[7] == r['mask_root'] and t[5:7] == (r['stop_bit']-r['start_bit'], r['ones']),
                    'module mask/counts')
            self.fm.add(p[0])
            groups[r['mask_root']].append(j)
        stored = list(self.db.execute('SELECT '+','.join(FIELDS)+' FROM modules WHERE level=? ORDER BY module', (level,)))
        require(stored == [tuple(r[k] for k in FIELDS) for r in rows], 'SQL/CSV module inventory')
        classes = json.loads((folder/'classes.json').read_text(encoding='utf-8'))
        require([c['mask_root'] for c in classes] == sorted(groups), 'complete mask-class domain')
        mobile, logs = set(), []
        tally = Counter()
        for c in classes:
            self.guard()
            require(set(c) == {'mask_root', 'modules', 'status', 'bit_only', 'contents',
                              'distinguishing_witnesses', 'arrangements_log2_approx'}, 'class schema')
            members = groups[c['mask_root']]
            require(c['modules'] == members, 'class supports')
            counts = Counter(rows[j]['content_root'] for j in members)
            ids, reps = sorted(counts), {}
            for j in members:
                reps.setdefault(rows[j]['content_root'], j)
            require(c['contents'] == [dict(root=i, count=counts[i], representative_module=reps[i]) for i in ids],
                    'content multiplicities')
            status = 'singleton' if len(members) == 1 else 'flat' if len(ids) == 1 else 'mobile'
            bit_only = self.term(c['mask_root'])[5] == width
            require(c['status'] == status and c['bit_only'] == bit_only, 'class status')
            ws = c['distinguishing_witnesses']
            require(len(ws) == len(ids)-1, 'witness domain')
            for w, other in zip(ws, ids[1:]):
                pos, a, b = w['difference']
                require(w['left_module'] == reps[ids[0]] and w['right_module'] == reps[other]
                        and type(pos) is int and 0 <= pos < width and a != b and a in '01' and b in '01'
                        and self.at(ids[0], pos) == s.char(reps[ids[0]]*width+pos) == a
                        and self.at(other, pos) == s.char(reps[other]*width+pos) == b, 'unequal-content witness')
            arrangements, seen = 1, 0
            for value in counts.values():
                arrangements *= math.comb(seen+value, value)
                seen += value
            log = math.log2(arrangements)
            require(math.isclose(c['arrangements_log2_approx'], log, rel_tol=1e-8, abs_tol=1e-7), 'class log')
            logs.append(log)
            tally[status] += 1
            if status == 'mobile':
                mobile.update(members)
                tally['bit_only' if bit_only else 'structured'] += 1
        expected = dict(level=level, width_chars=width, source_chars=n, source_bits=bits,
            full_modules=count, resolved_modules=len(rows), unresolved_modules=count-len(rows),
            status='closed' if s.exact else 'unresolved-source',
            unresolved_reason='' if s.exact else 'opaque-or-mixed-run-source; whole census left unresolved',
            remainder=dict(start_char=count*width, stop_char=n, chars=n-count*width,
                           start_bit=s.bit_rank(count*width) if s.exact else None, stop_bit=bits, fixed=True),
            classes=len(classes), mobile_classes=tally['mobile'], flat_classes=tally['flat'],
            singleton_classes=tally['singleton'], mobile_chars=len(mobile)*width,
            mobile_bits=sum(rows[j]['stop_bit']-rows[j]['start_bit'] for j in mobile),
            structured_mobile_classes=tally['structured'], bit_only_mobile_classes=tally['bit_only'],
            arrangements_log2_approx=math.fsum(logs) if s.exact else None,
            counterfactuals_computed=0, scale_units='structural-characters')
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        log = expected.pop('arrangements_log2_approx')
        require(set(summary) == set(expected) | {'arrangements_log2_approx'}
                and all(summary[k] == v for k, v in expected.items()), 'scale summary')
        require(summary['arrangements_log2_approx'] is None if log is None else
                math.isclose(summary['arrangements_log2_approx'], log, rel_tol=1e-8, abs_tol=1e-7), 'summary log')
        return dict(level=level, modules=len(rows), classes=len(classes), mobile_classes=tally['mobile'])

    def proofs(self):
        # Unique indexes are execution conveniences, not trusted verification axioms.
        for table, key in (('terms', 'level,code,a,b'), ('fragments', 'node,lo,level')):
            require(self.db.execute('SELECT 1 FROM '+table+' GROUP BY '+key+' HAVING COUNT(*)>1 LIMIT 1').fetchone()
                    is None, 'duplicate exact keys')
        for number, r in enumerate(self.db.execute('SELECT * FROM fragments ORDER BY id DESC')):
            i, node, lo, level, term, a, b = r
            if number % 4096 == 0:
                self.guard(); self.progress('fragment proofs', number, self.nf)
            require(self.fm.map[i] == 1, 'unbound fragment')
            require(0 <= level <= 62 and self.source.normal(node, lo, 1 << level) == (node, lo), 'source normalization')
            t = self.term(term)
            require(t[1] == level, 'fragment term level')
            self.tm.add(term)
            if a == b == -1:
                n, bits, ones = self.source.sums[node]
                tag = self.source.nodes[node][0]
                if n == bits and ones in (0, bits):
                    code = int(ones > 0)
                else:
                    require(level == 0 and tag in (1, 2), 'uniform source shortcut')
                    code = 2 if tag == 1 else 3
                require(t[2] == code, 'uniform source value')
            else:
                require(level > 0 and 0 <= a < i and 0 <= b < i, 'fragment child order')
                children = []
                for child, shift in ((a, 0), (b, 1 << (level-1))):
                    p = self.fragment(child)
                    x, y = self.source.normal(node, lo+shift, 1 << (level-1))
                    require(p[1:4] == (x, y, level-1), 'fragment child span')
                    self.fm.add(child)
                    children.append(self.term(p[4]))
                x, y = children
                require(t[2] == x[2] if x[2] == y[2] and x[2] >= 0 else
                        t[2:5] == (-1, x[0], y[0]), 'ordered source concatenation')
        for number, r in enumerate(self.db.execute('SELECT * FROM terms ORDER BY id DESC')):
            i, level, code, a, b, bits, ones, mask = r
            if number % 4096 == 0:
                self.guard(); self.progress('canonical terms', number, self.nt)
            require(self.tm.map[i] == 1 and 0 <= level <= 62 and -1 <= code < 5, 'term domain/reachability')
            m = self.term(mask)
            require(0 <= mask <= i and m[1] == level, 'mask postorder')
            self.tm.add(mask)
            if code >= 0:
                size = 1 << level
                require(a == b == -1 and (bits, ones) ==
                        (size if code in (0, 1, 4) else 0, size if code == 1 else 0), 'uniform term counts')
                require(m[2] == (4 if code < 2 else code), 'uniform mask map')
            else:
                require(level > 0 and 0 <= a < i and 0 <= b < i, 'term child order')
                x, y = self.term(a), self.term(b)
                require(x[1] == y[1] == level-1 and not (x[2] == y[2] and x[2] >= 0)
                        and (bits, ones) == (x[5]+y[5], x[6]+y[6]), 'canonical term counts/merge')
                self.tm.add(a); self.tm.add(b)
                u, v = self.term(x[7]), self.term(y[7])
                require(m[2] == u[2] if u[2] == v[2] and u[2] >= 0 else
                        m[2:5] == (-1, u[0], v[0]), 'ordered mask homomorphism')
        return dict(terms=self.nt, fragments=self.nf)

    def close(self):
        self.term.cache_clear(); self.fragment.cache_clear()
        self.tm.close(); self.fm.close(); self.db.close()
