"""Exact dyadic ancestral-module census. In-memory compressed operations only."""
from collections import Counter, defaultdict
import math

from . import operation_state_graph as graph


EXPONENTS = (24, 26, 28, 30, 32, 34, 36, 38)
SYMBOLS = '01()*'


def norm(g, node, lo, size):
    if not 0 <= lo <= lo+size <= g.summaries[node].chars or size < 1:
        raise ValueError('Mobility fragment outside source')
    while g.nodes[node][0] == graph.CONCAT:
        a, b = g.nodes[node][1]
        cut = g.summaries[a].chars
        if lo+size <= cut:
            node = a
        elif lo >= cut:
            node, lo = b, lo-cut
        else:
            break
    return node, lo


def rank(g, stop):
    node, count = g.root, 0
    if not 0 <= stop <= g.summaries[node].chars:
        raise ValueError('Mobility bit-rank outside source')
    while stop:
        s = g.summaries[node]
        if stop == s.chars:
            return count+s.bits
        if s.chars == s.bits:
            return count+stop
        tag, data = g.nodes[node]
        if tag != graph.CONCAT:
            raise ValueError('Unknown source rank interior')
        a, b = data
        if stop <= g.summaries[a].chars:
            node = a
        else:
            count += g.summaries[a].bits
            node, stop = b, stop-g.summaries[a].chars
    return count


def exact_source(g):
    return all(t != graph.OPAQUE and not (t == graph.RUN and d[1] not in (0, d[0]))
               for t, d in g.nodes)


class Canonical:
    """Intern full ordered terms, not hashes. Proofs bind terms to source fragments."""
    def __init__(self, g, guard=lambda: None, progress=lambda *args: None):
        self.g, self.guard, self.progress = g, guard, progress
        self.terms, self.proofs, self.table, self.memo = [], [], {}, {}
        self.counts, self.calls, self.hits = [], 0, 0

    def intern(self, row):
        key = tuple(row)
        if key not in self.table:
            i = self.table[key] = len(self.terms)
            self.terms.append(row)
            if len(row) == 2:
                n, ch = 1 << row[0], SYMBOLS[row[1]]
                self.counts.append((n if ch in '01*' else 0, n if ch == '1' else 0))
            else:
                a, b = self.counts[row[1]], self.counts[row[2]]
                self.counts.append((a[0]+b[0], a[1]+b[1]))
        return self.table[key]

    def pair(self, level, a, b):
        x, y = self.terms[a], self.terms[b]
        return self.intern([level, x[1]]) if len(x) == len(y) == 2 and x[1] == y[1] else self.intern([level, a, b])

    def build(self, node, lo, level, masked):
        self.calls += 1
        if self.calls % 128 == 1:
            self.guard()
            self.progress(self)
        size = 1 << level
        node, lo = norm(self.g, node, lo, size)
        key = node, lo, level, int(masked)
        if key in self.memo:
            self.hits += 1
            return self.memo[key]
        s = self.g.summaries[node]
        tag = self.g.nodes[node][0]
        code = None
        if s.chars == s.bits and (masked or s.ones in (0, s.bits)):
            code = 4 if masked else int(s.ones > 0)
        elif size == 1:
            if tag not in (graph.OPEN, graph.CLOSE):
                raise ValueError('Unknown exact source symbol')
            code = 2 if tag == graph.OPEN else 3
        if code is not None:
            term = self.intern([level, code])
            record = [*key, term]
        else:
            a = self.build(node, lo, level-1, masked)
            b = self.build(node, lo+size//2, level-1, masked)
            term = self.pair(level, self.proofs[a][4], self.proofs[b][4])
            record = [*key, term, a, b]
        result = self.memo[key] = len(self.proofs)
        self.proofs.append(record)
        return result

    def difference(self, a, b):
        if a == b or self.terms[a][0] != self.terms[b][0]:
            raise ValueError('Distinguishing witness needs different equal-length words')
        offset, level = 0, self.terms[a][0]
        def same(x, y):
            u, v = self.terms[x], self.terms[y]
            return x == y or len(u) == len(v) == 2 and u[1] == v[1]
        def child(x, right):
            row = self.terms[x]
            return x if len(row) == 2 else row[1+right]
        while level:
            x, y = child(a, 0), child(b, 0)
            if same(x, y):
                offset += 1 << (level-1)
                a, b = child(a, 1), child(b, 1)
            else:
                a, b = x, y
            level -= 1
        return [offset, SYMBOLS[self.terms[a][1]], SYMBOLS[self.terms[b][1]]]


def classes(engine, modules, level, guard):
    groups = defaultdict(list)
    for row in modules:
        groups[row['mask_root']].append(row)
    result = []
    for mask_id, rows in sorted(groups.items()):
        guard()
        counts = Counter(r['content_root'] for r in rows)
        representatives = {}
        for r in rows:
            representatives.setdefault(r['content_root'], r['module'])
        ids = sorted(counts)
        witnesses = [dict(left_module=representatives[ids[0]], right_module=representatives[k],
                          difference=engine.difference(ids[0], k)) for k in ids[1:]]
        n, distinct = len(rows), len(ids)
        status = 'singleton' if n == 1 else 'flat' if distinct == 1 else 'mobile'
        log2 = 0. if distinct == 1 else math.fsum([math.lgamma(n+1),
                    *(-math.lgamma(x+1) for x in counts.values())])/math.log(2)
        result.append(dict(mask_root=mask_id, modules=[r['module'] for r in rows], status=status,
            bit_only=engine.counts[mask_id][0] == 1 << level,
            contents=[dict(root=k, count=counts[k], representative_module=representatives[k]) for k in ids],
            distinguishing_witnesses=witnesses, arrangements_log2_approx=log2))
    return result


def census(g, level, guard=lambda: None, progress=lambda *args: None):
    if type(level) is not int or not 0 <= level <= 62:
        raise ValueError('Invalid structural-character scale')
    size, total = 1 << level, g.summaries[g.root].chars
    count, remainder = divmod(total, size)
    modules = []
    engine = Canonical(g, guard, lambda e: progress(len(modules), count, e))
    exact = exact_source(g)
    if exact:
        for j in range(count):
            guard()
            start = j*size
            mask = engine.build(g.root, start, level, True)
            content = engine.build(g.root, start, level, False)
            mr, cr = engine.proofs[mask][4], engine.proofs[content][4]
            modules.append(dict(module=j, start_char=start, stop_char=start+size,
                start_bit=rank(g, start), stop_bit=rank(g, start+size),
                mask_root=mr, content_root=cr, mask_proof=mask, content_proof=content,
                ones=engine.counts[cr][1]))
            progress(j+1, count, engine)
    grouped = classes(engine, modules, level, guard)
    mobile = {m for c in grouped if c['status'] == 'mobile' for m in c['modules']}
    summary = dict(level=level, width_chars=size, source_chars=total, source_bits=g.summaries[g.root].bits,
        full_modules=count, resolved_modules=len(modules), unresolved_modules=count-len(modules),
        status='closed' if exact else 'unresolved-source',
        unresolved_reason='' if exact else 'opaque-or-mixed-run-source; whole census left unresolved',
        remainder=dict(start_char=count*size, stop_char=total, chars=remainder,
                       start_bit=rank(g, count*size) if exact else None,
                       stop_bit=g.summaries[g.root].bits, fixed=True),
        classes=len(grouped), mobile_classes=sum(c['status'] == 'mobile' for c in grouped),
        flat_classes=sum(c['status'] == 'flat' for c in grouped),
        singleton_classes=sum(c['status'] == 'singleton' for c in grouped),
        mobile_chars=len(mobile)*size,
        mobile_bits=sum(r['stop_bit']-r['start_bit'] for r in modules if r['module'] in mobile),
        structured_mobile_classes=sum(c['status'] == 'mobile' and not c['bit_only'] for c in grouped),
        bit_only_mobile_classes=sum(c['status'] == 'mobile' and c['bit_only'] for c in grouped),
        arrangements_log2_approx=math.fsum(c['arrangements_log2_approx'] for c in grouped) if exact else None,
        canonical_terms=len(engine.terms), fragment_proofs=len(engine.proofs),
        fragment_calls=engine.calls, memo_hits=engine.hits,
        counterfactuals_computed=0, scale_units='structural-characters')
    return engine, modules, grouped, summary
