"""B6j: intrinsic matched macro groups, found without expanding the source word."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math

from . import module_mobility as dyadic
from . import operation_state_graph as graph


LEVELS = (24, 26, 28, 30, 32, 34, 36, 38)
FIELDS = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit', 'ones', 'components')
SCHEMA = '''
CREATE TABLE IF NOT EXISTS anchors(
 level INTEGER, ordinal INTEGER, anchor INTEGER, context_boundary INTEGER,
 prefix_delta INTEGER, prefix_low INTEGER, start_char INTEGER, stop_char INTEGER,
 PRIMARY KEY(level,ordinal));
CREATE TABLE IF NOT EXISTS grammar_modules(
 level INTEGER, module INTEGER, start_char INTEGER, stop_char INTEGER,
 start_bit INTEGER, stop_bit INTEGER, ones INTEGER, components TEXT,
 PRIMARY KEY(level,module));
'''


class Navigator:
    def __init__(self, g, guard=lambda: None):
        if not dyadic.exact_source(g):
            raise graph.Unresolved('Grammar census needs exact symbols; opaque/mixed source')
        self.g, self.guard, self.visits = g, guard, 0
        self.size = g.summaries[g.root].chars
        self.prefix = lru_cache(32768)(self._prefix)
        self.span = lru_cache(32768)(self._span)

    def tick(self):
        self.visits += 1
        if self.visits % 1024 == 1:
            self.guard()

    def char(self, pos):
        node, _ = dyadic.norm(self.g, self.g.root, pos, 1)
        tag, data = self.g.nodes[node]
        return '1' if tag == graph.RUN and data[1] else '0' if tag == graph.RUN else '(' if tag == graph.OPEN else ')'

    def _prefix(self, stop):
        if not 0 <= stop <= self.size:
            raise ValueError('Grammar prefix outside source')
        node, delta, low = self.g.root, 0, 0
        while stop:
            self.tick()
            s = self.g.summaries[node]
            if stop == s.chars:
                return delta+s.delta, min(low, delta+s.low)
            tag, data = self.g.nodes[node]
            if tag == graph.RUN:
                break
            a, b = data
            x = self.g.summaries[a]
            if stop <= x.chars:
                node = a
            else:
                low, delta = min(low, delta+x.low), delta+x.delta
                node, stop = b, stop-x.chars
        return delta, low

    def find(self, lo, hi, target, reverse=False):
        """First/last boundary in inclusive [lo,hi] at absolute depth target."""
        todo = [(self.g.root, 0, 0)]
        while todo:
            self.tick()
            node, start, depth = todo.pop()
            s = self.g.summaries[node]
            end = start+s.chars
            if end < lo or start > hi or not depth+s.low <= target <= depth+s.high:
                continue
            tag, data = self.g.nodes[node]
            if tag == graph.CONCAT:
                a, b = data
                x = self.g.summaries[a]
                left, right = (a, start, depth), (b, start+x.chars, depth+x.delta)
                todo.extend((left, right) if reverse else (right, left))
            elif tag in (graph.RUN, graph.EMPTY):
                return min(hi, end) if reverse else max(lo, start)
            else:
                choices = [p for p, d in ((start, depth), (end, depth+s.delta))
                           if lo <= p <= hi and d == target]
                if choices:
                    return max(choices) if reverse else min(choices)
        return None

    def _span(self, boundary, depth):
        a = self.find(0, boundary, depth, True)
        b = self.find(boundary, self.size, depth)
        if a is None:
            raise ValueError('Missing enclosing opening boundary')
        return a, b

    def anchor(self, pos, minimum):
        u = pos+int(self.char(pos) == '(')
        depth, low = self.prefix(u)
        left, right = low, depth
        # Ancestor lengths decrease with stack depth; unmatched ancestors are infinite.
        while left < right:
            mid = (left+right)//2
            a, b = self.span(u, mid)
            if b is not None and b-a < 4*minimum:
                right = mid
            else:
                left = mid+1
        found = None
        if left < depth:
            a, b = self.span(u, left)
            if b is not None and b-a >= minimum:
                found = [a, b]
        return dict(anchor=pos, context_boundary=u, prefix_delta=depth, prefix_low=low, span=found)


def anchor_count(size, level):
    width = 1 << level
    return (size+width-1)//width if size >= width else 0


def anchor_rows(store, level):
    return [dict(anchor=t, context_boundary=u, prefix_delta=d, prefix_low=lo,
                 span=None if a is None else [a, b])
            for t, u, d, lo, a, b in store.db.execute(
                'SELECT anchor,context_boundary,prefix_delta,prefix_low,start_char,stop_char '
                'FROM anchors WHERE level=? ORDER BY ordinal', (level,))]


def discover(store, nav, level, progress=lambda *a: None):
    width, total = 1 << level, anchor_count(nav.size, level)
    saved = list(store.db.execute('SELECT ordinal,anchor FROM anchors WHERE level=? ORDER BY ordinal', (level,)))
    if saved != [(i, i*width) for i in range(len(saved))] or len(saved) > total:
        raise ValueError('Grammar anchor resume domain differs')
    progress('navigation', len(saved), total)
    for j in range(len(saved), total):
        store.guard()
        r = nav.anchor(j*width, width)
        a, b = r['span'] if r['span'] is not None else (None, None)
        store.db.execute('INSERT INTO anchors VALUES(?,?,?,?,?,?,?,?)',
            (level, j, r['anchor'], r['context_boundary'], r['prefix_delta'], r['prefix_low'], a, b))
        if j % 128 == 127 or j+1 == total:
            store.db.commit()
        progress('navigation', j+1, total)
    return sorted({tuple(r['span']) for r in anchor_rows(store, level) if r['span'] is not None})


def components(store, start, length):
    result, offset = [], 0
    for k in range(length.bit_length()-1, -1, -1):
        if length & (1 << k):
            proof, term = store.build(store.g.root, start+offset, k)
            result.append(dict(level=k, proof=proof, content_root=term, mask_root=store.term(term)[7]))
            offset += 1 << k
    return result


def rows(store, level):
    result = []
    for r in store.db.execute('SELECT '+','.join(FIELDS)+' FROM grammar_modules WHERE level=? ORDER BY module', (level,)):
        v = dict(zip(FIELDS, r)); v['components'] = json.loads(v['components']); result.append(v)
    return result


def groups(store, modules):
    classes = defaultdict(list)
    for r in modules:
        key = r['stop_char']-r['start_char'], tuple(c['mask_root'] for c in r['components'])
        classes[key].append(r)
    result = []
    for (size, masks), members in sorted(classes.items()):
        store.guard()
        counts, reps = Counter(), {}
        for r in members:
            key = tuple(c['content_root'] for c in r['components'])
            counts[key] += 1; reps.setdefault(key, r['module'])
        ids = sorted(counts)
        witnesses = []
        for right in ids[1:]:
            offset = 0
            for a, b in zip(ids[0], right):
                if a != b:
                    pos, x, y = store.difference(a, b)
                    witnesses.append(dict(left_module=reps[ids[0]], right_module=reps[right],
                                          difference=[offset+pos, x, y]))
                    break
                offset += 1 << store.term(a)[1]
        status = 'singleton' if len(members) == 1 else 'flat' if len(ids) == 1 else 'mobile'
        log = 0. if len(ids) == 1 else math.fsum([math.lgamma(len(members)+1),
              *(-math.lgamma(v+1) for v in counts.values())])/math.log(2)
        result.append(dict(chars=size, mask_roots=list(masks), modules=[r['module'] for r in members],
            status=status, bit_only=sum(store.term(k)[5] for k in masks) == size,
            contents=[dict(roots=list(k), count=counts[k], representative_module=reps[k]) for k in ids],
            distinguishing_witnesses=witnesses, arrangements_log2_approx=log))
    return result


def census(store, nav, level, progress=lambda *a: None):
    store.db.executescript(SCHEMA)
    selected = discover(store, nav, level, progress)
    saved = rows(store, level)
    if [(r['module'], r['start_char'], r['stop_char']) for r in saved] != [
            (j, *p) for j, p in enumerate(selected[:len(saved)])] or len(saved) > len(selected):
        raise ValueError('Grammar module resume domain differs')
    progress('word proofs', len(saved), len(selected))
    for j in range(len(saved), len(selected)):
        store.guard()
        a, b = selected[j]
        cc = components(store, a, b-a)
        r = dict(module=j, start_char=a, stop_char=b, start_bit=dyadic.rank(store.g, a),
                 stop_bit=dyadic.rank(store.g, b), ones=sum(store.term(c['content_root'])[6] for c in cc), components=cc)
        store.db.execute('INSERT INTO grammar_modules VALUES(?,?,?,?,?,?,?,?)',
            (level, *(json.dumps(r[k], separators=(',', ':')) if k == 'components' else r[k] for k in FIELDS)))
        store.db.commit()
        saved.append(r)
        progress('word proofs', j+1, len(selected))
    gaps, cursor = [], 0
    for a, b in selected:
        if a < cursor or not (1 << level) <= b-a < (4 << level):
            raise ValueError('Grammar modules overlap or violate the fixed band')
        if a > cursor:
            gaps.append([cursor, a])
        cursor = b
    if cursor < nav.size:
        gaps.append([cursor, nav.size])
    grouped = groups(store, saved)
    mobile = {j for c in grouped if c['status'] == 'mobile' for j in c['modules']}
    bits = store.g.summaries[store.g.root].bits
    selected_chars = sum(r['stop_char']-r['start_char'] for r in saved)
    selected_bits = sum(r['stop_bit']-r['start_bit'] for r in saved)
    summary = dict(level=level, band_min_chars=1 << level, band_max_exclusive_chars=4 << level,
        source_chars=nav.size, source_bits=bits, anchors=anchor_count(nav.size, level),
        selected_modules=len(saved), classes=len(grouped),
        singleton_classes=sum(c['status'] == 'singleton' for c in grouped),
        flat_classes=sum(c['status'] == 'flat' for c in grouped),
        mobile_classes=sum(c['status'] == 'mobile' for c in grouped),
        structured_mobile_classes=sum(c['status'] == 'mobile' and not c['bit_only'] for c in grouped),
        bit_only_mobile_classes=sum(c['status'] == 'mobile' and c['bit_only'] for c in grouped),
        mobile_chars=sum(saved[j]['stop_char']-saved[j]['start_char'] for j in mobile),
        mobile_bits=sum(saved[j]['stop_bit']-saved[j]['start_bit'] for j in mobile),
        selected_chars=selected_chars, selected_bits=selected_bits, fixed_chars=nav.size-selected_chars,
        fixed_bits=bits-selected_bits, gaps=len(gaps),
        arrangements_log2_approx=math.fsum(c['arrangements_log2_approx'] for c in grouped),
        status='closed', scale_units='structural-characters', counterfactuals_computed=0)
    if len(saved) > nav.size//(1 << level):
        raise ValueError('Disjoint macro-module cardinality bound violated')
    return anchor_rows(store, level), saved, grouped, gaps, summary
