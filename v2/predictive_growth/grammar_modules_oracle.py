"""Independent B6j matching oracle: ordered range covers, not producer navigation."""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
import math

from .module_mobility_oracle import require


FIELDS = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit', 'ones', 'components')


class Navigation:
    def __init__(self, source, guard=lambda: None):
        require(source.exact, 'grammar source is not exact')
        self.source, self.guard, self.steps = source, guard, 0
        self.size = source.sums[source.root][0]
        self.measures = []
        for i, (tag, data) in enumerate(source.nodes):
            if i % 4096 == 0:
                guard()
            if tag in (0, 3):
                r = (0, 0, 0)
            elif tag in (1, 2):
                r = (1, 0, 1) if tag == 1 else (-1, -1, 0)
            else:
                require(tag == 5, 'unknown grammar symbol')
                a, b = (self.measures[k] for k in data)
                r = a[0]+b[0], min(a[1], a[0]+b[1]), max(a[2], a[0]+b[2])
            self.measures.append(r)
        self.prefix = lru_cache(32768)(self._prefix)
        self.hit = lru_cache(32768)(self._hit)

    def tick(self):
        self.steps += 1
        if self.steps % 1024 == 1:
            self.guard()

    def cover(self, begin, end):
        require(0 <= begin <= end <= self.size, 'grammar cover bounds')
        todo, result = [(self.source.root, 0)], []
        while todo:
            self.tick()
            node, base = todo.pop()
            size = self.source.sums[node][0]
            if base >= end or base+size <= begin:
                continue
            a, b = max(begin-base, 0), min(end-base, size)
            tag, value = self.source.nodes[node]
            if (a, b) == (0, size) or tag == 3:
                result.append((node, a, b))
            else:
                require(tag == 5, 'partial grammar atom')
                left, right = value
                todo.extend(((right, base+self.source.sums[left][0]), (left, base)))
        return result

    def measure(self, node, a, b):
        if a == 0 and b == self.source.sums[node][0]:
            return self.measures[node]
        require(self.source.nodes[node][0] == 3, 'partial non-run cover')
        return 0, 0, 0

    def _prefix(self, stop):
        delta, low = 0, 0
        for node, a, b in self.cover(0, stop):
            d, minimum, _ = self.measure(node, a, b)
            low, delta = min(low, delta+minimum), delta+d
        return delta, low

    def _hit(self, node, target, reverse):
        offset = 0
        while True:
            self.tick()
            delta, low, high = self.measures[node]
            require(low <= target <= high, 'depth hit outside range')
            tag, data = self.source.nodes[node]
            if tag != 5:
                if tag == 0:
                    return offset
                if tag == 3:
                    return offset+(self.source.sums[node][0] if reverse else 0)
                return offset+(1 if target == delta and (reverse or target != 0) else 0)
            a, b = data
            x, y = self.measures[a], self.measures[b]
            right_ok = x[0]+y[1] <= target <= x[0]+y[2]
            left_ok = x[1] <= target <= x[2]
            if right_ok and (reverse or not left_ok):
                offset += self.source.sums[a][0]
                node, target = b, target-x[0]
            else:
                require(left_ok, 'no grammar depth hit')
                node = a

    def find(self, begin, end, target, reverse=False):
        delta, _ = self.prefix(begin)
        if begin == end:
            return begin if delta == target else None
        parts, pos = [], begin
        for node, a, b in self.cover(begin, end):
            d, lo, hi = self.measure(node, a, b)
            if delta+lo <= target <= delta+hi:
                parts.append((node, a, b, pos, target-delta))
            delta, pos = delta+d, pos+b-a
        if not parts:
            return None
        node, a, b, pos, local = parts[-1 if reverse else 0]
        if (a, b) != (0, self.source.sums[node][0]):
            return pos+(b-a if reverse else 0)
        return pos+self.hit(node, local, reverse)

    def span(self, boundary, depth):
        a, b = self.find(0, boundary, depth, True), self.find(boundary, self.size, depth)
        require(a is not None, 'enclosing source opening absent')
        return a, b

    def check_maximal(self, a, b, minimum):
        require(minimum <= b-a < 4*minimum and self.source.char(a) == '(' and self.source.char(b-1) == ')',
                'grammar module eligibility')
        depth, base = self.prefix(a)
        require(self.find(a+1, self.size, depth) == b, 'not a properly matched subexpression')
        if depth > base:
            x, y = self.span(a, depth-1)
            require(y is None or y-x >= 4*minimum, 'eligible enclosing parent; not maximal')

    def no_candidate(self, boundary, minimum):
        depth, base = self.prefix(boundary)
        lo, hi = base, depth
        # A different completeness check: locate the DEEPEST ancestor >= L.
        while lo < hi:
            mid = (lo+hi)//2
            a, b = self.span(boundary, mid)
            if b is not None and b-a < minimum:
                hi = mid
            else:
                lo = mid+1
        if lo > base:
            a, b = self.span(boundary, lo-1)
            require(b is None or b-a >= 4*minimum, 'uncovered eligible grammar module')


def forest_at(replay, roots, pos):
    for root in roots:
        size = 1 << replay.term(root)[1]
        if pos < size:
            return replay.at(root, pos)
        pos -= size
    raise ValueError('Mobility oracle: forest character outside word')


def verify_band(replay, nav, folder, level):
    minimum, source = 1 << level, replay.source
    with (folder/'modules.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames) == FIELDS, 'grammar CSV schema')
        rows = [{k: json.loads(v) if k == 'components' else int(v) for k, v in r.items()} for r in reader]
    stored = []
    for r in replay.db.execute('SELECT '+','.join(FIELDS)+' FROM grammar_modules WHERE level=? ORDER BY module', (level,)):
        v = dict(zip(FIELDS, r)); v['components'] = json.loads(v['components']); stored.append(v)
    require(rows == stored and len(rows) <= nav.size//minimum, 'grammar SQL/CSV domain')
    gaps, cursor, grouped = [], 0, defaultdict(list)
    for j, r in enumerate(rows):
        nav.guard()
        a, b = r['start_char'], r['stop_char']
        require(r['module'] == j and a >= cursor and a < b <= nav.size, 'grammar source interval')
        nav.check_maximal(a, b, minimum)
        if a > cursor:
            gaps.append([cursor, a])
        cursor, n, offset, bits, ones = b, b-a, a, 0, 0
        expected_levels = [k for k in range(n.bit_length()-1, -1, -1) if n & (1 << k)]
        require([c['level'] for c in r['components']] == expected_levels, 'canonical variable-length decomposition')
        for c in r['components']:
            require(set(c) == {'level', 'proof', 'content_root', 'mask_root'}, 'component schema')
            k = c['level']; q = replay.fragment(c['proof']); t = replay.term(c['content_root'])
            node, lo = source.normal(source.root, offset, 1 << k)
            require(q[1:5] == (node, lo, k, c['content_root']) and t[7] == c['mask_root'], 'component binding')
            replay.fm.add(c['proof'])
            offset, bits, ones = offset+(1 << k), bits+t[5], ones+t[6]
        require([r['start_bit'], r['stop_bit']] == [source.bit_rank(a), source.bit_rank(b)]
                and offset == b and bits == r['stop_bit']-r['start_bit'] and ones == r['ones'], 'module counts')
        grouped[(n, tuple(c['mask_root'] for c in r['components']))].append(j)
    if cursor < nav.size:
        gaps.append([cursor, nav.size])
    require(json.loads((folder/'gaps.json').read_text()) == gaps, 'complete fixed-gap inventory')
    expected_anchors = (nav.size+minimum-1)//minimum if nav.size >= minimum else 0
    starts = [r['start_char'] for r in rows]
    sql_anchors = list(replay.db.execute('SELECT ordinal,anchor,context_boundary,prefix_delta,prefix_low,start_char,stop_char '
                                        'FROM anchors WHERE level=? ORDER BY ordinal', (level,)))
    require(len(sql_anchors) == expected_anchors, 'SQL anchor domain')
    with (folder/'anchors.jsonl').open(encoding='utf-8') as f:
        for i in range(expected_anchors):
            if i % 128 == 0:
                nav.guard(); replay.progress('grammar anchors', i, expected_anchors)
            line = f.readline()
            require(0 < len(line) < 2048, 'anchor record size/domain')
            r = json.loads(line)
            point = i*minimum
            u = point+int(source.char(point) == '(')
            d, low = nav.prefix(u)
            j = bisect_right(starts, point)-1
            span = [rows[j]['start_char'], rows[j]['stop_char']] if j >= 0 and point < rows[j]['stop_char'] else None
            require(r == dict(anchor=point, context_boundary=u, prefix_delta=d, prefix_low=low, span=span), 'anchor certificate')
            require(sql_anchors[i] == (i, point, u, d, low, *(span if span else (None, None))), 'SQL anchor certificate')
            if span is None:
                nav.no_candidate(u, minimum)
        require(f.read() == '', 'extra anchor records')
    classes = json.loads((folder/'classes.json').read_text())
    require([(c['chars'], tuple(c['mask_roots'])) for c in classes] == sorted(grouped), 'grammar mask domain')
    tally, mobile, logs = Counter(), set(), []
    for c in classes:
        nav.guard()
        require(set(c) == {'chars', 'mask_roots', 'modules', 'status', 'bit_only', 'contents',
                          'distinguishing_witnesses', 'arrangements_log2_approx'}, 'grammar class schema')
        members = grouped[(c['chars'], tuple(c['mask_roots']))]
        require(c['modules'] == members, 'grammar class members')
        counts, reps = Counter(), {}
        for j in members:
            key = tuple(x['content_root'] for x in rows[j]['components'])
            counts[key] += 1; reps.setdefault(key, j)
        ids = sorted(counts)
        require(c['contents'] == [dict(roots=list(k), count=counts[k], representative_module=reps[k]) for k in ids],
                'grammar content multiplicities')
        status = 'singleton' if len(members) == 1 else 'flat' if len(ids) == 1 else 'mobile'
        require(c['status'] == status, 'grammar class status')
        bit_only = sum(replay.term(k)[5] for k in c['mask_roots']) == c['chars']
        require(c['bit_only'] == bit_only, 'grammar class structure')
        ws = c['distinguishing_witnesses']
        require(len(ws) == len(ids)-1, 'grammar witness domain')
        for w, right in zip(ws, ids[1:]):
            p, a, b = w['difference']
            require(w['left_module'] == reps[ids[0]] and w['right_module'] == reps[right]
                    and type(p) is int and 0 <= p < c['chars'] and a != b and a in '01' and b in '01'
                    and forest_at(replay, ids[0], p) == source.char(rows[reps[ids[0]]]['start_char']+p) == a
                    and forest_at(replay, right, p) == source.char(rows[reps[right]]['start_char']+p) == b, 'grammar witness')
        arrangements, seen = 1, 0
        for count in counts.values():
            arrangements *= math.comb(seen+count, count); seen += count
        log = math.log2(arrangements)
        require(math.isclose(c['arrangements_log2_approx'], log, rel_tol=1e-8, abs_tol=1e-7), 'grammar class log')
        logs.append(log); tally[status] += 1
        if status == 'mobile':
            mobile.update(members)
            tally['bit_only' if bit_only else 'structured'] += 1
    selected_chars = sum(r['stop_char']-r['start_char'] for r in rows)
    selected_bits = sum(r['stop_bit']-r['start_bit'] for r in rows)
    expected = dict(level=level, band_min_chars=minimum, band_max_exclusive_chars=4*minimum,
        source_chars=nav.size, source_bits=source.sums[source.root][1], anchors=expected_anchors,
        selected_modules=len(rows), classes=len(classes), singleton_classes=tally['singleton'],
        flat_classes=tally['flat'], mobile_classes=tally['mobile'],
        structured_mobile_classes=tally['structured'], bit_only_mobile_classes=tally['bit_only'],
        mobile_chars=sum(rows[j]['stop_char']-rows[j]['start_char'] for j in mobile),
        mobile_bits=sum(rows[j]['stop_bit']-rows[j]['start_bit'] for j in mobile),
        selected_chars=selected_chars, selected_bits=selected_bits, fixed_chars=nav.size-selected_chars,
        fixed_bits=source.sums[source.root][1]-selected_bits, gaps=len(gaps),
        status='closed', scale_units='structural-characters', counterfactuals_computed=0)
    summary = json.loads((folder/'summary.json').read_text())
    require(set(summary) == set(expected) | {'arrangements_log2_approx'} and all(summary[k] == v for k, v in expected.items()),
            'grammar summary')
    require(math.isclose(summary['arrangements_log2_approx'], math.fsum(logs), rel_tol=1e-8, abs_tol=1e-7), 'grammar summary log')
    return dict(level=level, modules=len(rows), classes=len(classes), mobile_classes=tally['mobile'], anchors=expected_anchors)
