"""Independent B6i compressed proof replay. Standard library, no producer imports."""
from collections import Counter, defaultdict
import math
import struct


ALPHABET = '01()*'


def require(ok, message):
    if not ok:
        raise ValueError('Mobility oracle: '+message)


def integer(x, lo=0, hi=2**63):
    return type(x) is int and lo <= x < hi


class Source:
    def __init__(self, payload, guard=lambda: None):
        require(type(payload) is bytes and 24 <= len(payload) <= 16 << 20, 'source byte bounds')
        try:
            magic, version, count, root, flags = struct.unpack_from('<8sIIII', payload)
            require(magic == b'HSIOPSD2' and version == 1 and not flags and root == count-1
                    and 0 < count <= len(payload)-24, 'source header')
            # The producer decoder has an initial empty node before serialized records.
            self.nodes, self.sums, pos, self.exact = [(0, None)], [(0, 0, 0)], 24, True
            for i in range(count):
                if i % 4096 == 0:
                    guard()
                tag = payload[pos]; pos += 1
                data = None
                if tag in (0, 1, 2):
                    sums = (0, 0, 0) if tag == 0 else (1, 0, 0)
                elif tag == 3:
                    data = struct.unpack_from('<QQ', payload, pos); pos += 16
                    require(0 < data[0] < 2**63 and 0 <= data[1] <= data[0], 'source run')
                    sums = (data[0], *data)
                    self.exact &= data[1] in (0, data[0])
                elif tag == 4:
                    data = struct.unpack_from('<QQQqqqQQQQBB', payload, pos)
                    pos += struct.calcsize('<QQQqqqQQQQBB')
                    sums = data[:3]
                    self.exact = False
                elif tag == 5:
                    a, b = struct.unpack_from('<II', payload, pos); pos += 8
                    require(a < i and b < i, 'source forward child')
                    data = (a+1, b+1)
                    x, y = (self.sums[c] for c in data)
                    require(x[0] and y[0], 'empty concatenation')
                    sums = tuple(x[k]+y[k] for k in range(3))
                else:
                    raise ValueError('Mobility oracle: source tag')
                require(all(integer(x) for x in sums) and 0 <= sums[2] <= sums[1] <= sums[0], 'source measures')
                self.nodes.append((tag, data)); self.sums.append(sums)
            require(pos == len(payload), 'source trailing bytes')
            self.root = root+1
            reached, stack = set(), [self.root]
            while stack:
                j = stack.pop()
                if j not in reached:
                    reached.add(j)
                    if self.nodes[j][0] == 5:
                        stack.extend(self.nodes[j][1])
            require(len(reached) == count, 'source unreachable records')
        except (IndexError, struct.error) as exc:
            raise ValueError('Mobility oracle: truncated source') from exc

    def normal(self, node, lo, length):
        require(integer(node, hi=len(self.nodes)) and integer(lo) and integer(length, 1)
                and lo+length <= self.sums[node][0], 'fragment bounds')
        while self.nodes[node][0] == 5:
            left, right = self.nodes[node][1]
            n = self.sums[left][0]
            if lo >= n:
                node, lo = right, lo-n
            elif lo+length <= n:
                node = left
            else:
                break
        return node, lo

    def bit_rank(self, stop):
        require(integer(stop) and stop <= self.sums[self.root][0], 'rank bounds')
        todo, total = [(self.root, stop)], 0
        while todo:
            node, size = todo.pop()
            n, bits, _ = self.sums[node]
            if size == n:
                total += bits
            elif n == bits:
                total += size
            elif size:
                require(self.nodes[node][0] == 5, 'unknown rank')
                a, b = self.nodes[node][1]
                cut = self.sums[a][0]
                todo.extend([(a, min(size, cut)), (b, max(0, size-cut))])
        return total

    def char(self, pos):
        node, _ = self.normal(self.root, pos, 1)
        tag, value = self.nodes[node]
        require(tag in (1, 2, 3), 'unknown character')
        return '(' if tag == 1 else ')' if tag == 2 else '1' if value[1] else '0'


class Proof:
    def __init__(self, source, terms, records, guard=lambda: None):
        self.source, self.terms, self.records, self.counts = source, [], [], []
        keys = set()
        for i, row in enumerate(terms):
            if i % 4096 == 0:
                guard()
            require(type(row) is list and len(row) in (2, 3) and all(integer(x) for x in row)
                    and row[0] <= 62 and tuple(row) not in keys, 'canonical term domain/interning')
            level = row[0]
            if len(row) == 2:
                require(row[1] < 5, 'term alphabet')
                n, symbol = 1 << level, ALPHABET[row[1]]
                values = (n if symbol in '01*' else 0, n if symbol == '1' else 0)
            else:
                require(level > 0 and row[1] < i and row[2] < i and
                        self.terms[row[1]][0] == self.terms[row[2]][0] == level-1, 'term child levels')
                a, b = self.terms[row[1]], self.terms[row[2]]
                require(not (len(a) == len(b) == 2 and a[1] == b[1]), 'unmerged uniform canonical term')
                x, y = self.counts[row[1]], self.counts[row[2]]
                values = (x[0]+y[0], x[1]+y[1])
            keys.add(tuple(row)); self.terms.append(row); self.counts.append(values)
        proof_keys = set()
        for i, row in enumerate(records):
            if i % 4096 == 0:
                guard()
            require(type(row) is list and len(row) in (5, 7) and all(integer(x) for x in row)
                    and row[2] <= 62 and row[3] in (0, 1) and tuple(row[:4]) not in proof_keys,
                    'proof domain/interning')
            node, lo, level, mode, term = row[:5]
            require(source.normal(node, lo, 1 << level) == (node, lo) and term < len(self.terms)
                    and self.terms[term][0] == level, 'proof source normalization/term')
            if len(row) == 5:
                n, bits, ones = source.sums[node]
                tag = source.nodes[node][0]
                if n == bits and (mode or ones in (0, bits)):
                    code = 4 if mode else int(ones > 0)
                else:
                    require(level == 0 and tag in (1, 2), 'unsupported uniform shortcut')
                    code = 2 if tag == 1 else 3
                require(self.terms[term] == [level, code], 'uniform proof value')
            else:
                a, b = row[5:]
                require(level and a < i and b < i, 'proof forward child')
                for child, shift in ((a, 0), (b, 1 << (level-1))):
                    x, y = source.normal(node, lo+shift, 1 << (level-1))
                    require(self.records[child][:4] == [x, y, level-1, mode], 'proof child source span')
                x, y = self.records[a][4], self.records[b][4]
                u, v = self.terms[x], self.terms[y]
                expected = [level, u[1]] if len(u) == len(v) == 2 and u[1] == v[1] else [level, x, y]
                require(self.terms[term] == expected, 'proof ordered concatenation')
            proof_keys.add(tuple(row[:4])); self.records.append(row)

    def at(self, root, pos):
        row = self.terms[root]
        require(integer(pos) and pos < 1 << row[0], 'term character bounds')
        while len(row) == 3:
            half = 1 << (row[0]-1)
            root = row[1] if pos < half else row[2]
            if pos >= half:
                pos -= half
            row = self.terms[root]
        return ALPHABET[row[1]]


def verify(source, level, terms, records, modules, classes, summary, guard=lambda: None):
    p = Proof(source, terms, records, guard)
    n, bits, _ = source.sums[source.root]
    width, count = 1 << level, n >> level
    require(integer(level) and level <= 62 and len(modules) == (count if source.exact else 0), 'complete module domain')
    groups = defaultdict(list)
    used = set()
    module_keys = {'module', 'start_char', 'stop_char', 'start_bit', 'stop_bit',
                   'mask_root', 'content_root', 'mask_proof', 'content_proof', 'ones'}
    for j, r in enumerate(modules):
        if j % 256 == 0:
            guard()
        start = j*width
        require(set(r) == module_keys and all(integer(v) for v in r.values()) and r['module'] == j
                and r['start_char'] == start and r['stop_char'] == start+width,
                'module identity/coverage/units')
        require([r['start_bit'], r['stop_bit']] == [source.bit_rank(start), source.bit_rank(start+width)], 'bit coordinates')
        for mode, name in ((1, 'mask'), (0, 'content')):
            q = r[name+'_proof']
            require(q < len(records), 'module proof reference')
            node, lo = source.normal(source.root, start, width)
            require(records[q] == [node, lo, level, mode, r[name+'_root'], *records[q][5:]], 'module root proof')
            used.add(q)
        require(p.counts[r['content_root']] == (r['stop_bit']-r['start_bit'], r['ones']), 'module exact counts')
        groups[r['mask_root']].append(j)
    require([c['mask_root'] for c in classes] == sorted(groups), 'complete mask-class domain')
    mobile, mobile_classes, flat, singleton, structured, bit_only, logs = set(), 0, 0, 0, 0, 0, []
    for c in classes:
        guard()
        require(set(c) == {'mask_root', 'modules', 'status', 'bit_only', 'contents',
                            'distinguishing_witnesses', 'arrangements_log2_approx'}, 'class schema')
        members = groups[c['mask_root']]
        require(c['modules'] == members, 'mask-class supports')
        counts = Counter(modules[j]['content_root'] for j in members)
        reps = {}
        for j in members:
            reps.setdefault(modules[j]['content_root'], j)
        ids = sorted(counts)
        require(c['contents'] == [dict(root=i, count=counts[i], representative_module=reps[i]) for i in ids],
                'complete content-class multiplicities')
        status = 'singleton' if len(members) == 1 else 'flat' if len(ids) == 1 else 'mobile'
        b_only = p.counts[c['mask_root']][0] == width
        require(c['status'] == status and c['bit_only'] == b_only, 'class status/structure')
        witnesses = c['distinguishing_witnesses']
        require(len(witnesses) == len(ids)-1, 'distinguishing witness domain')
        for w, right in zip(witnesses, ids[1:]):
            require(w['left_module'] == reps[ids[0]] and w['right_module'] == reps[right], 'distinction supports')
            pos, a, b = w['difference']
            require(integer(pos) and pos < width and a != b and a in '01' and b in '01'
                    and p.at(ids[0], pos) == a and p.at(right, pos) == b
                    and source.char(reps[ids[0]]*width+pos) == a
                    and source.char(reps[right]*width+pos) == b, 'actual unequal-content witness')
        # Independent exact combinatorics; only the emitted logarithm is approximate.
        arrangements, seen = 1, 0
        for value in counts.values():
            arrangements *= math.comb(seen+value, value)
            seen += value
        log = math.log2(arrangements)
        require(type(c['arrangements_log2_approx']) in (float, int) and
                math.isclose(c['arrangements_log2_approx'], log, rel_tol=1e-8, abs_tol=1e-7), 'arrangement log metadata')
        logs.append(log)
        if status == 'mobile':
            mobile.update(members); mobile_classes += 1
            bit_only += int(b_only); structured += int(not b_only)
        flat += int(status == 'flat'); singleton += int(status == 'singleton')
    # Reject extraneous proof records, not just mismatching requested roots.
    stack = list(used)
    while stack:
        q = stack.pop()
        for child in records[q][5:]:
            if child not in used:
                used.add(child); stack.append(child)
    require(used == set(range(len(records))), 'unbound fragment proofs')
    term_ids = {r[4] for r in records}
    require(term_ids == set(range(len(terms))), 'unbound canonical terms')
    expected = dict(level=level, width_chars=width, source_chars=n, source_bits=bits,
        full_modules=count, resolved_modules=len(modules), unresolved_modules=count-len(modules),
        status='closed' if source.exact else 'unresolved-source',
        unresolved_reason='' if source.exact else 'opaque-or-mixed-run-source; whole census left unresolved',
        remainder=dict(start_char=count*width, stop_char=n, chars=n-count*width,
                       start_bit=source.bit_rank(count*width) if source.exact else None, stop_bit=bits, fixed=True),
        classes=len(classes), mobile_classes=mobile_classes, flat_classes=flat, singleton_classes=singleton,
        mobile_chars=len(mobile)*width,
        mobile_bits=sum(modules[j]['stop_bit']-modules[j]['start_bit'] for j in mobile),
        structured_mobile_classes=structured, bit_only_mobile_classes=bit_only,
        canonical_terms=len(terms), fragment_proofs=len(records), counterfactuals_computed=0,
        scale_units='structural-characters')
    require(all(summary.get(k) == v for k, v in expected.items()), 'scale summary')
    require(set(summary) == set(expected) | {'fragment_calls', 'memo_hits', 'arrangements_log2_approx'}, 'summary schema')
    require(integer(summary['fragment_calls']) and integer(summary['memo_hits'])
            and summary['fragment_calls'] >= len(records)+summary['memo_hits'], 'work counters')
    target_log = math.fsum(logs) if source.exact else None
    require(summary['arrangements_log2_approx'] is None if target_log is None else
            math.isclose(summary['arrangements_log2_approx'], target_log, rel_tol=1e-8, abs_tol=1e-7), 'scale log metadata')
    return dict(level=level, modules=len(modules), classes=len(classes), proofs=len(records),
                terms=len(terms), status=expected['status'], mobile_classes=mobile_classes)
