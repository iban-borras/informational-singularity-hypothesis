"""Independent compressed source oracle. Standard library; no executor imports."""
import json
import struct


N, B, O, D, LOW, HIGH, HEAD, HEAD_O, TAIL, TAIL_O, FIRST, LAST = range(12)
FIELDS = ('chars', 'bits', 'ones', 'delta', 'low', 'high', 'head', 'head_ones',
          'tail', 'tail_ones', 'first', 'last')
NODE_LIMIT, RECORD_LIMIT, BYTE_LIMIT = 8_000_000, 1_000_000, 512 << 20


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def index(i, n):
    return type(i) is int and 0 <= i < n


def nat(i):
    return type(i) is int and 0 <= i < 2**63


def progress(guard, phase, done, total):
    if hasattr(guard, 'progress'):
        guard.progress(phase, done, total)
    guard()


class Arena:
    """Independent integer summary algebra and exact interned word expressions."""
    def __init__(self, guard=lambda: None, limit=NODE_LIMIT):
        self.nodes, self.sums, self.table = [], [], {}
        self.slices, self.depths, self.equal_pairs = {}, {}, set()
        self.guard, self.limit = guard, limit
        self.add(0)

    def add(self, tag, data=None):
        key = tag, data
        if key in self.table:
            return self.table[key]
        if tag == 0 and data is None:
            s = (0,)*10+('', '')
        elif tag in (1, 2) and data is None:
            d, symbol = (1, '(') if tag == 1 else (-1, ')')
            s = (1, 0, 0, d, min(0, d), max(0, d), 0, 0, 0, 0, symbol, symbol)
        elif tag == 3:
            require(isinstance(data, tuple) and len(data) == 2 and nat(data[0])
                    and data[0] > 0 and type(data[1]) is int and data[1] in (0, data[0]),
                    'Independent exact-run domain')
            n, ones = data
            s = (n, n, ones, 0, 0, 0, n, ones, n, ones, '', '')
        elif tag == 5:
            require(isinstance(data, tuple) and len(data) == 2
                    and all(index(c, len(self.nodes)) for c in data), 'Independent concat references')
            a, b = (self.sums[c] for c in data)
            require(a[N] > 0 and b[N] > 0, 'Independent empty concat')
            s = (a[N]+b[N], a[B]+b[B], a[O]+b[O], a[D]+b[D],
                 min(a[LOW], a[D]+b[LOW]), max(a[HIGH], a[D]+b[HIGH]),
                 a[HEAD] if a[FIRST] else a[N]+b[HEAD],
                 a[HEAD_O] if a[FIRST] else a[O]+b[HEAD_O],
                 b[TAIL] if b[LAST] else a[TAIL]+b[N],
                 b[TAIL_O] if b[LAST] else a[TAIL_O]+b[O],
                 a[FIRST] or b[FIRST], b[LAST] or a[LAST])
            if s[N] == s[B] and s[O] in (0, s[B]):
                return self.add(3, (s[B], s[O]))
        else:
            raise ValueError('Independent oracle rejects opaque/malformed content')
        require(all(nat(s[i]) for i in (N, B, O, HEAD, HEAD_O, TAIL, TAIL_O))
                and all(type(s[i]) is int and -2**63 < s[i] < 2**63 for i in (D, LOW, HIGH)),
                'Independent summary coordinate overflow')
        require(len(self.nodes) < self.limit, 'Independent arena node ceiling')
        if len(self.nodes) % 4096 == 0:
            self.guard()
        out = len(self.nodes)
        self.nodes.append(key); self.sums.append(s); self.table[key] = out
        return out

    def cat(self, a, b):
        return b if not self.sums[a][N] else a if not self.sums[b][N] else self.add(5, (a, b))

    def join(self, parts):
        parts = [p for p in parts if self.sums[p][N]]
        while len(parts) > 1:
            parts = [self.cat(parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0] if parts else 0

    def sub(self, node, lo, hi):
        require(nat(lo) and nat(hi) and lo <= hi <= self.sums[node][N], 'Independent slice bounds')
        if lo == hi:
            return 0
        if lo == 0 and hi == self.sums[node][N]:
            return node
        key = node, lo, hi
        if key in self.slices:
            return self.slices[key]
        tag, data = self.nodes[node]
        if tag == 3:
            result = self.add(3, (hi-lo, hi-lo if data[1] else 0))
        else:
            require(tag == 5, 'Independent atomic slice')
            left, right = data
            cut = self.sums[left][N]
            if hi <= cut:
                result = self.sub(left, lo, hi)
            elif lo >= cut:
                result = self.sub(right, lo-cut, hi-cut)
            else:
                result = self.cat(self.sub(left, lo, cut), self.sub(right, 0, hi-cut))
        self.slices[key] = result
        return result

    def rank(self, node, stop):
        require(nat(stop) and stop <= self.sums[node][N], 'Independent rank bounds')
        count = 0
        while stop:
            s = self.sums[node]
            if stop == s[N]:
                return count+s[B]
            tag, data = self.nodes[node]
            if tag == 3:
                return count+stop
            require(tag == 5, 'Independent atomic rank')
            a, b = data
            if stop <= self.sums[a][N]:
                node = a
            else:
                count += self.sums[a][B]
                node, stop = b, stop-self.sums[a][N]
        return count

    def last_zero(self, node, target=0):
        key = node, target
        if key in self.depths:
            return self.depths[key]
        s = self.sums[node]
        if not s[LOW] <= target <= s[HIGH]:
            found = None
        elif s[D] == target:
            found = s[N]
        elif s[N] <= 1:
            found = 0 if target == 0 else None
        else:
            tag, data = self.nodes[node]
            require(tag == 5, 'Independent depth atom')
            a, b = data
            r = self.last_zero(b, target-self.sums[a][D])
            found = self.sums[a][N]+r if r is not None else self.last_zero(a, target)
        self.depths[key] = found
        return found

    def equal(self, a, b):
        if a == b or (a, b) in self.equal_pairs:
            return
        require(self.sums[a][N] == self.sums[b][N], 'Independent content lengths differ')
        require(len(self.equal_pairs) < RECORD_LIMIT, 'Independent equality capability ceiling')
        self.guard()
        cuts = [self.sums[d[0]][N] for t, d in (self.nodes[a], self.nodes[b]) if t == 5]
        require(bool(cuts), 'Independent ordered content differs')
        cut, n = min(cuts), self.sums[a][N]
        require(0 < cut < n, 'Independent equality split')
        self.equal(self.sub(a, 0, cut), self.sub(b, 0, cut))
        self.equal(self.sub(a, cut, n), self.sub(b, cut, n))
        self.equal_pairs.add((a, b))

    def records(self, rows):
        require(0 < len(rows) <= self.limit, 'Independent raw arena count')
        ids = []
        for i, row in enumerate(rows):
            if i % 4096 == 0:
                progress(self.guard, 'exact content records', i, len(rows))
            require(isinstance(row, (list, tuple)) and len(row) == 2, 'Independent raw record')
            tag, data = row
            require(type(tag) is int, 'Independent raw tag')
            if tag == 5:
                require(isinstance(data, (list, tuple)) and len(data) == 2 and
                        all(index(c, i) for c in data), 'Independent forward graph reference')
                data = tuple(ids[c] for c in data)
            elif isinstance(data, (list, tuple)):
                data = tuple(data)
            ids.append(self.add(tag, data))
        return ids


def binary(payload, arena):
    require(isinstance(payload, bytes) and 24 <= len(payload) <= 16 << 20, 'Independent binary size')
    magic, version, count, root, flags = struct.unpack_from('<8sIIII', payload)
    require(magic == b'HSIOPSD2' and version == 1 and flags == 0 and root == count-1
            and 0 < count <= min(NODE_LIMIT, len(payload)-24), 'Independent binary header')
    rows, pos = [], 24
    try:
        for _ in range(count):
            tag = payload[pos]; pos += 1
            data = None
            if tag == 3:
                data = struct.unpack_from('<QQ', payload, pos); pos += 16
            elif tag == 5:
                data = struct.unpack_from('<II', payload, pos); pos += 8
            require(tag in (0, 1, 2, 3, 5), 'Independent binary opaque tag')
            rows.append((tag, data))
    except (IndexError, struct.error) as exc:
        raise ValueError('Independent binary truncated') from exc
    require(pos == len(payload), 'Independent binary trailing bytes')
    ids = arena.records(rows)
    seen, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            if rows[i][0] == 5:
                stack.extend(rows[i][1])
    require(len(seen) == count, 'Independent binary unreachable records')
    return rows, ids, root


class Reader:
    def __init__(self, payload, guard=lambda: None):
        require(isinstance(payload, bytes) and len(payload) <= BYTE_LIMIT, 'Independent codec size')
        self.v = v = json.loads(payload)
        require(set(v) == {'schema', 'graph_root', 'graph', 'views', 'templates', 'roots'} and
                v['schema'] == 'hsi-interval-provenance-v1', 'Independent source codec schema')
        require(sum(len(v[k]) for k in ('graph', 'views', 'templates')) < NODE_LIMIT,
                'Independent codec node ceiling')
        require(v['graph'] and v['graph'][0] == [0, None], 'Independent empty graph')
        self.a = a = Arena(guard)
        self.ids = ids = a.records(v['graph'])
        require(index(v['graph_root'], len(ids)), 'Independent graph root')
        self.template_by_input = {}
        for i, t in enumerate(v['templates']):
            if i % 4096 == 0:
                progress(guard, 'independent relative templates', i, len(v['templates']))
            require(set(t) == {'input', 'output', 'parts'} and all(index(t[k], len(ids))
                    for k in ('input', 'output')), 'Independent template references')
            require(t['input'] not in self.template_by_input, 'Independent duplicate input template')
            raw, out = t['input'], ids[t['output']]
            tag, data = v['graph'][raw]
            s = a.sums[ids[raw]]
            if tag != 5 or not s[FIRST]:
                expected, content = [['copy', 0, s[N]]] if s[N] else [], ids[raw]
            else:
                l, r = data
                require(l in self.template_by_input and r in self.template_by_input,
                        'Independent missing child template')
                ta, tb = self.template_by_input[l], self.template_by_input[r]
                x, y = a.sums[ids[l]], a.sums[ids[r]]
                pa, pb = (ids[v['templates'][j]['output']] for j in (ta, tb))
                la, lb = a.sums[pa][N], a.sums[pb][N]
                if x[LAST] == '(' and y[FIRST] == ')' and x[TAIL]+y[HEAD] > 0:
                    bit = int(x[TAIL_O]+y[HEAD_O] == x[TAIL]+y[HEAD])
                    al, bl = la-x[TAIL]-1, y[HEAD]+1
                    expected = [['child', ta, 0, al, 0],
                                ['collapse', bit, x[N]-x[TAIL]-1, x[N]+y[HEAD]+1],
                                ['child', tb, bl, lb, x[N]]]
                    content = a.join((a.sub(pa, 0, al), a.add(3, (1, bit)), a.sub(pb, bl, lb)))
                else:
                    expected = [['child', ta, 0, la, 0], ['child', tb, 0, lb, x[N]]]
                    content = a.cat(pa, pb)
            require(t['parts'] == expected, 'Independent ordered template mapping differs')
            a.equal(content, out)
            self.template_by_input[raw] = i
        self.views = views = v['views']
        require(views and views[0] == dict(kind='empty', content=0, parents=[], data=[]),
                'Independent empty view')
        arities = {'empty': 0, 'source': 0, 'literal': 0, 'unknown': 0,
                   'concat': 2, 'slice': 1, 'trim': 1, 'pass': 1, 'hybrid': 1}
        for i, w in enumerate(views):
            if i % 32 == 0:
                progress(guard, 'independent operation views', i, len(views))
            require(set(w) == {'kind', 'content', 'parents', 'data'} and w['kind'] in arities and
                    len(w['parents']) == arities[w['kind']] and all(index(c, i) for c in w['parents'])
                    and index(w['content'], len(ids)), 'Independent view closure/reference')
            kind, parents, d = w['kind'], w['parents'], w['data']
            node = ids[w['content']]
            parent = ids[views[parents[0]]['content']] if parents else None
            if kind == 'empty':
                require(i == 0, 'Independent duplicate empty view'); content = 0
            elif kind == 'source':
                require(len(d) == 3 and isinstance(d[0], str) and d[0] and nat(d[1]) and nat(d[2])
                        and nat(d[1]+a.sums[node][N]) and nat(d[2]+a.sums[node][B]),
                        'Independent source coordinates')
                content = node
            elif kind in ('literal', 'unknown'):
                require(len(d) == 1 and isinstance(d[0], str) and d[0], 'Independent literal/reason')
                if kind == 'literal':
                    require(a.nodes[node][0] in (1, 2, 3), 'Independent nonliteral insertion')
                content = node
            elif kind == 'concat':
                content = a.cat(*(ids[views[c]['content']] for c in parents))
            elif kind in ('slice', 'trim'):
                require(len(d) == 2, 'Independent view slice declaration')
                content = a.sub(parent, *d)
            elif kind == 'pass':
                require(len(d) == 2 and isinstance(d[0], str) and d[0] and index(d[1], len(v['templates'])),
                        'Independent pass declaration')
                t = v['templates'][d[1]]
                a.equal(parent, ids[t['input']]); content = ids[t['output']]
            else:
                content = self.hybrid(parent, d)
            a.equal(content, node)
        require(v['roots'] and all(index(r, len(views)) for r in v['roots']), 'Independent view roots')

    def hybrid(self, parent, d):
        a, ts = self.a, self.v['templates']
        require(len(d) == 5 and isinstance(d[0], str) and d[0] and all(type(x) is int for x in d[1:4])
                and d[1] > 0 and 0 < d[3] < d[2], 'Independent H declaration')
        _, outer, inner, overlap, schedule = d
        size, pos, cursor, i, outputs = a.sums[parent][N], 0, 0, 0, []
        while pos < size:
            a.guard()
            end = min(pos+outer, size)
            block = a.sub(parent, pos, end)
            cut = (a.last_zero(block) or end-pos) if end-pos == outer else end-pos
            local = 0
            while local < cut:
                require(i < len(schedule), 'Independent missing H dispatch')
                row = schedule[i]
                require(len(row) == 9 and all(type(x) is int for x in row), 'Independent H row')
                stop, tid = min(local+inner, cut), row[6]
                require(index(tid, len(ts)), 'Independent H template')
                t = ts[tid]
                a.equal(a.sub(parent, pos+local, pos+stop), self.ids[t['input']])
                out = self.ids[t['output']]
                length = a.sums[out][N]
                drop = overlap if local and length > overlap else 0
                require(row == [pos, end, pos+cut, pos+local, pos+stop, drop, tid, cursor, cursor+length-drop],
                        'Independent H dispatch differs')
                outputs.append(a.sub(out, drop, length))
                cursor += length-drop; i += 1
                local = stop-overlap if stop < cut else stop
            pos += cut
        require(i == len(schedule), 'Independent surplus H dispatch')
        return a.join(outputs)

    def query(self, item):
        require(set(item) == {'schema', 'view', 'query_chars', 'query_bits', 'parent_semantics',
                             'leaf_materialization'} and item['schema'] == 'hsi-source-closed-query-v1'
                and item['parent_semantics'] == 'complete-ordered-interval-DAG'
                and item['leaf_materialization'] == 'not-requested', 'Independent query schema')
        require(index(item['view'], len(self.views)), 'Independent query view')
        node = self.ids[self.views[item['view']]['content']]
        lo, hi = item['query_chars']
        require(nat(lo) and nat(hi) and lo <= hi <= self.a.sums[node][N], 'Independent query bounds')
        require(item['query_bits'] == [self.a.rank(node, lo), self.a.rank(node, hi)],
                'Independent structural/observable units differ')

    def frontier(self, view, lo, hi):
        output = []
        def walk(v, start, stop):
            if start == stop:
                return
            require(len(output) <= RECORD_LIMIT, 'Independent interface record ceiling')
            w = self.views[v]
            kind, d, parents = w['kind'], w['data'], w['parents']
            if kind == 'concat':
                left, right = parents
                cut = self.a.sums[self.ids[self.views[left]['content']]][N]
                if start < cut:
                    walk(left, start, min(stop, cut))
                if stop > cut:
                    walk(right, max(0, start-cut), stop-cut)
            elif kind in ('slice', 'trim'):
                walk(parents[0], start+d[0], stop+d[0])
            elif kind in ('source', 'literal', 'unknown'):
                r = dict(kind=kind, view=v, chars=[start, stop])
                if kind == 'source':
                    node = self.ids[w['content']]
                    r.update(origin=d[0], source_chars=[d[1]+start, d[1]+stop],
                             source_bits=[d[2]+self.a.rank(node, x) for x in (start, stop)])
                else:
                    r['role' if kind == 'literal' else 'reason'] = d[0]
                output.append(r)
            elif kind == 'pass':
                output.append(dict(kind='template-interval', view=v, parent=parents[0], operation=d[0],
                                   template=d[1], template_output=[start, stop], input_shift=0))
            else:
                require(kind == 'hybrid', 'Independent unsupported interface')
                for pos, end, cut, a, b, drop, tid, low, high in d[4]:
                    x, y = max(low, start), min(high, stop)
                    if x < y:
                        output.append(dict(kind='template-interval', view=v, parent=parents[0],
                            operation=f'{d[0]}/b{pos}/c{a-pos}', template=tid,
                            template_output=[x-low+drop, y-low+drop], input_shift=a))
        walk(view, lo, hi)
        return output


def norm(rows, ids, arena, fragment):
    side, node, lo, hi = fragment
    require(type(side) is int and side in (0, 1) and index(node, len(rows)) and nat(lo) and nat(hi)
            and lo <= hi <= arena.sums[ids[node]][N], 'Independent proof fragment')
    while lo < hi and rows[node][0] == 5:
        left, right = rows[node][1]
        cut = arena.sums[ids[left]][N]
        if hi <= cut:
            node = left
        elif lo >= cut:
            node, lo, hi = right, lo-cut, hi-cut
        else:
            break
    return [side, node, lo, hi]


def check_proofs(reader, target_rows, target_ids, records):
    """Check coverage and strictly decreasing splits; never trust a word hash."""
    require(len(records) <= RECORD_LIMIT, 'Independent proof count ceiling')
    rows = (reader.v['graph'], target_rows)
    maps = (reader.ids, target_ids)
    a = reader.a
    for i, r in enumerate(records):
        if i % 4096 == 0:
            progress(a.guard, 'exact split/coverage proofs', i, len(records))
        require(set(r) == {'left', 'right', 'kind', 'children'}, 'Independent proof schema')
        x, y = r['left'], r['right']
        require(len(x) == len(y) == 4 and x[0] == 0 and y[0] == 1, 'Independent proof sides')
        for f in (x, y):
            require(norm(rows[f[0]], maps[f[0]], a, f) == f, 'Independent proof normalization')
        n = x[3]-x[2]
        require(n == y[3]-y[2], 'Independent proof lengths')
        k, children = r['kind'], r['children']
        sx, sy = (a.sums[maps[f[0]][f[1]]] for f in (x, y))
        if k == 'empty':
            require(n == 0 and not children, 'Independent empty witness')
        elif k == 'structure':
            require(not children and x[2] == y[2] == 0 and x[3] == sx[N] and y[3] == sy[N]
                    and maps[0][x[1]] == maps[1][y[1]], 'Independent structure witness')
        elif k == 'run':
            require(not children and sx[N] == sx[B] and sy[N] == sy[B] and sx[O] in (0, sx[B])
                    and sy[O] in (0, sy[B]) and bool(sx[O]) == bool(sy[O]), 'Independent run witness')
        else:
            require(k == 'split' and len(children) == 2 and all(index(c, i) for c in children),
                    'Independent forward/cyclic split proof')
            first, second = (records[c] for c in children)
            cut = first['left'][3]-first['left'][2]
            require(0 < cut < n, 'Independent proof must decrease')
            for child, lo, hi in ((first, 0, cut), (second, cut, n)):
                for name, f in (('left', x), ('right', y)):
                    wanted = [*f[:2], f[2]+lo, f[2]+hi]
                    require(child[name] == norm(rows[f[0]], maps[f[0]], a, wanted),
                            'Independent split coverage/order differs')
    return rows, maps


def binding(reader, target_rows, target_ids, records, proof, left, right):
    require(index(proof, len(records)), 'Independent missing binding proof')
    r, a = records[proof], reader.a
    require(r['left'] == norm(reader.v['graph'], reader.ids, a, left) and
            r['right'] == norm(target_rows, target_ids, a, right), 'Independent binding proof domain')


def recipe(reader, source_node, target_rows, target_ids, target_root, proofs, book, receipts, partition, geometry):
    """Bind the source occurrence and every historical frame, not just totals."""
    a, v, ids = reader.a, reader.views, reader.ids
    require(len(book['frames']) == len(partition) == len(receipts['B24.json']['passes']) == 36,
            'Independent historical frame domain')
    require(all(w['kind'] in ('empty', 'source', 'literal', 'concat', 'hybrid') for w in v),
            'Independent unexpected source history/unknown support')
    sources = [i for i, w in enumerate(v) if w['kind'] == 'source']
    require(sources == [book['source']], 'Independent source occurrence domain')
    s = book['source']
    a.equal(ids[v[s]['content']], source_node)
    require(v[s]['data'][1:] == [0, 0], 'Independent source origin offsets')
    literals = {w['data'][0]: i for i, w in enumerate(v) if w['kind'] == 'literal'}
    require(set(literals) == {'B24/base/state-bit', 'B24/frame/open', 'B24/frame/close', 'B24/frame/state-bit'}
            and sum(w['kind'] == 'literal' for w in v) == 4, 'Independent insertion occurrence domain')
    zero, op, cl, one = (literals[n] for n in ('B24/base/state-bit', 'B24/frame/open',
                                             'B24/frame/close', 'B24/frame/state-bit'))
    for view, tag, data in ((zero, 3, (1, 0)), (op, 1, None), (cl, 2, None), (one, 3, (1, 1))):
        a.equal(ids[v[view]['content']], a.add(tag, data))

    def leaves(root, stops):
        stack, found = [root], []
        while stack:
            r = stack.pop()
            if r in stops:
                found.append(r)
            else:
                require(v[r]['kind'] == 'concat', 'Independent recipe composition order')
                stack.extend(reversed(v[r]['parents']))
        return found

    base = book['base']
    require(leaves(base, {s, zero}) == [s, zero], 'Independent base must append zero')
    frames = [r['view'] for r in book['frames']]
    require(leaves(frames[0], {op, s, zero, cl, one}) == [op, s, zero, cl, one],
            'Independent initial frame wrapper')
    source_summary = a.sums[source_node]
    for name, node in (('B23.json', source_node), ('B24.json', target_ids[target_root])):
        require(receipts[name]['independent_snapshot_payload_equality_claim'] is False and
                receipts[name]['snapshot_payload_reads'] == 0 and receipts[name]['snapshot_payload_writes'] == 0,
                'Independent source scope changed')
        require(receipts[name]['summary'] == dict(zip(FIELDS, a.sums[node])), 'Independent receipt summary')
    chars, bits = source_summary[N]+1, source_summary[B]+1
    for j, (row, declared) in enumerate(zip(book['frames'], partition)):
        f, following = row['view'], row['following']
        require(index(f, len(v)) and index(following, len(v)), 'Independent frame view')
        n = ids[v[f]['content']]
        t = ids[v[following]['content']]
        fs, ts = a.sums[n], a.sums[t]
        require(row['frame'] == declared['frame'] == j+1 and
                [row['chars'], row['bits'], row['ones']] == [fs[N], fs[B], fs[O]],
                'Independent frame measures')
        require([row['start_char'], row['stop_char'], row['start_bit'], row['stop_bit']] ==
                [chars, chars+fs[N], bits, bits+fs[B]] ==
                [declared['start_char'], declared['stop_char'], declared['start_bit'], declared['stop_bit']],
                'Independent frame partition order/units')
        require([declared['chars'], declared['bits'], declared['ones']] == [fs[N], fs[B], fs[O]]
                and declared['generating_pass'] == j, 'Independent partition witness')
        binding(reader, target_rows, target_ids, proofs, row['binding_proof'],
                [0, v[f]['content'], 0, fs[N]], [1, target_root, chars, chars+fs[N]])
        require(a.rank(target_ids[target_root], chars) == bits and
                a.rank(target_ids[target_root], chars+fs[N]) == bits+fs[B], 'Independent target ranks')
        w = v[following]
        require(w['kind'] == 'hybrid' and w['parents'] == [f] and w['data'][1:4] == list(geometry)
                and w['data'][0] == f'B24/H-pass-{j+1:02d}', 'Independent historical H chain')
        witness = dict(pass_number=j+1, input_chars=fs[N], output_chars=ts[N], output_bits=ts[B],
                       output_ones=ts[O], had_changes=fs[N] != ts[N])
        require(witness == row['pass_witness'] == receipts['B24.json']['passes'][j],
                'Independent historical pass witness')
        require(witness['had_changes'] == (j < 35), 'Independent append-before-prune stopping')
        require(following == (frames[j+1] if j < 35 else book['stopping_view']),
                'Independent frame successor')
        chars += fs[N]; bits += fs[B]
    total = book['total']
    require(leaves(total, {base, *frames}) == [base, *frames], 'Independent complete frame concatenation')
    require(chars == a.sums[target_ids[target_root]][N] and bits == a.sums[target_ids[target_root]][B]
            and book['target_root'] == target_root, 'Independent whole-source coverage')
    binding(reader, target_rows, target_ids, proofs, book['whole_proof'],
            [0, v[total]['content'], 0, chars], [1, target_root, 0, chars])
    require(reader.v['roots'] == [s, base, *frames, book['stopping_view'], total], 'Independent final roots')


def fixed_queries(partition):
    result = []
    for r in partition:
        n, m, f = r['chars'], r['chars']//2, r['frame']
        for label, lo, hi in (('whole', 0, n), ('left', 0, m), ('right', m, n), ('empty', 0, 0),
                ('head', 0, min(3, n)), ('tail', max(0, n-3), n), ('middle', m, min(m+1, n)), ('empty-end', n, n)):
            result.append(dict(id=f'F{f:02d}/{label}', frame=f, query_chars=[lo, hi]))
    return result
