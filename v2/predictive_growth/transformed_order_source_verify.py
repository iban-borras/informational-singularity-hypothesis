"""Independent compressed B6g source semantics and scalar probability replay.

No imports from transformed_order_source/pipeline or its public executor.
Common inputs are the previously audited codec Reader and saved-file formats.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import random
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from . import source_provenance_verify as codec
from . import lineage_reorganisation_source_verify as native
from . import transformed_order_verify as bank
from .runtime import Budget, atomic, canonical, digest, lock, read, sha


def require(ok, why):
    if not ok:
        raise ValueError('B6g source oracle: '+why)


def merge(parts):
    parts = [p for p in parts if p[0]]
    if not parts:
        return (0, None, (), (), ())
    affine = parts[0][1]
    flags, ops, hulls = set(), set(), {}
    for i, p in enumerate(parts):
        flags.update(p[2]); ops.update(p[4])
        if i:
            other = p[1]
            affine = ((affine[0], affine[1], other[2]) if affine and other
                      and affine[0] == other[0] and affine[2] == other[1] else None)
        for o, a, b in p[3]:
            old = hulls.get(o, (a, b))
            hulls[o] = min(old[0], a), max(old[1], b)
    return (sum(p[0] for p in parts), affine, tuple(sorted(flags)),
            tuple((o, *hulls[o]) for o in sorted(hulls)), tuple(sorted(ops)))


class Queries:
    def __init__(self, reader, guard=lambda: None):
        self.r, self.guard, self.memo, self.work = reader, guard, {}, 0

    def tick(self):
        self.work += 1
        require(self.work <= 1_000_000, 'query ceiling; no partial ancestry')
        self.guard()

    def size(self, view):
        return self.r.a.sums[self.r.ids[self.r.views[view]['content']]][0]

    def routes(self, tid, lo, hi, offset=0):
        self.tick()
        t = self.r.v['templates'][tid]
        ni = self.r.a.sums[self.r.ids[t['input']]][0]
        no = self.r.a.sums[self.r.ids[t['output']]][0]
        require(0 <= lo <= hi <= no, 'template range')
        if lo == hi:
            return
        if lo == 0 and hi == no:
            yield offset, offset+ni, no, ni != no
            return
        cursor = 0
        for p in t['parts']:
            n = p[3]-p[2] if p[0] == 'child' else p[2]-p[1] if p[0] == 'copy' else 1
            a, b = max(lo, cursor), min(hi, cursor+n)
            if a < b:
                if p[0] == 'child':
                    yield from self.routes(p[1], p[2]+a-cursor, p[2]+b-cursor, offset+p[4])
                elif p[0] == 'copy':
                    yield offset+p[1]+a-cursor, offset+p[1]+b-cursor, b-a, False
                else:
                    yield offset+p[2], offset+p[3], 1, True
            cursor += n

    def transformed(self, parent, tid, lo, hi, shift, operation):
        pieces = []
        for a, b, n, collapsed in self.routes(tid, lo, hi):
            p = self.query(parent, shift+a, shift+b)
            pieces.append((n, None, tuple(sorted(set(p[2])|{'collapse'})), p[3],
                           tuple(sorted(set(p[4])|{operation}))) if collapsed else p)
        return merge(pieces)

    def query(self, view, lo, hi):
        key = view, lo, hi
        if key in self.memo:
            return self.memo[key]
        self.tick()
        require(0 <= lo <= hi <= self.size(view), 'view range')
        n = self.r.views[view]
        kind, ps, d = n['kind'], n['parents'], n['data']
        if lo == hi:
            p = merge([])
        elif kind == 'source':
            a, b = d[1]+lo, d[1]+hi
            p = hi-lo, (d[0], a, b), (), ((d[0], a, b),), ()
        elif kind in ('literal', 'unknown'):
            h = ((f'literal/{d[0]}', 0, self.size(view)),) if kind == 'literal' else ()
            p = hi-lo, None, (kind,), h, ()
        elif kind in ('slice', 'trim'):
            p = self.query(ps[0], d[0]+lo, d[0]+hi)
        elif kind == 'concat':
            cut = self.size(ps[0])
            p = merge(([self.query(ps[0], lo, min(cut, hi))] if lo < cut else [])+
                      ([self.query(ps[1], max(0, lo-cut), hi-cut)] if hi > cut else []))
        elif kind == 'pass':
            p = self.transformed(ps[0], d[1], lo, hi, 0, d[0])
        elif kind == 'hybrid':
            parts = []
            for pos, _, _, a, _, drop, tid, begin, end in d[4]:
                left, right = max(lo, begin), min(hi, end)
                if left < right:
                    parts.append(self.transformed(ps[0], tid, drop+left-begin,
                        drop+right-begin, a, f'{d[0]}/b{pos}/c{a-pos}'))
            p = merge(parts)
        else:
            raise ValueError('B6g source oracle: unsupported query')
        require(p[0] == hi-lo, 'incomplete parents')
        self.memo[key] = p
        return p

    def certificate(self, view, lo, hi):
        n, affine, flags, hulls, ops = self.query(view, lo, hi)
        root = self.r.ids[self.r.views[view]['content']]
        return dict(chars=n, affine=affine, flags=flags, ancestor_hulls=hulls, operations=ops,
            physical_class='U' if 'unknown' in flags else 'C' if affine else 'A',
            expression=dict(view=view, query_chars=[lo, hi], query_bits=[self.r.a.rank(root, x) for x in (lo, hi)],
                            semantics='complete-ordered-parent-DAG'))

    def handle(self, view, lo, hi):
        p = self.query(view, lo, hi)
        if not p[0]:
            return ('empty',)
        if p[1]:
            return ('source', *p[1])
        n = self.r.views[view]
        ps, d = n['parents'], n['data']
        if n['kind'] in ('literal', 'unknown'):
            return n['kind'], view, lo, hi
        if n['kind'] in ('slice', 'trim'):
            return self.handle(ps[0], lo+d[0], hi+d[0])
        if n['kind'] == 'concat':
            cut = self.size(ps[0])
            if hi <= cut:
                return self.handle(ps[0], lo, hi)
            if lo >= cut:
                return self.handle(ps[1], lo-cut, hi-cut)
            return ('join', self.handle(ps[0], lo, cut), self.handle(ps[1], 0, hi-cut))
        if n['kind'] == 'pass':
            return self.pass_handle(ps[0], d[1], lo, hi, 0, d[0])
        parts = []
        for pos, _, _, a, _, drop, tid, begin, end in d[4]:
            x, y = max(lo, begin), min(hi, end)
            if x < y:
                parts.append(self.pass_handle(ps[0], tid, drop+x-begin, drop+y-begin, a,
                                              f'{d[0]}/b{pos}/c{a-pos}'))
        return parts[0] if len(parts) == 1 else ('join', *parts)

    def pass_handle(self, parent, tid, lo, hi, shift, operation):
        routes = list(self.routes(tid, lo, hi))
        require(bool(routes), 'empty nonempty handle')
        require(all(a[1] == b[0] for a, b in zip(routes, routes[1:])), 'P input partition has a gap')
        if not any(r[3] for r in routes):
            return self.handle(parent, shift+routes[0][0], shift+routes[-1][1])
        return ('P-query', operation, parent, tid, lo, hi, shift)


def bit_boundary(reader, view, count):
    node = reader.ids[reader.views[view]['content']]
    a = reader.a
    if count == 0:
        return 0
    if count == a.sums[node][1]:
        return a.sums[node][0]
    offset = 0
    while True:
        tag, d = a.nodes[node]
        if tag == 3:
            return offset+count
        require(tag == 5, 'inverse observable coordinate')
        left, right = d
        if a.sums[left][1] >= count and a.sums[left][1]:
            node = left
        else:
            count -= a.sums[left][1]
            offset += a.sums[left][0]
            node = right


def component_maps(pieces, seed):
    """Independent end-before-start sweep; no quadratic all-pairs graph."""
    parent = list(range(len(pieces)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    events = defaultdict(list)
    for i, p in enumerate(pieces):
        for origin, lo, hi in p['certificate']['ancestor_hulls']:
            events[origin].append((lo, 1, i))
            events[origin].append((hi, 0, i))
    for timeline in events.values():
        active = set()
        for _, opening, i in sorted(timeline):
            if opening:
                if active:
                    a, b = root(i), root(next(iter(active)))
                    parent[max(a, b)] = min(a, b)
                active.add(i)
            else:
                active.discard(i)
    groups = defaultdict(list)
    for i in range(len(pieces)):
        groups[root(i)].append(i)
    components = sorted(groups.values(), key=lambda g: g[0])
    signatures, classes = [], []
    for serial, group in enumerate(components):
        tracks = defaultdict(list)
        for i in group:
            tracks[pieces[i]['track']].append(i)
        signature = []
        for track, ids in sorted(tracks.items()):
            ids.sort(key=lambda i: pieces[i]['position'])
            offset = pieces[ids[0]]['position']
            attrs = []
            for i in ids:
                p, c = pieces[i], pieces[i]['certificate']
                a = (p['bits'], c['chars'], c['physical_class'], tuple(c['flags']), tuple(c['operations']),
                     p['barrier_before'], tuple(tuple(sum(z >= 0 for z in p[v][s]) for s in ('head', 'tail'))
                                                for v in ('low', 'high')))
                attrs.append((p['position']-offset, a))
            signature.append((track, tuple(attrs)))
        if any(pieces[i]['certificate']['physical_class'] == 'U' for i in group):
            signature.append(('pinned-unknown', serial))
        signatures.append(tuple(signature))
    by_signature = {}
    for i, sig in enumerate(signatures):
        if sig not in by_signature:
            by_signature[sig] = len(classes)
            classes.append([])
        classes[by_signature[sig]].append(i)
    rng, maps = random.Random(seed), [list(range(len(pieces)))]
    for _ in range(127):
        mapping = list(range(len(pieces)))
        for g in classes:
            targets = g.copy()
            for i in range(len(targets)-1, 0, -1):
                j = rng.randrange(i+1)
                targets[i], targets[j] = targets[j], targets[i]
            for x, y in zip(g, targets):
                key = lambda i: (pieces[i]['track'], pieces[i]['position'])
                for a, b in zip(sorted(components[x], key=key), sorted(components[y], key=key)):
                    mapping[a] = b
        maps.append(mapping)
    return dict(components=components, exchange_classes=classes, maps=maps,
        distinct_maps=len({tuple(m) for m in maps}),
        mobile_pieces=sum(len(components[i]) for g in classes if len(g) > 1 for i in g))


def edge_function(state):
    contexts = {tuple(c['word']): c['counts'] for c in state['contexts']}
    @lru_cache(maxsize=1_000_000)
    def score(tail, head):
        history = [z for z in tail if z >= 0]
        following = [z for z in head if z >= 0]
        if not history or not following:
            return None
        cc = kk = 0.
        active = 0
        for symbol in following:
            transition = state['transitions'][history[-1]]
            mass1 = sum(transition)
            q = (transition[symbol]+.5)/(mass1+36)
            counts = next((contexts[tuple(history[-k:])] for k in range(min(4, len(history)), 0, -1)
                           if tuple(history[-k:]) in contexts), None)
            if counts is not None:
                mass = sum(counts)
                pp = (counts[symbol]+8*q)/(mass+8)
                qa = (mass*transition[symbol]/mass1+8*q)/(mass+8)
                cc += math.log2(pp/q); kk += math.log2(pp/qa); active += 1
            history.append(symbol)
        return cc/len(following), kk/len(following), len(following), active
    return score


def verify_scores(prepared, models, result, guard=lambda: None):
    pieces = prepared['pieces']
    edges = []
    for track in (0, 1):
        ids = [i for i, p in enumerate(pieces) if p['track'] == track]
        for a, b in zip(ids, ids[1:]):
            if not pieces[b]['barrier_before']:
                kinds = {pieces[i]['certificate']['physical_class'] for i in (a, b)}
                edges.append((track, a, b, 'U' if 'U' in kinds else 'C' if kinds == {'C'} else 'A'))
    look = {(r['view'], r['model'], r['budget'], r['replica'], r['track'], r['domain'], r['weighting']): r
            for r in result['rows']}
    checked = 0
    for name, state in models.items():
        view, model, budget = name.split('-')
        budget = int(budget)
        score = edge_function(state)
        cache = {}
        for replica, m in enumerate(prepared['bundle']['maps']):
            guard()
            map_key = tuple(m)
            if map_key not in cache:
                values = []
                for track, a, b, domain in edges:
                    aa, bb = m[a], m[b]
                    value = score(tuple(pieces[aa][view]['tail']), tuple(pieces[bb][view]['head']))
                    family = (prepared['family_ids'][aa], prepared['family_ids'][bb])
                    values.append((track, domain, value, family))
                local = {}
                for track in (0, 1):
                    for domain in ('all', 'C', 'A', 'U'):
                        vv = [(v, f) for t, d, v, f in values if t == track and v is not None and (domain == 'all' or domain == d)]
                        counts = Counter(f for _, f in vv)
                        for weighting in ('visits', 'closed-ancestor-edge-family'):
                            ww = [1. if weighting == 'visits' else 1./counts[f] for _, f in vv]
                            mass = math.fsum(ww)
                            local[track, domain, weighting] = dict(
                                C=math.fsum(w*v[0] for w, (v, _) in zip(ww, vv))/mass if mass else None,
                                K=math.fsum(w*v[1] for w, (v, _) in zip(ww, vv))/mass if mass else None,
                                scored_edges=len(vv), family_edges=len(counts), weight_mass=mass,
                                prefix_visits=sum(v[2] for v, _ in vv), active=sum(v[3] for v, _ in vv))
                cache[map_key] = local
            for key, expected in cache[map_key].items():
                actual = look[view, model, budget, replica, *key]
                for k, v in expected.items():
                    bank.equal(v, actual[k], 'source-score/'+k)
                checked += 1
    require(checked == len(result['rows']), 'extra or missing score rows')
    return checked


class Responses:
    def __init__(self, reader, guard=lambda: None):
        self.r = reader
        self.empty = bytearray(len(reader.a.nodes))
        for i, (tag, d) in enumerate(reader.a.nodes):
            if i % 4096 == 0:
                guard()
            if tag == 5:
                a, b = d
                x, y = reader.a.sums[a], reader.a.sums[b]
                self.empty[i] = bool(self.empty[a] or self.empty[b] or
                    (x[8] == y[6] == 0 and x[11] == '(' and y[10] == ')'))

    @staticmethod
    def join(x, y):
        a, ex = x; b, ey = y
        if not a[0]: return y
        if not b[0]: return x
        s = (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3], min(a[4], a[3]+b[4]),
            max(a[5], a[3]+b[5]), a[6] if a[10] else a[0]+b[6],
            a[7] if a[10] else a[2]+b[7], b[8] if b[11] else a[8]+b[0],
            b[9] if b[11] else a[9]+b[2], a[10] or b[10], b[11] or a[11])
        return s, bool(ex or ey or (a[8] == b[6] == 0 and a[11] == '(' and b[10] == ')'))

    def fragment(self, node, lo, hi):
        if lo == hi:
            return (0,)*10+('', ''), False
        a = self.r.a
        if lo == 0 and hi == a.sums[node][0]:
            return a.sums[node], bool(self.empty[node])
        tag, d = a.nodes[node]
        if tag == 3:
            n, o = hi-lo, hi-lo if d[1] else 0
            return (n, n, o, 0, 0, 0, n, o, n, o, '', ''), False
        require(tag == 5, 'partial response atom')
        left, right = d
        cut = a.sums[left][0]
        if hi <= cut: return self.fragment(left, lo, hi)
        if lo >= cut: return self.fragment(right, lo-cut, hi-cut)
        return self.join(self.fragment(left, lo, cut), self.fragment(right, 0, hi-cut))

    def event(self, view, event):
        lo, hi, ba, bb, height, value = map(int, event[:6])
        root = self.r.ids[self.r.views[view]['content']]
        require(0 <= lo < hi <= self.r.a.sums[root][0] and hi-lo >= 3, 'response bounds')
        s, empty = self.fragment(root, lo, hi)
        inside, _ = self.fragment(root, lo+1, hi-1)
        left, _ = self.fragment(root, lo, lo+1)
        right, _ = self.fragment(root, hi-1, hi)
        require([self.r.a.rank(root, lo), self.r.a.rank(root, hi)] == [ba, bb]
                and s[1] > 0 and left[10] == '(' and right[11] == ')' and not empty
                and s[3] == inside[3] == 0 and s[4] >= 0 and inside[4] >= 0
                and s[5] == height and int(s[2] == s[1]) == value, 'saved response proof')


def verify_geometry(reader, value, guard=lambda: None):
    view, width = value['view'], value['width_bits']
    root = reader.ids[reader.views[view]['content']]
    bits = reader.a.sums[root][1]
    require(len(value['pieces']) == (bits+width-1)//width == len(value['handles']), 'physical piece coverage')
    previous = 0
    for i, (p, h) in enumerate(zip(value['pieces'], value['handles'])):
        if i % 128 == 0:
            q = Queries(reader, guard)
        lo, hi = i*width, min((i+1)*width, bits)
        stop = bit_boundary(reader, view, hi)
        bank.equal(dict(position=i, bits=hi-lo, bit_start=lo, bit_stop=hi,
            certificate=q.certificate(view, previous, stop)), p)
        bank.equal(q.handle(view, previous, stop), h)
        previous = stop
        guard()
    require(previous == reader.a.sums[root][0], 'structural endpoint coverage')


def words_oracle(events, tokens, classes, flags, keys, cuts=()):
    rows = []
    for k in (1, 2, 3, 4):
        counts = defaultdict(lambda: [0]*6)
        for i in range(k, len(tokens)):
            ix = range(i-k, i+1)
            kind = (2 if any(classes[j] == 2 for j in ix) else 0 if all(classes[j] == 0 for j in ix)
                    and len({int(events[j, 0]-keys[j, 0]) for j in ix}) == 1 else 1)
            cc = counts[tuple(tokens[i-k:i+1])]
            cc[kind] += 1
            if kind == 1:
                cc[3] += any(int(flags[j]) & 1 for j in ix)
                cc[4] += any(int(flags[j]) & 2 for j in ix)
                cc[5] += any(int(events[i-k, 0]) < c < int(events[i, 1]) for c in cuts)
        for word, cc in sorted(counts.items()):
            rows.append(dict(order=k, word=list(word), C=cc[0], A=cc[1], U=cc[2], total=sum(cc[:3]),
                A_has_collapse=cc[3], A_has_literal=cc[4], A_crosses_construction_frame=cc[5]))
    return rows


def verify_panel(reader, response, value, binding, folder, guard=lambda: None):
    arrays = np.load(folder/'bound.npz', allow_pickle=False)
    es, tokens, expected_words = [], [], []
    for track, (depth, view) in enumerate(zip((23, 24), value['views'])):
        e, meta, _ = native.read_events(dict(source=value['source_run'], parent_identity=value['parent_identity']), binding, depth)
        root = reader.ids[reader.views[view]['content']]
        require((meta['source_chars'], meta['source_bits']) == tuple(reader.a.sums[root][:2]), 'native content length binding')
        classes = np.empty(len(e), np.uint8)
        flags = np.empty(len(e), np.uint8)
        keys = np.full((len(e), 6), -1, np.int64)
        source_info = reader.views[value['views'][0]]['data']
        for i, event in enumerate(e):
            if i % 512 == 0:
                q = Queries(reader, guard)
            lo, hi = map(int, event[:2])
            c = q.certificate(view, lo, hi)
            response.event(view, event)
            classes[i] = ('C', 'A', 'U').index(c['physical_class'])
            flags[i] = sum(1 << j for j, name in enumerate(('collapse', 'literal', 'unknown')) if name in c['flags'])
            if c['affine'] and c['affine'][0] == source_info[0]:
                a, b = c['affine'][1]-source_info[1], c['affine'][2]-source_info[1]
                src = reader.ids[reader.views[value['views'][0]]['content']]
                keys[i] = a, b, reader.a.rank(src, a), reader.a.rank(src, b), int(event[4]), int(event[5])
            guard()
        for name, expected in (('classes', classes), ('flags', flags), ('counterpart_keys', keys)):
            require(np.array_equal(expected, arrays[f'{track}-{name}']), 'event attribute ledger '+name)
        ts = native.symbols(e, binding['panel']['ell'])
        expected_words.append(words_oracle(e, ts, classes, flags, keys,
            value['construction_frame_cuts'] if track else ()))
        es.append(e); tokens.append(ts)
    source_words = {(r['order'], tuple(r['word'])) for r in expected_words[0]}
    for r in expected_words[1]:
        r['source_word_present'] = (r['order'], tuple(r['word'])) in source_words
    bank.equal(expected_words, read(folder/'words.json'))
    source_keys = {tuple(map(int, e[:6])): i for i, e in enumerate(es[0])}
    expected_matches, expected_status = [], []
    for kind, key in zip(arrays['1-classes'], arrays['1-counterpart_keys']):
        match = source_keys.get(tuple(map(int, key)), -1) if kind == 0 else -1
        expected_matches.append(match)
        expected_status.append(1 if kind == 1 else 2 if kind == 2 else 0 if match >= 0 else 3)
    require(np.array_equal(expected_matches, arrays['matches']) and np.array_equal(expected_status, arrays['match_status']),
            'selected counterpart ledger')
    source_symbols = set(tokens[0])
    require(np.array_equal([x in source_symbols for x in tokens[1]], arrays['target_symbol_present_in_source']),
            'symbol identity axis')
    arrays.close()
    return sum(map(len, es))


def verify_families(prepared, handles):
    expressions, ids, lookup = [], [], {}
    for h in handles:
        string = json.dumps(h, sort_keys=True, separators=(',', ':'))
        if string not in lookup:
            lookup[string] = len(expressions); expressions.append(h)
        ids.append(lookup[string])
    bank.equal(expressions, prepared['expressions']); bank.equal(ids, prepared['family_ids'])


def verify_prepared_cell(value, cell, prep, guard=lambda: None):
    key = f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'
    prepared = read(prep/'cells'/key/'prepared.json')
    width = 4*(1 << cell['high'])
    geo = [read(prep/'geometry'/f'v{v}-w{width}'/'geometry.json') for v in value['views']]
    events, descriptions, matches = [[], []], [[], []], []
    bindings = {b['key']: b for b in value['bindings']}
    panels = []
    for f in (cell['low'], cell['high']):
        panel = f'e{f}-p{cell["phase_quarters"]}-{cell["ownership"]}-h{cell["horizon"]:02}'
        panels.append(panel)
        for track, depth in enumerate((23, 24)):
            e, meta, _ = native.read_events(dict(source=value['source_run'], parent_identity=value['parent_identity']), bindings[panel], depth)
            ts = native.symbols(e, 1 << f)
            events[track].append(e)
            d = native.descriptions(e, ts, width, meta['source_bits'])
            # Independently retain the crossing-event side barriers as well.
            blocked = [set(), set()]
            for row in e:
                a, b = int(row[2]//width), int((row[3]-1)//width)
                if a != b:
                    blocked[0].update(range(a+1, b+1)); blocked[1].update(range(a, b))
            d['blocked'] = blocked
            members = defaultdict(list)
            for j, label in enumerate(d['assignment']):
                if label >= 0:
                    members[int(label)].append(j)
            d['members'] = members
            descriptions[track].append(d)
        with np.load(prep/'panels'/panel/'bound.npz', allow_pickle=False) as a:
            matches.append(a['matches'])
    pieces = []
    for track in (0, 1):
        for p in geo[track]['pieces']:
            i = p['position']
            pieces.append(dict(p, track=track, barrier_before=i == 0,
                low=dict(head=descriptions[track][0]['heads'][i].tolist(), tail=descriptions[track][0]['tails'][i].tolist()),
                high=dict(head=descriptions[track][1]['heads'][i].tolist(), tail=descriptions[track][1]['tails'][i].tolist())))
    bank.equal(pieces, prepared['pieces'])
    verify_families(prepared, [h for g in geo for h in g['handles']])
    import hashlib
    seed = int.from_bytes(hashlib.sha256(f'B6g-bundle-v1/{key}/1'.encode()).digest()[:16], 'little')
    bank.equal(component_maps(pieces, seed), prepared['bundle'])
    nsource = len(geo[0]['pieces'])
    source_index = {tuple(p['certificate']['affine']): i for i, p in enumerate(pieces[:nsource]) if p['certificate']['affine']}
    cp = []
    for j, p in enumerate(pieces[nsource:]):
        a = p['certificate']['affine']
        i = source_index.get(tuple(a), -1) if a else -1
        if i >= 0:
            for scale in (0, 1):
                s, t = descriptions[0][scale], descriptions[1][scale]
                ss, tt = s['members'][i], t['members'][j]
                if (not np.array_equal(matches[scale][tt], ss)
                        or any((i in s['blocked'][side]) != (j in t['blocked'][side]) for side in (0, 1))):
                    i = -1; break
        cp.append(i)
    bank.equal(cp, prepared['target_piece_counterparts'])
    require(prepared['source_piece_count'] == nsource and prepared['cell'] == cell, 'prepared cell/track domain')
    models = {}
    for view, panel in zip(('low', 'high'), panels):
        for m in ('F3', 'F4'):
            for budget in (65536, 262144):
                record = value['model_records'][panel][f'{m}-{budget}']
                path = prep/'panels'/panel/f'{m}-{budget}.json'
                require(sha(path) == record['sha256'], 'frozen model bytes')
                models[f'{view}-{m}-{budget}'] = read(path)
    guard()
    return prepared, models


def verify_qualifiers(prepared, models, result):
    pieces = prepared['pieces']
    edges = []
    for track in (0, 1):
        ids = [i for i, p in enumerate(pieces) if p['track'] == track]
        for a, b in zip(ids, ids[1:]):
            if not pieces[b]['barrier_before']:
                kk = {pieces[z]['certificate']['physical_class'] for z in (a, b)}
                edges.append((track, a, b, 'U' if 'U' in kk else 'C' if kk == {'C'} else 'A'))
    components = {p: i for i, g in enumerate(prepared['bundle']['components']) for p in g}
    maps = prepared['bundle']['maps']
    unique = sorted({tuple(m) for m in maps})
    identity_edges = {(a, b) for _, a, b, _ in edges}
    bank.equal([sum((m[a], m[b]) not in identity_edges for _, a, b, _ in edges) for m in unique],
               result['changed_boundaries'])
    require(result['unique_maps'] == len(unique) and result['declared_maps'] == len(maps), 'finite map counts')
    expected = []
    by_dimensions = defaultdict(list)
    for r in result['rows']:
        by_dimensions[r['view'], r['model'], r['budget'], r['track'], r['domain'], r['weighting']].append(r)
    for name in models:
        view, model, budget = name.split('-'); budget = int(budget)
        for track in (0, 1):
            for domain in ('all', 'C', 'A', 'U'):
                selected = [(a, b, d) for t, a, b, d in edges if t == track and (domain == 'all' or domain == d)]
                eligible = [(a, b) for a, b, _ in selected if pieces[a][view]['tail'][0] >= 0 and pieces[b][view]['head'][0] >= 0]
                units = len({components[z] for pair in eligible for z in pair})
                distinct = len({tuple((m[a], m[b]) for a, b in eligible) for m in maps})
                unknown = any(d == 'U' for _, _, d in selected)
                reasons = [label for label, condition in (
                    ('no-scored-edges', not eligible), ('fewer-than-32-ancestor-bundles', units < 32),
                    ('fewer-than-16-domain-maps', distinct < 16), ('unknown-provenance', unknown)) if condition]
                for weighting in ('visits', 'closed-ancestor-edge-family'):
                    rr = by_dimensions[view, model, budget, track, domain, weighting]
                    rr.sort(key=lambda r: r['replica'])
                    require(len(rr) == 128, 'score replica domain')
                    require(all(r['contributing_bundles'] == units and r['distinct_domain_maps'] == distinct for r in rr),
                            'score support metadata')
                    for channel in ('C', 'K'):
                        ref = [r[channel] for r in rr[1:] if r[channel] is not None]
                        flat = not ref or max(ref)-min(ref) <= 1e-12
                        status = ('unresolved-provenance' if unknown else 'missing' if not eligible else
                                  'inconclusive-immobile' if distinct == 1 else 'inconclusive-flat' if flat else
                                  'limited-descriptive-reference' if reasons else 'finite-descriptive-reference-only')
                        expected.append(dict(view=view, model=model, budget=budget, track=track, domain=domain,
                            weighting=weighting, channel=channel, observed=rr[0][channel],
                            reference_range=[min(ref), max(ref)] if ref else None,
                            reference_mean=math.fsum(ref)/len(ref) if ref else None,
                            distinct_scores=len({round(x, 11) for x in ref}), flat=flat, immobile=distinct == 1,
                            limited=bool(reasons), limitation_reasons=reasons, status=status,
                            contributing_bundles=units, distinct_domain_maps=distinct, scored_edges=len(eligible)))
    bank.equal(expected, result['diagnostics'])
    nsource = prepared['source_piece_count']
    cp = {nsource+j: c for j, c in enumerate(prepared['target_piece_counterparts']) if c >= 0}
    source_edges = {(a, b) for t, a, b, _ in edges if t == 0}
    candidate = [(a, b) for t, a, b, _ in edges if t == 1 and (cp.get(a, -1), cp.get(b, -1)) in source_edges]
    paired = []
    for name, state in models.items():
        view, model, budget = name.split('-'); budget = int(budget)
        chosen = [(a, b) for a, b in candidate if pieces[a][view]['tail'][0] >= 0 and pieces[b][view]['head'][0] >= 0
                  and all(cp.get(m[a], -1) == m[cp[a]] and cp.get(m[b], -1) == m[cp[b]] for m in unique)]
        family = [(prepared['family_ids'][a], prepared['family_ids'][b]) for a, b in chosen]
        counts = Counter(family)
        score = edge_function(state)
        diffs = {}
        for m in unique:
            dd = []
            for a, b in chosen:
                ta, tb = m[a], m[b]
                sa, sb = cp[ta], cp[tb]
                x = score(tuple(pieces[ta][view]['tail']), tuple(pieces[tb][view]['head']))
                y = score(tuple(pieces[sa][view]['tail']), tuple(pieces[sb][view]['head']))
                require(x is not None and y is not None, 'paired boundary availability')
                dd.append((x[0]-y[0], x[1]-y[1]))
            require(all(abs(z) <= 1e-11 for d in dd for z in d), 'exact-copy score invariant')
            diffs[m] = dd
        for weighting in ('visits', 'closed-ancestor-edge-family'):
            ww = [1. if weighting == 'visits' else 1./counts[f] for f in family]
            mass = math.fsum(ww)
            deltas = [[math.fsum(w*d[j] for w, d in zip(ww, diffs[tuple(m)]))/mass for j in (0, 1)]
                      if mass else [None, None] for m in maps]
            paired.append(dict(view=view, model=model, budget=budget, weighting=weighting,
                paired_edges=len(chosen), censored_edges=len(candidate)-len(chosen), reference_and_identity_deltas=deltas,
                status='exact-copy-zero-under-all-maps' if chosen else 'no-operational-counterpart',
                transformed_domain_status='no-operational-counterpart'))
    bank.equal(paired, result['paired'])
    require(result['descriptive_only'] is True, 'interpretation scope')


def expected_cells():
    scales = tuple(range(20, 37, 2))
    pairs = sorted(set(zip(scales, scales[1:])) | {(24, f) for f in scales if f > 24})
    return [dict(horizon=h, phase_quarters=p, ownership=o, low=g, high=f)
            for h in (16, 32) for p in range(4) for o in ('left', 'right') for g, f in pairs]


def verify_run(run, expected):
    """Full separate replay. Reports/checkpoints live OUTSIDE the immutable run."""
    import csv
    import gc
    import sys
    run = Path(run).resolve()
    require(expected is not None, 'explicit manifest identity required')
    def member(root, name, h, cap=512 << 20):
        root = Path(root).resolve()
        path = (root/name).resolve()
        require(root in path.parents and path.is_file() and path.stat().st_size <= cap and sha(path) == h, 'member '+name)
        return path
    def inventory(root, h):
        m = read(member(root, 'manifest.json', h, 8 << 20))
        for name, hh in m['artifacts'].items():
            member(root, name, hh)
        return m
    manifest = inventory(run, expected)
    value = read(run/'identity.json')
    repo = Path(__file__).resolve().parents[2]
    require(bool(value['code']) and all(sha(repo/k) == h for k, h in value['code'].items()), 'verification code identity changed')
    require(manifest['identity_sha256'] == digest(value), 'run identity binding')
    cells = expected_cells()
    bank.equal(cells, value['cells'])
    bank.equal(sorted({4*(1 << c['high']) for c in cells}), value['widths'])
    require(value['stage'] in ('prepare', 'analyse') and value['snapshot_payload_reads'] == 0, 'execution domain')
    prep = Path(value['prepared_run']) if value['stage'] == 'analyse' else run
    if prep != run:
        pm = inventory(prep, value['prepared_manifest_sha256'])
        pi = read(prep/'identity.json')
        require(pi['code'] == value['code'] and pm['identity_sha256'] == digest(pi), 'prepared identity')
    work, report = run.with_name(run.name+'_verification'), run.with_name(run.name+'_review.json')
    work.mkdir(parents=True, exist_ok=True)
    check_identity = dict(manifest_sha256=expected, code=value['code'], prepared_manifest_sha256=value['prepared_manifest_sha256'])
    if (work/'identity.json').exists():
        bank.equal(check_identity, read(work/'identity.json'))
    else:
        atomic(work/'identity.json', check_identity)
    def active_time():
        if sys.platform != 'win32':
            return time.monotonic()
        import ctypes
        ticks = ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
            raise ctypes.WinError()
        return ticks.value/10_000_000
    class VerifyBudget(Budget):
        @property
        def elapsed(self):
            return self.previous+active_time()-self.active_start
        def sample(self):
            rss = super().sample()
            now = time.monotonic()
            if now-self.saved > 10:
                atomic(work/'clock.json', dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
                self.saved = now
            return rss
    previous = read(work/'clock.json')['active_seconds'] if (work/'clock.json').exists() else 0.
    clock = VerifyBudget(work, previous=previous, seconds=86400, rss_limit=4 << 30)
    clock.active_start, clock.saved = active_time(), 0.
    next_sample = [0.]
    phase = ['compressed arena', 0, 1]
    def guard():
        now = time.monotonic()
        if now-next_sample[0] >= .25:
            clock.sample()
            clock.show(phase[0], phase[1], phase[2], 1, clock.started)
            next_sample[0] = now
    def done(name, result):
        path = work/(name+'.json')
        atomic(path, dict(identity_sha256=digest(check_identity), result=result))
        return result
    def prior(name):
        path = work/(name+'.json')
        if not path.exists(): return None
        old = read(path)
        require(old['identity_sha256'] == digest(check_identity), 'verification checkpoint')
        return old['result']
    with lock(work):
        pm = read(Path(value['provenance_run'])/'manifest.json')
        require(sha(Path(value['provenance_run'])/'manifest.json') == value['provenance_manifest_sha256'], 'provenance identity')
        arena_path = member(value['provenance_run'], 'arena.json', value['arena_sha256'])
        reader = codec.Reader(arena_path.read_bytes(), guard)
        responses = Responses(reader, guard)
        geometry_checks = []
        phase[:] = ['independent geometry', 0, len(value['widths'])*2]
        for width in value['widths']:
            for view in value['views']:
                name = f'geometry-v{view}-w{width}'
                result = prior(name)
                if result is None:
                    data = read(prep/'geometry'/f'v{view}-w{width}'/'geometry.json')
                    verify_geometry(reader, data, guard)
                    result = done(name, dict(pieces=len(data['pieces'])))
                geometry_checks.append(result); phase[1] += 1
                guard()
        panel_checks = []
        phase[:] = ['independent response/word ledgers', 0, len(value['bindings'])]
        for b in value['bindings']:
            name = 'panel-'+b['key']
            result = prior(name)
            if result is None:
                count = verify_panel(reader, responses, value, b, prep/'panels'/b['key'], guard)
                result = done(name, dict(response_rows=count))
            panel_checks.append(result); phase[1] += 1
            guard()
        del reader, responses
        gc.collect()
        cell_checks = []
        phase[:] = ['independent descriptors / probabilities', 0, len(cells)]
        for c in cells:
            key = f'h{c["horizon"]}-p{c["phase_quarters"]}-{c["ownership"]}-f{c["low"]}-{c["high"]}'
            name = 'cell-'+key
            result = prior(name)
            if result is None:
                prepared, models = verify_prepared_cell(value, c, prep, guard)
                count = 0
                if value['stage'] == 'analyse':
                    rr = read(run/'cells'/key/'analysis.json')
                    count = verify_scores(prepared, models, rr, guard)
                    verify_qualifiers(prepared, models, rr)
                result = done(name, dict(score_rows=count))
            cell_checks.append(result); phase[1] += 1
            guard()
        total = sum(c['score_rows'] for c in cell_checks)
        require(read(run/'summary.json')['score_rows'] == total, 'whole-run row count')
        if value['stage'] == 'analyse':
            with (run/'all_scores.csv').open(newline='', encoding='utf-8') as stream:
                rows = csv.DictReader(stream)
                for c in cells:
                    key = f'h{c["horizon"]}-p{c["phase_quarters"]}-{c["ownership"]}-f{c["low"]}-{c["high"]}'
                    for row in read(run/'cells'/key/'analysis.json')['rows']:
                        actual = next(rows, None)
                        require(actual == {k: '' if v is None else str(v) for k, v in dict(cell=key, **row).items()}, 'complete CSV flattening')
                require(next(rows, None) is None, 'extra CSV rows')
        result = dict(status='verified', manifest_sha256=expected, stage=value['stage'], cells=len(cells), score_rows=total,
            response_rows=sum(r['response_rows'] for r in panel_checks), geometry_checks=geometry_checks,
            code=value['code'], snapshot_payload_reads=0, descriptive_only=True,
            checks='compressed complete parents; saved responses; words; rigid maps; both weights; probabilities; paired invariants')
        if report.exists():
            bank.equal(result, read(report))
        else:
            atomic(report, result)
        atomic(work/'progress.json', dict(status='completed', completed=len(cells), total=len(cells), workers=0,
            active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
    print(f'Independent review: verified; {len(cells)} cells; {total} score rows\nReport: {report}\n'
          'STOP: descriptive results; no next stage starts automatically.', flush=True)
    return 0
