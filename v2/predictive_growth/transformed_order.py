"""B6g bounded ancestry queries and rigid, alias-coupled descriptor references.

No files, generator, raw snapshot reader, or HSI fitting. Full parent expressions
stay in the input arena; hulls are conservative coupling constraints, not mass.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import random

import numpy as np

from . import operation_state as op
from . import operation_state_graph as graph
from . import lineage_reorganisation as order
from .ordered_provenance import CapabilityLimit, rank


SCHEMA = 'hsi-b6g-bundle-v1'
REPLICAS = 127
FLAGS = ('collapse', 'literal', 'unknown')


@dataclass(frozen=True)
class Span:
    chars: int = 0
    affine: tuple | None = None
    flags: tuple = ()
    hulls: tuple = ()
    operations: tuple = ()


def joined(parts):
    parts = [p for p in parts if p.chars]
    if not parts:
        return Span()
    affine = parts[0].affine
    hulls, flags, operations = {}, set(), set()
    for i, p in enumerate(parts):
        flags.update(p.flags)
        operations.update(p.operations)
        if i:
            b = p.affine
            affine = ((affine[0], affine[1], b[2]) if affine and b
                      and affine[0] == b[0] and affine[2] == b[1] else None)
        for origin, lo, hi in p.hulls:
            old = hulls.get(origin, (lo, hi))
            hulls[origin] = min(lo, old[0]), max(hi, old[1])
    return Span(sum(p.chars for p in parts), affine, tuple(sorted(flags)),
                tuple((o, *hulls[o]) for o in sorted(hulls)), tuple(sorted(operations)))


def description(span):
    kind = 'U' if 'unknown' in span.flags else 'C' if span.affine else 'A'
    return dict(chars=span.chars, physical_class=kind, affine=span.affine,
                flags=span.flags, ancestor_hulls=span.hulls, operations=span.operations)


class Queries:
    def __init__(self, arena, guard=lambda: None, limit=1_000_000):
        self.p, self.guard, self.limit = arena, guard, limit
        self.memo, self.states = {}, 0

    def account(self):
        self.states += 1
        if self.states > self.limit:
            raise CapabilityLimit('B6g-query-state-ceiling; no truncated ancestry')
        self.guard()

    def view(self, v, lo, hi):
        key = ('v', v, lo, hi)
        if key in self.memo:
            return self.memo[key]
        self.account()
        p, n = self.p, self.p.views[v]
        if not 0 <= lo <= hi <= p.size(v):
            raise ValueError('B6g query outside physical support')
        if lo == hi:
            out = Span()
        elif n.kind == 'source':
            a, b = n.data[1]+lo, n.data[1]+hi
            out = Span(hi-lo, (n.data[0], a, b), (), ((n.data[0], a, b),))
        elif n.kind in ('literal', 'unknown'):
            flags = (n.kind,)
            # Same roles are conservatively aliased, including different views.
            hull = ((f'literal/{n.data[0]}', 0, p.size(v)),) if n.kind == 'literal' else ()
            out = Span(hi-lo, None, flags, hull)
        elif n.kind in ('slice', 'trim'):
            out = self.view(n.parents[0], n.data[0]+lo, n.data[0]+hi)
        elif n.kind == 'concat':
            a, b = n.parents
            cut = p.size(a)
            out = joined([self.view(a, lo, min(hi, cut))] if hi <= cut else
                         [self.view(b, max(0, lo-cut), hi-cut)] if lo >= cut else
                         [self.view(a, lo, cut), self.view(b, 0, hi-cut)])
        elif n.kind == 'pass':
            out = self.template(n.parents[0], n.data[1], lo, hi, 0, n.data[0])
        elif n.kind == 'hybrid':
            parts = []
            for pos, _, _, a, _, drop, tid, begin, end in n.data[4]:
                left, right = max(lo, begin), min(hi, end)
                if left < right:
                    parts.append(self.template(n.parents[0], tid,
                                 drop+left-begin, drop+right-begin, a, f'{n.data[0]}/b{pos}/c{a-pos}'))
            out = joined(parts)
        else:
            raise ValueError('B6g unsupported view kind: '+n.kind)
        if out.chars != hi-lo:
            raise ValueError('B6g ancestry omitted output characters')
        self.memo[key] = out
        return out

    def template(self, parent, tid, lo, hi, shift, operation):
        key = ('t', parent, tid, lo, hi, shift, operation)
        if key in self.memo:
            return self.memo[key]
        self.account()
        t = self.p.templates[tid]
        if not 0 <= lo <= hi <= self.p.g.summaries[t.output].chars:
            raise ValueError('B6g template output bounds')
        out, cursor = [], 0
        for part in t.parts:
            kind = part[0]
            length = part[3]-part[2] if kind == 'child' else part[2]-part[1] if kind == 'copy' else 1
            a, b = max(lo, cursor), min(hi, cursor+length)
            if a < b:
                if kind == 'child':
                    out.append(self.template(parent, part[1], part[2]+a-cursor,
                                             part[2]+b-cursor, shift+part[4], operation))
                elif kind == 'copy':
                    out.append(self.view(parent, shift+part[1]+a-cursor, shift+part[1]+b-cursor))
                else:
                    # ALL parents contribute, including nested collapsed parents.
                    parents = self.view(parent, shift+part[2], shift+part[3])
                    out.append(Span(1, None, tuple(sorted(set(parents.flags)|{'collapse'})), parents.hulls,
                                    tuple(sorted(set(parents.operations)|{operation}))))
            cursor += length
        result = joined(out)
        if result.chars != hi-lo:
            raise ValueError('B6g incomplete template coverage')
        self.memo[key] = result
        return result

    def certificate(self, v, lo, hi):
        out = description(self.view(v, lo, hi))
        content = self.p.views[v].content
        return dict(out, expression=dict(view=v, query_chars=[lo, hi],
                    query_bits=[rank(self.p.g, content, x) for x in (lo, hi)],
                    semantics='complete-ordered-parent-DAG'))


def certify_event(p, view, event):
    """Check P rank/value separately from construction ancestry (no expansion)."""
    a, b, ba, bb, height, value = map(int, event[:6])
    g, root = p.g, p.views[view].content
    if not 0 <= a < b <= p.size(view) or height < 1 or value not in (0, 1):
        raise ValueError('B6g operational event domain')

    @lru_cache(maxsize=None)
    def fragment(node, lo, hi):
        tag, data = g.nodes[node]
        if lo == hi:
            return op.Summary(), False
        if tag == graph.CONCAT:
            left, right = data
            cut = g.summaries[left].chars
            if hi <= cut:
                return fragment(left, lo, hi)
            if lo >= cut:
                return fragment(right, lo-cut, hi-cut)
            x, ex = fragment(left, lo, cut)
            y, ey = fragment(right, 0, hi-cut)
            empty = ex or ey or (x.tail == y.head == 0 and x.last == '(' and y.first == ')')
            return op.join(x, y), empty
        if tag == graph.RUN:
            return op.run_summary(hi-lo, hi-lo if data[1] else 0), False
        if tag in (graph.OPEN, graph.CLOSE) and (lo, hi) == (0, 1):
            return g.summaries[node], False
        raise ValueError('B6g event contains opaque/invalid content')

    s, empty = fragment(root, a, b)
    interior, _ = fragment(root, a+1, b-1) if b-a >= 2 else (op.Summary(), False)
    ends = [fragment(root, x, x+1)[0] for x in (a, b-1)]
    if ([rank(g, root, x) for x in (a, b)] != [ba, bb] or not s.bits
            or ends[0].first != '(' or ends[1].last != ')' or empty
            or interior.delta or interior.low < 0 or s.delta or s.low < 0
            or s.high != height or int(s.ones == s.bits) != value):
        raise ValueError('B6g saved response rank/value/support differs')
    return dict(status='certified-operational-response', rank=height, value=value, bits=s.bits)


def word_partition(tokens, certificates, k, segments=None, physical_starts=None):
    if len(tokens) != len(certificates) or k < 1:
        raise ValueError('B6g word domain differs')
    segments = [0]*len(tokens) if segments is None else segments
    if len(segments) != len(tokens):
        raise ValueError('B6g segment length differs')
    if physical_starts is None:
        if len({c['expression']['view'] for c in certificates}) > 1:
            raise ValueError('B6g different views need explicit physical coordinates')
        physical_starts = [c['expression']['query_chars'][0] for c in certificates]
    if len(physical_starts) != len(tokens):
        raise ValueError('B6g physical coordinate count differs')
    counts, rows = dict(C=0, A=0, U=0), []
    for i in range(k, len(tokens)):
        ix = range(i-k, i+1)
        if segments[i] < 0 or any(segments[j] != segments[i] for j in ix):
            continue
        cs = [certificates[j] for j in ix]
        shifts = {(certificates[j]['affine'][0], int(physical_starts[j])-certificates[j]['affine'][1])
                  for j in ix if certificates[j]['affine']}
        kind = ('U' if any(c['physical_class'] == 'U' for c in cs) else
                'C' if all(c['physical_class'] == 'C' for c in cs) and len(shifts) == 1 else 'A')
        counts[kind] += 1
        rows.append(dict(position=i, word=list(map(int, tokens[i-k:i+1])), physical_class=kind))
    return dict(counts=counts, rows=rows, total=len(rows))


def bundles(pieces):
    """Sweep interval hulls; no quadratic parent/alias-pair materialization."""
    n, parent = len(pieces), list(range(len(pieces)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    origins = defaultdict(list)
    for i, piece in enumerate(pieces):
        for origin, lo, hi in piece['certificate']['ancestor_hulls']:
            if not lo < hi:
                raise ValueError('B6g empty ancestor hull')
            origins[origin].append((lo, hi, i))
    for intervals in origins.values():
        end, representative = -1, None
        for lo, hi, i in sorted(intervals):
            if lo < end:
                union(representative, i)
                end = max(end, hi)
            else:
                end, representative = hi, i
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    result = sorted(groups.values(), key=lambda g: g[0])
    return result


def signatures(pieces, components):
    def attributes(p):
        c = p['certificate']
        return (p['bits'], c['chars'], c['physical_class'], tuple(c['flags']), tuple(c['operations']),
                p['barrier_before'], tuple(tuple(sum(x >= 0 for x in p[v][s])
                  for s in ('head', 'tail')) for v in ('low', 'high')))
    out = []
    for serial, group in enumerate(components):
        tracks = defaultdict(list)
        for i in group:
            tracks[pieces[i]['track']].append(i)
        signature = []
        for track, ids in sorted(tracks.items()):
            ids.sort(key=lambda i: pieces[i]['position'])
            start = pieces[ids[0]]['position']
            signature.append((track, tuple((pieces[i]['position']-start, attributes(pieces[i])) for i in ids)))
        if any(pieces[i]['certificate']['physical_class'] == 'U' for i in group):
            signature.append(('pinned-unknown', serial))
        out.append(tuple(signature))
    return out


def bundle_maps(pieces, seed, replicas=REPLICAS):
    components = bundles(pieces)
    classes = defaultdict(list)
    for i, sig in enumerate(signatures(pieces, components)):
        classes[sig].append(i)
    groups = list(classes.values())
    rng = random.Random(seed)
    maps = [list(range(len(pieces)))]
    for _ in range(replicas):
        mapping = list(range(len(pieces)))
        for group in groups:
            targets = group.copy()
            rng.shuffle(targets)
            for a, b in zip(group, targets):
                # Same signatures imply identical per-track slot shapes.
                key = lambda i: (pieces[i]['track'], pieces[i]['position'])
                for src, dst in zip(sorted(components[a], key=key), sorted(components[b], key=key)):
                    mapping[src] = dst
        maps.append(mapping)
    return dict(components=components, exchange_classes=groups, maps=maps,
                mobile_pieces=sum(len(components[c]) for group in groups if len(group) > 1 for c in group),
                distinct_maps=len({tuple(m) for m in maps}))


def edge_records(pieces):
    tracks = defaultdict(list)
    for i, p in enumerate(pieces):
        tracks[p['track']].append(i)
    result = []
    for track, ids in sorted(tracks.items()):
        ids.sort(key=lambda i: pieces[i]['position'])
        if [pieces[i]['position'] for i in ids] != list(range(len(ids))):
            raise ValueError('B6g physical piece positions must be complete')
        for a, b in zip(ids, ids[1:]):
            if pieces[b]['barrier_before']:
                continue
            kinds = [pieces[i]['certificate']['physical_class'] for i in (a, b)]
            domain = 'U' if 'U' in kinds else 'C' if kinds == ['C', 'C'] else 'A'
            result.append(dict(track=track, left=a, right=b, domain=domain))
    return result


def score(pieces, maps, state):
    for piece in pieces:
        for scale in ('low', 'high'):
            for key in ('head', 'tail'):
                symbols = piece[scale][key]
                if len(symbols) != 4 or any(type(z) is not int or not -1 <= z < 72 for z in symbols):
                    raise ValueError('B6g descriptor outside frozen alphabet')
                if -1 in symbols and any(z >= 0 for z in symbols[symbols.index(-1):]):
                    raise ValueError('B6g descriptor reconnects across missing symbols')
    for mapping in maps:
        if sorted(mapping) != list(range(len(pieces))) or any(pieces[i]['track'] != pieces[j]['track'] for i, j in enumerate(mapping)):
            raise ValueError('B6g map is not a within-track bijection')
    edges = edge_records(pieces)
    result = []
    predictor = order.compiled_predictor(state)
    tracks = sorted({p['track'] for p in pieces})
    for scale in ('low', 'high'):
        heads = np.asarray([p[scale]['head'] for p in pieces], np.int16).reshape(-1, 4)
        tails = np.asarray([p[scale]['tail'] for p in pieces], np.int16).reshape(-1, 4)
        for replica, mapping in enumerate(maps):
            pairs = np.asarray([[mapping[e['left']], mapping[e['right']]] for e in edges], np.int64).reshape(-1, 2)
            values = order._edge_scores(heads, tails, pairs, *predictor)
            for track in tracks:
                for domain in ('all', 'C', 'A', 'U'):
                    selected = [i for i, e in enumerate(edges) if e['track'] == track
                                and (domain == 'all' or e['domain'] == domain)]
                    valid = [i for i in selected if values[i, 2] > 0]
                    means = values[valid, :2]/values[valid, 2:3] if valid else None
                    result.append(dict(scale=scale, track=track, domain=domain, replica=replica,
                        edges=len(selected), scored_edges=len(valid),
                        prefix_visits=int(values[valid, 2].sum()), active=int(values[valid, 3].sum()),
                        C=float(means[:, 0].mean()) if valid else None,
                        K=float(means[:, 1].mean()) if valid else None))
    return result


def diagnostics(pieces, bundle, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scale'], row['track'], row['domain']].append(row)
    out = []
    edges = edge_records(pieces)
    identity = {(e['left'], e['right']) for e in edges}
    changed = [sum((m[e['left']], m[e['right']]) not in identity for e in edges) for m in bundle['maps']]
    component = {p: c for c, ids in enumerate(bundle['components']) for p in ids}
    for (scale, track, domain), rr in sorted(groups.items()):
        rr.sort(key=lambda r: r['replica'])
        selected = [e for e in edges if e['track'] == track and (domain == 'all' or e['domain'] == domain)]
        eligible = [(e['left'], e['right']) for e in selected
                    if pieces[e['left']][scale]['tail'][0] >= 0 and pieces[e['right']][scale]['head'][0] >= 0]
        eligible_set = set(eligible)
        support = {component[p] for edge in eligible for p in edge}
        maps = {tuple((m[a], m[b]) for a, b in eligible) for m in bundle['maps']}
        unknown = sum(e['domain'] == 'U' for e in selected)
        reasons = []
        if not eligible:
            reasons.append('no-scored-edges')
        if len(support) < 32:
            reasons.append('fewer-than-32-ancestor-bundles')
        if len(maps) < 16:
            reasons.append('fewer-than-16-domain-maps')
        if unknown:
            reasons.append('unknown-provenance')
        for m in bundle['maps']:
            if any((pieces[m[e['left']]][scale]['tail'][0] >= 0 and pieces[m[e['right']]][scale]['head'][0] >= 0)
                   != ((e['left'], e['right']) in eligible_set) for e in selected):
                raise ValueError('B6g reference changed scored support')
        if any(r['scored_edges'] != len(eligible) for r in rr):
            raise ValueError('B6g score/support ledger differs')
        for channel in ('C', 'K'):
            values = [r[channel] for r in rr[1:] if r[channel] is not None]
            distinct = len({round(v, 11) for v in values})
            flat = not values or max(values)-min(values) <= 1e-12
            status = ('unresolved-provenance' if unknown else 'missing' if not eligible else
                      'inconclusive-immobile' if len(maps) == 1 else 'inconclusive-flat' if flat else
                      'limited-descriptive-reference' if reasons else 'finite-descriptive-reference-only')
            out.append(dict(scale=scale, track=track, domain=domain, channel=channel,
                observed=rr[0][channel], reference_range=[min(values), max(values)] if values else None,
                distinct_scores=distinct, immobile=len(maps) == 1, flat=flat,
                contributing_bundles=len(support), distinct_domain_maps=len(maps),
                scored_edges=len(eligible), unknown_edges=unknown,
                limited=bool(reasons), limitation_reasons=reasons, status=status))
    return dict(diagnostics_revision=2, rows=out, distinct_maps=bundle['distinct_maps'], mobile_pieces=bundle['mobile_pieces'],
                components=len(bundle['components']), changed_boundaries=changed)


def seed_for(name, seed):
    return int.from_bytes(hashlib.sha256(f'B6g-bundle-v1/{name}/{seed}'.encode()).digest()[:16], 'little')
