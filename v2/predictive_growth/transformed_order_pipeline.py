"""B6g saved-event descriptors, closed-expression families and frozen scores.

No fitting or snapshot reads. An expression family is a strict ordered-handle
quotient, not a maximal quotient by equal content or equal ancestor hulls.
"""
import numpy as np

from . import dependency_grammar_source as saved
from . import lineage_reorganisation as order
from . import lineage_reorganisation_source as old
from . import transformed_order as core
from . import transformed_order_source as queries
from .runtime import canonical


DOMAINS = ('all', 'C', 'A', 'U')
WEIGHTS = ('visits', 'closed-ancestor-edge-family')


class Handles(queries.Queries):
    """Normalize copy wrappers; retain each complete transformed DAG query."""
    def handle(self, v, lo, hi):
        self.account()
        n = self.p.views[v]
        span = self.view(v, lo, hi)
        if not span.chars:
            return ('empty',)
        if span.affine:
            return ('source', *span.affine)
        if n.kind in ('literal', 'unknown'):
            return (n.kind, v, lo, hi)
        if n.kind in ('slice', 'trim'):
            return self.handle(n.parents[0], n.data[0]+lo, n.data[0]+hi)
        if n.kind == 'concat':
            a, b = n.parents
            cut = self.p.size(a)
            if hi <= cut:
                return self.handle(a, lo, hi)
            if lo >= cut:
                return self.handle(b, lo-cut, hi-cut)
            return ('join', self.handle(a, lo, cut), self.handle(b, 0, hi-cut))
        if n.kind == 'pass':
            return self.pass_handle(n.parents[0], n.data[1], lo, hi, 0, n.data[0])
        if n.kind == 'hybrid':
            parts = []
            for pos, _, _, a, _, drop, tid, begin, end in n.data[4]:
                left, right = max(lo, begin), min(hi, end)
                if left < right:
                    parts.append(self.pass_handle(n.parents[0], tid, drop+left-begin,
                        drop+right-begin, a, f'{n.data[0]}/b{pos}/c{a-pos}'))
            return parts[0] if len(parts) == 1 else ('join', *parts)
        raise ValueError('B6g unsupported family expression')

    def pass_handle(self, parent, tid, lo, hi, shift, operation):
        a, b = self.endpoint(tid, lo, False), self.endpoint(tid, hi-1, True)
        if b-a == hi-lo:
            return self.handle(parent, shift+a, shift+b)
        # This is the complete ordered template query, including every parent,
        # not the interval hull or one selected representative of a collapse.
        return ('P-query', operation, parent, tid, lo, hi, shift)


def event_words(events, tokens, bound, orders=(1, 2, 3, 4), cuts=()):
    """Complete native N=N_C+N_A+N_U ledger, without reconnecting exclusions."""
    rows = []
    classes = bound['classes']
    shifts = events[:, 0]-bound['counterpart_keys'][:, 0]
    for k in orders:
        if len(tokens) <= k:
            continue
        keys, positions = order.word_keys(tokens, k)
        c = np.lib.stride_tricks.sliding_window_view(classes, k+1)
        s = np.lib.stride_tricks.sliding_window_view(shifts, k+1)
        group = np.where(np.any(c == 2, axis=1), 2,
                         np.where(np.all(c == 0, axis=1) & np.all(s == s[:, :1], axis=1), 0, 1))
        unique, inv = np.unique(keys, return_inverse=True)
        counts = np.bincount(3*inv+group, minlength=3*len(unique)).reshape(-1, 3)
        flag_windows = np.lib.stride_tricks.sliding_window_view(bound['flags'], k+1)
        seam = (np.searchsorted(cuts, events[k:, 1], side='left') >
                np.searchsorted(cuts, events[:-k, 0], side='right'))
        extras = [np.bincount(inv, weights=((group == 1) & active), minlength=len(unique)).astype(np.int64)
                  for active in (np.any(flag_windows & 1, axis=1), np.any(flag_windows & 2, axis=1), seam)]
        for j, (key, cc) in enumerate(zip(unique, counts)):
            word, n = [], int(key)
            for _ in range(k+1):
                word.append(n % 72)
                n //= 72
            rows.append(dict(order=k, word=word[::-1], C=int(cc[0]), A=int(cc[1]), U=int(cc[2]), total=int(cc.sum()),
                A_has_collapse=int(extras[0][j]), A_has_literal=int(extras[1][j]),
                A_crosses_construction_frame=int(extras[2][j])))
        if int(counts.sum()) != max(0, len(tokens)-k) or not np.array_equal(positions, np.arange(k, len(tokens))):
            raise ValueError('B6g native word partition does not close')
    return rows


def panel_binding(arena, views, events, ell, guard=lambda: None, cuts=()):
    bound = []
    for v, e in zip(views, events):
        blocks = []
        for begin in range(0, len(e), 512):
            block = e[begin:begin+512].copy()
            # The original array/gaps are validated by load_events. Start a new
            # bounded query cache, not a new event stream or a censored sample.
            block[0, 7:9] = block[0, [0, 2]]
            blocks.append(queries.bind_events(arena, v, block, views[0], guard))
            guard()
        bound.append(dict(
            classes=np.concatenate([b['classes'] for b in blocks]) if blocks else np.empty(0, np.uint8),
            flags=np.concatenate([b['flags'] for b in blocks]) if blocks else np.empty(0, np.uint8),
            counterpart_keys=np.concatenate([b['counterpart_keys'] for b in blocks]) if blocks else np.empty((0, 6), np.int64),
            query_states=sum(b['query_states'] for b in blocks)))
    copied = queries.counterparts(events[0], events[1], bound[1])
    tokens = [saved.event_tokens(e, ell) for e in events]
    known = copied['indices'] >= 0
    if np.any(tokens[0][copied['indices'][known]] != tokens[1][known]):
        raise ValueError('B6g certified same-scale copy changed operational symbol')
    arrays = {'matches': copied['indices'], 'match_status': copied['status'],
              'target_symbol_present_in_source': np.isin(tokens[1], np.unique(tokens[0]))}
    for track, b in enumerate(bound):
        for key in ('classes', 'flags', 'counterpart_keys'):
            arrays[f'{track}-{key}'] = b[key]
    words = [event_words(e, t, b, cuts=cuts if track else ())
             for track, (e, t, b) in enumerate(zip(events, tokens, bound))]
    source_words = {(r['order'], tuple(r['word'])) for r in words[0]}
    for r in words[1]:
        r['source_word_present'] = (r['order'], tuple(r['word'])) in source_words
    return dict(events=list(map(len, events)), response_rows_verified=sum(map(len, events)),
        class_labels=['C', 'A', 'U'], flag_labels=list(core.FLAGS), counterpart_labels=copied['labels'],
        counts=[np.bincount(b['classes'], minlength=3).tolist() for b in bound],
        query_states=[b['query_states'] for b in bound],
        overlapping_flag_counts_are_not_a_partition=True,
        construction_frame_cuts=list(cuts)), arrays, words


def geometry(arena, view, width, guard=lambda: None):
    root = arena.views[view].content
    bits = int(arena.sums[root, queries.B])
    pieces, handles, start, states, peak = [], [], 0, 0, 0
    q = None
    for position, bit_start in enumerate(range(0, bits, width)):
        if position % 128 == 0:
            if q is not None:
                states += q.states
                peak = max(peak, q.states)
            q = Handles(arena, guard, limit=1_000_000)
        stop_bit = min(bit_start+width, bits)
        stop = arena.bit_boundary(view, stop_bit)
        cert = q.certificate(view, start, stop)
        handles.append(q.handle(view, start, stop))
        pieces.append(dict(position=position, bits=stop_bit-bit_start, bit_start=bit_start,
                           bit_stop=stop_bit, certificate=cert))
        start = stop
        guard()
    if q is not None:
        states += q.states
        peak = max(peak, q.states)
    if start != arena.size(view) or sum(p['bits'] for p in pieces) != bits:
        raise ValueError('B6g physical geometry did not close')
    return dict(view=view, width_bits=width, pieces=pieces, handles=handles,
                query_states=states, max_batch_query_states=peak,
                boundary_policy='interior-after-kth-bit; endpoints-include-orphans')


def prepare_cell(cell, geometries, events, tokens, matches, guard=lambda: None):
    """Two tracks, two scales; the physical pieces are the same at both scales."""
    width = 4*(1 << cell['high'])
    pieces, selected = [], []
    for track, geometry in enumerate(geometries):
        bits = sum(p['bits'] for p in geometry['pieces'])
        desc = [old.describe(e, t, width, bits) for e, t in zip(events[track], tokens[track])]
        selected.append(desc)
        for p in geometry['pieces']:
            i = p['position']
            pieces.append(dict(p, track=track, barrier_before=i == 0,
                low=dict(head=desc[0]['heads'][i].tolist(), tail=desc[0]['tails'][i].tolist()),
                high=dict(head=desc[1]['heads'][i].tolist(), tail=desc[1]['tails'][i].tolist())))
        guard()
    bundle = core.bundle_maps(pieces, core.seed_for(old.cell_key(cell), 1))
    expressions, ids, index = [], [], {}
    for track, geometry in enumerate(geometries):
        for h in geometry['handles']:
            key = canonical(h).decode()
            if key not in index:
                index[key] = len(expressions)
                expressions.append(h)
            ids.append(index[key])
    # A selected-event counterpart is not automatically a complete piece image.
    # Compare EVERY selected event and crossing-boundary status, not just head/tail.
    nsource = len(geometries[0]['pieces'])
    source_ranges = {tuple(p['certificate']['affine']): i
                     for i, p in enumerate(pieces[:nsource]) if p['certificate']['affine']}
    grouped = []
    for dd in selected:
        gg = []
        for d in dd:
            ii = np.flatnonzero(d['assignment'] >= 0)
            labels = d['assignment'][ii]
            gg.append((ii, labels))
        grouped.append(gg)
    counterpart = [-1]*(len(pieces)-nsource)
    for j, p in enumerate(pieces[nsource:]):
        affine = p['certificate']['affine']
        c = source_ranges.get(tuple(affine)) if affine else None
        if c is None:
            continue
        good = True
        for scale in range(2):
            s, t = selected[0][scale], selected[1][scale]
            ii, labels = grouped[0][scale]
            si = ii[np.searchsorted(labels, c, 'left'):np.searchsorted(labels, c, 'right')]
            ii, labels = grouped[1][scale]
            ti = ii[np.searchsorted(labels, j, 'left'):np.searchsorted(labels, j, 'right')]
            good &= (np.array_equal(matches[scale][ti], si)
                     and s['head_blocked'][c] == t['head_blocked'][j]
                     and s['tail_blocked'][c] == t['tail_blocked'][j])
        if good:
            counterpart[j] = c
    return dict(cell=cell, pieces=pieces, bundle=bundle, family_ids=ids, expressions=expressions,
        family_semantics='ordered-closed-query-handle-with-copy-wrapper-normalization',
        source_piece_count=nsource, target_piece_counterparts=counterpart,
        source_only=False, retrospective=True, target_descriptors_condition_reference=True)


def _families(prepared, pairs):
    ids = np.asarray(prepared['family_ids'], np.int64)
    n = len(prepared['expressions'])
    keys = ids[pairs[:, 0]]*n+ids[pairs[:, 1]]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return keys, 1./counts[inv] if len(keys) else np.empty(0)


def score_cell(prepared, models, guard=lambda: None):
    pieces, bundle = prepared['pieces'], prepared['bundle']
    edges = core.edge_records(pieces)
    rows, paired, diagnostics = [], [], []
    components = {p: i for i, group in enumerate(bundle['components']) for p in group}
    maps = np.asarray(bundle['maps'], np.int64)
    # Score identical finite maps once, retaining every declared replica in rows.
    unique_maps, inv = np.unique(maps, axis=0, return_inverse=True)
    ee = np.asarray([[e['left'], e['right']] for e in edges], np.int64).reshape(-1, 2)
    nsource = prepared['source_piece_count']
    cp = {nsource+j: c for j, c in enumerate(prepared['target_piece_counterparts']) if c >= 0}
    source_edges = {(e['left'], e['right']) for e in edges if e['track'] == 0}
    paired_indices = [i for i, e in enumerate(edges) if e['track'] == 1
                      and (cp.get(e['left'], -1), cp.get(e['right'], -1)) in source_edges]
    for view in ('low', 'high'):
        heads = np.asarray([p[view]['head'] for p in pieces], np.int16)
        tails = np.asarray([p[view]['tail'] for p in pieces], np.int16)
        eligible = (tails[ee[:, 0], 0] >= 0) & (heads[ee[:, 1], 0] >= 0)
        supports = {}
        for track in (0, 1):
            for domain in DOMAINS:
                ix = np.asarray([i for i, e in enumerate(edges) if e['track'] == track
                                 and (domain == 'all' or domain == e['domain'])], np.int64)
                unknown = any(edges[int(i)]['domain'] == 'U' for i in ix)
                ix = ix[eligible[ix]]
                restrictions = {tuple(m[ee[ix]].ravel()) for m in unique_maps}
                supports[track, domain] = (ix, len({components[int(p)] for p in ee[ix].ravel()}), len(restrictions), unknown)
        pair_ix = np.asarray([i for i in paired_indices if eligible[i]], np.int64)
        # Restrict paired statements to complete coupled counterparts in ALL maps.
        keep = []
        for i in pair_ix:
            a, b = ee[i]
            if all(cp.get(int(m[a]), -1) == int(m[cp[int(a)]])
                   and cp.get(int(m[b]), -1) == int(m[cp[int(b)]]) for m in unique_maps):
                keep.append(i)
        pair_ix = np.asarray(keep, np.int64)
        for model in old.MODELS:
            for budget in old.BUDGETS:
                guard()
                state = models[f'{view}-{model}-{budget}']
                predictor = order.compiled_predictor(state)
                scored = []
                pair_values = []
                for m in unique_maps:
                    guard()
                    pairs = m[ee]
                    values = order._edge_scores(heads, tails, pairs, *predictor)
                    if not np.array_equal(values[:, 2] > 0, eligible):
                        raise ValueError('B6g finite reference changed scored boundary support')
                    mapped_pairs = pairs[pair_ix]
                    source_pairs = np.asarray([[cp[int(a)], cp[int(b)]] for a, b in mapped_pairs], np.int64).reshape(-1, 2)
                    other = order._edge_scores(heads, tails, source_pairs, *predictor)
                    diff = values[pair_ix, :2]/values[pair_ix, 2:3]-other[:, :2]/other[:, 2:3]
                    if np.any(np.abs(diff) > 1e-11):
                        raise ValueError('B6g exact copied operational boundary changed score')
                    pair_values.append(diff)
                    local = {}
                    for track in (0, 1):
                        for domain in DOMAINS:
                            ix, units, distinct, _ = supports[track, domain]
                            keys, fw = _families(prepared, pairs[ix])
                            means = values[ix, :2]/values[ix, 2:3]
                            for weighting, w in zip(WEIGHTS, (np.ones(len(ix)), fw)):
                                mass = float(w.sum())
                                avg = w@means/mass if mass else [None, None]
                                local[track, domain, weighting] = dict(track=track, domain=domain, weighting=weighting,
                                    C=float(avg[0]) if mass else None, K=float(avg[1]) if mass else None,
                                    scored_edges=len(ix), family_edges=len(set(map(int, keys))), weight_mass=mass,
                                    prefix_visits=int(values[ix, 2].sum()), active=int(values[ix, 3].sum()),
                                    contributing_bundles=units, distinct_domain_maps=distinct)
                    scored.append(local)
                for replica, u in enumerate(inv):
                    for row in scored[int(u)].values():
                        rows.append(dict(view=view, model=model, budget=budget, replica=replica, **row))
                for track in (0, 1):
                    for domain in DOMAINS:
                        ix, units, distinct, unknown = supports[track, domain]
                        reasons = [label for label, bad in (
                            ('no-scored-edges', not len(ix)), ('fewer-than-32-ancestor-bundles', units < 32),
                            ('fewer-than-16-domain-maps', distinct < 16), ('unknown-provenance', unknown)) if bad]
                        for weighting in WEIGHTS:
                            for channel in ('C', 'K'):
                                vv = [scored[int(u)][track, domain, weighting][channel] for u in inv]
                                ref = [x for x in vv[1:] if x is not None]
                                flat = not ref or max(ref)-min(ref) <= 1e-12
                                status = ('unresolved-provenance' if unknown else 'missing' if not len(ix) else
                                    'inconclusive-immobile' if distinct == 1 else 'inconclusive-flat' if flat else
                                    'limited-descriptive-reference' if reasons else 'finite-descriptive-reference-only')
                                diagnostics.append(dict(view=view, model=model, budget=budget, track=track, domain=domain,
                                    weighting=weighting, channel=channel, observed=vv[0],
                                    reference_range=[min(ref), max(ref)] if ref else None,
                                    reference_mean=float(np.mean(ref)) if ref else None,
                                    distinct_scores=len({round(x, 11) for x in ref}), flat=flat, immobile=distinct == 1,
                                    limited=bool(reasons), limitation_reasons=reasons, status=status,
                                    contributing_bundles=units, distinct_domain_maps=distinct, scored_edges=len(ix)))
                # Identical, fixed matching weights on the two sides, for every map.
                _, fw = _families(prepared, ee[pair_ix])
                for weighting, w in zip(WEIGHTS, (np.ones(len(pair_ix)), fw)):
                    deltas = [((w@pair_values[int(u)])/w.sum()).tolist() if len(w) else [None, None] for u in inv]
                    paired.append(dict(view=view, model=model, budget=budget, weighting=weighting,
                        paired_edges=len(pair_ix), censored_edges=len(paired_indices)-len(pair_ix),
                        reference_and_identity_deltas=deltas,
                        status='exact-copy-zero-under-all-maps' if len(w) else 'no-operational-counterpart',
                        transformed_domain_status='no-operational-counterpart'))
    identity_edges = set(map(tuple, ee.tolist()))
    return dict(rows=rows, diagnostics=diagnostics, paired=paired,
        changed_boundaries=[sum((int(m[a]), int(m[b])) not in identity_edges for a, b in ee)
                            for m in unique_maps],
        unique_maps=len(unique_maps), declared_maps=len(maps), descriptive_only=True)
