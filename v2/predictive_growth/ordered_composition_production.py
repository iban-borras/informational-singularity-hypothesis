"""Whole-word B5 queries and phase-locked H accounting; no source constructors."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from math import fsum
from statistics import median

import numpy as np
from numba import njit

from . import ordered_composition as core


ELL = tuple(1 << k for k in range(20, 37, 2))
PHASES = (0, 1, 2, 3)  # quarter-width numerator
OWNERSHIP = ('left', 'right')
EVENT_FIELDS = ('start', 'stop', 'bit_start', 'bit_stop', 'rank', 'value', 'crossed_cuts', 'gap_chars', 'gap_bits')


def arrays(trace):
    """Read-only numeric index; all origins remain relative to occurrences."""
    n = len(trace.nodes)
    children = np.zeros((n, 2), dtype=np.int64)
    weights = np.zeros((n, 7), dtype=np.int64)
    for i, v in enumerate(trace.nodes):
        weights[i] = (v.summary.chars, v.summary.bits, v.source_chars, v.source_bits,
                      v.rank, v.data if v.tag == 'event' else -1, int(v.tag == 'cat'))
        if v.tag == 'cat':
            children[i] = v.data
    return children, weights


@njit(cache=True)
def _select(children, weights, original, output, bits, right):
    cuts = np.empty((len(bits), 2), dtype=np.int64)
    events = np.empty((len(bits), 9), dtype=np.int64)
    used = 0
    for j in range(len(bits)):
        index = bits[j] if right else bits[j]-1
        i, offset = original, 0
        while weights[i, 6]:
            a, b = children[i]
            if index < weights[a, 1]:
                i = a
            else:
                index -= weights[a, 1]
                offset += weights[a, 0]
                i = b
        c = offset+index+(0 if right else 1)
        cuts[j, 0], cuts[j, 1] = bits[j], c
        i, start, bs, local = output, 0, 0, c
        boundary = False
        while weights[i, 6]:
            a, b = children[i]
            if local == weights[a, 2]:
                boundary = True
                break
            if local < weights[a, 2]:
                i = a
            else:
                local -= weights[a, 2]
                start += weights[a, 2]
                bs += weights[a, 3]
                i = b
        if boundary or weights[i, 4] == 0:
            continue
        if used and events[used-1, 0] == start:
            events[used-1, 6] += 1
            continue
        stop, be = start+weights[i, 2], bs+weights[i, 3]
        gap = start-events[used-1, 1] if used else start
        bgap = bs-events[used-1, 3] if used else bs
        events[used] = (start, stop, bs, be, weights[i, 4], weights[i, 5], 1, gap, bgap)
        used += 1
    return cuts, events[:used].copy()


def query(index, original, output, total_bits, ell, phase, ownership, guard=lambda: None):
    if phase not in PHASES or ownership not in OWNERSHIP or ell < 4 or ell % 4:
        raise ValueError('Invalid fixed grid')
    first = phase*ell//4 or ell
    pieces, event_parts = [], []
    # Bound the uninterrupted native section; merge an event crossing batch edges.
    previous = None
    for start in range(first, total_bits, 8192*ell):
        guard()
        bits = np.arange(start, min(total_bits, start+8192*ell), ell, dtype=np.int64)
        cuts, rows = _select(*index, original, output, bits, ownership == 'right')
        pieces.append(cuts)
        if len(rows):
            if previous is not None and previous[0] == rows[0, 0]:
                previous[6] += rows[0, 6]
                rows = rows[1:]
            if len(rows):
                rows[0, 7] = rows[0, 0]-(previous[1] if previous is not None else 0)
                rows[0, 8] = rows[0, 2]-(previous[3] if previous is not None else 0)
                event_parts.append(rows)
                previous = rows[-1]
    return (np.concatenate(pieces) if pieces else np.empty((0, 2), dtype=np.int64),
            np.concatenate(event_parts) if event_parts else np.empty((0, 9), dtype=np.int64))


def package_events(events, ell, q):
    if q not in (1, 4, 16, 64):
        raise ValueError('Invalid package length')
    codes = bytes((a*6+b)*2+c for a, b, c in
                  (core.token(core.Event(*map(int, row[:6])), ell) for row in events))
    words = [codes[i:i+q] for i in range(0, len(codes)-q+1, q)]
    counts = Counter(words)
    retained = {w: i for i, w in enumerate(sorted(w for w, n in counts.items() if n >= 4))}
    labels = [retained.get(w, len(retained)) for w in words]
    return dict(labels=labels, retained_types=len(retained),
                dictionary=[dict(word_hex=w.hex(), count=counts[w], label=retained.get(w, len(retained)),
                                 rare=w not in retained) for w in sorted(counts)],
                rare_words=sum(n for w, n in counts.items() if w not in retained),
                tail_events=len(codes)-q*len(words))


def event_lineage(events, depth, predecessor=None):
    """Only the two uncollapsed copies certified by the actual source adapter."""
    out = np.full((len(events), 5), -1, dtype=np.int64)
    out[:, 0] = 0  # 0 unknown, 1 retained prefix, 2 first appended frame's copy
    if depth != 24 or predecessor is None:
        return out
    chars, bits = predecessor['chars'], predecessor['bits']
    for j, e in enumerate(events):
        for kind, shift, bshift in ((1, 0, 0), (2, chars+2, bits+1)):
            if shift <= e[0] and e[1] <= shift+chars:
                if not bshift <= e[2] <= e[3] <= bshift+bits:
                    raise AssertionError('Certified copy character/bit coordinates disagree')
                out[j] = (kind, e[0]-shift, e[1]-shift, e[2]-bshift, e[3]-bshift)
                break
    return out


class IndexedMean(core.PairMean):
    """Same exact envelope mean; visit only edges containing either queried label."""
    def __init__(self, labels, strata=None):
        super().__init__(labels, strata)
        if strata is not None:
            self.outgoing, self.incoming = defaultdict(list), defaultdict(list)
            for (g, t), edges in self.edges.items():
                row = g, t, edges
                for a in self.groups[g]:
                    self.outgoing[a].append(row)
                for b in self.groups[t]:
                    self.incoming[b].append(row)

    def at(self, a, b):
        if self.groups is None:
            return super().at(a, b)
        if (a, b) not in self.cache:
            choices = min((self.outgoing[a], self.incoming[b]), key=len)
            terms = []
            for g, t, edges in choices:
                ng, nt, mg, mt = self.groups[g], self.groups[t], self.sizes[g], self.sizes[t]
                value = (ng[a]*(ng[b]-(a == b))/(mg*(mg-1)) if g == t
                         else ng[a]*nt[b]/(mg*mt))
                terms.append(edges*value)
            self.cache[a, b] = fsum(terms)/(self.m-1)
        return self.cache[a, b]


def references(package, namespace, strata=None, guard=lambda: None):
    labels = package['labels']
    expected = IndexedMean(labels, strata)
    observed = expected.score(labels)
    values = []
    for seed in range(1, 32):
        guard()
        values.append(expected.score(core.arrange(labels, namespace, seed, strata)))
    flags = []
    if len(labels) < 64:
        flags.append('low-count')
    if package['retained_types'] < 2:
        flags.append('low-recurrence')
    groups = defaultdict(set)
    for a, g in zip(labels, [0]*len(labels) if strata is None else strata):
        groups[g].add(a)
    if all(len(v) <= 1 for v in groups.values()):
        flags.append('reference-immobile')
    elif observed is not None and max(values)-min(values) <= 1e-12:
        flags.append('reference-empirically-flat')
    return dict(score=observed, reference_scores=values, flags=flags,
                reference_min=min(values) if observed is not None else None,
                reference_max=max(values) if observed is not None else None,
                reference_median=median(values) if observed is not None else None,
                observed_minus_median=observed-median(values) if observed is not None else None,
                namespace=namespace, seeds=list(range(1, 32)))


def pair_table(labels):
    m = len(labels)-1
    return [dict(left=a, right=b, count=n, denominator=m)
            for (a, b), n in sorted(Counter(zip(labels, labels[1:])).items())]


def output_boundary(trace, root, source_position, ceil=False):
    """Output boundary at an original boundary; disclose a straddling event."""
    out = 0
    while True:
        n = trace.nodes[root]
        if source_position == 0:
            return out
        if source_position == n.source_chars:
            return out+n.summary.chars
        if n.tag == 'cat':
            a, b = n.data
            left = trace.nodes[a]
            if source_position <= left.source_chars:
                root = a
            else:
                source_position -= left.source_chars
                out += left.summary.chars
                root = b
        elif n.tag == 'literal' and n.data[0] in '01':
            return out+source_position
        elif n.tag == 'event':
            return out+int(ceil)
        else:
            raise ValueError('Invalid source boundary')


def equal_content(trace, a, b, guard=lambda: None):
    """Exact compressed value comparison; no hash or density substitutes equality."""
    pending, seen = [(a, b)], set()
    while pending:
        x, y = pending.pop()
        if x == y or (x, y) in seen:
            continue
        seen.add((x, y))
        if len(seen) % 1024 == 0:
            guard()
        u, v = trace.nodes[x], trace.nodes[y]
        if u.summary != v.summary:
            return False
        if u.summary.chars == 0 or (not u.summary.first and u.summary.ones in (0, u.summary.bits)):
            continue
        cut = (trace.nodes[u.data[0]].summary.chars if u.tag == 'cat' else
               trace.nodes[v.data[0]].summary.chars if v.tag == 'cat' else 0)
        if not cut:
            return False
        n = u.summary.chars
        pending.extend([(trace.sub(x, 0, cut), trace.sub(y, 0, cut)),
                        (trace.sub(x, cut, n), trace.sub(y, cut, n))])
    return True


def union_size(intervals):
    total, stop = 0, 0
    for a, b in sorted(intervals):
        total += max(0, b-max(a, stop))
        stop = max(stop, b)
    return total


@contextmanager
def chunk_workspace(trace):
    """Keep input nodes; discard scratch slices/prunes once their row is numeric."""
    base = len(trace.nodes)
    try:
        yield
    finally:
        trace.slices.clear()
        trace.pruned.clear()
        for i in range(base, len(trace.nodes)):
            n = trace.nodes[i]
            del trace.interned[n.tag, n.data, n.source_chars, n.source_bits, n.rank]
        del trace.nodes[base:]


def hybrid_rows(trace, original, cuts, geometry, guard=lambda: None):
    """One H application, SAME schedule for HC/HB; compressed ancestry, never units()."""
    cuts = sorted(set(map(int, cuts)))
    pre, common, kept_c, kept_b, rows = [], [], [], [], []
    pre_bits, common_bits, kept_c_bits, kept_b_bits = [], [], [], []
    with chunk_workspace(trace):
        schedule = core.dispatch(trace, original, *geometry)
    for chunk, (a, b, trim) in enumerate(schedule):
        guard()
        with chunk_workspace(trace):
            source = trace.sub(original, a, b)
            hc = trace.prune(source, 1)
            lo, hi = bisect_right(cuts, a), bisect_left(cuts, b)
            selected = core.Trace.events(trace, hc, [c-a for c in cuts[lo:hi]])
            # At P^1 each selected event is a binary leaf: restoring it is EXACT HB.
            parts, pos = [], 0
            for e in selected:
                x, y = output_boundary(trace, hc, e.start), output_boundary(trace, hc, e.stop)
                parts.extend((trace.sub(hc, pos, x), trace.sub(source, e.start, e.stop)))
                pos = y
            parts.append(trace.sub(hc, pos, trace.nodes[hc].summary.chars))
            hb = trace.join(parts)
            d_c = geometry[2] if trim and trace.nodes[hc].summary.chars > geometry[2] else 0
            d_b = geometry[2] if trim and trace.nodes[hb].summary.chars > geometry[2] else 0
            cchar, cbits = trace.prefix(hc, d_c)
            bchar, bbits = trace.prefix(hb, d_b)
            _, origin_bits = trace.prefix(original, a)
            _, end_bits = trace.prefix(original, b)
            start = max(cchar, bchar)
            first_c, first_b = output_boundary(trace, hc, start, True), output_boundary(trace, hb, start, True)
            common_c = trace.sub(hc, max(d_c, first_c), trace.nodes[hc].summary.chars)
            common_b = trace.sub(hb, max(d_b, first_b), trace.nodes[hb].summary.chars)
            row_events, partition_chars, partition_bits = [], 0, 0
            for e in selected:
                pre.append((a+e.start, a+e.stop))
                pre_bits.append((origin_bits+e.bit_start, origin_bits+e.bit_stop))
                x, y = max(start, e.start), e.stop
                if x < y:
                    common.append((a+x, a+y))
                    partition_chars += y-x
                    _, bx = trace.prefix(source, x)
                    _, by = trace.prefix(source, y)
                    partition_bits += by-bx
                    common_bits.append((origin_bits+bx, origin_bits+by))
                row_events.append(dict(start=a+e.start, stop=a+e.stop, bit_start=origin_bits+e.bit_start,
                                       bit_stop=origin_bits+e.bit_stop, rank=e.rank, value=e.value))
            kept_c.append((a+cchar, b))
            kept_b.append((a+bchar, b))
            kept_c_bits.append((origin_bits+cbits, end_bits))
            kept_b_bits.append((origin_bits+bbits, end_bits))
            rows.append(dict(chunk=chunk, input_start=a, input_stop=b, trim=trim,
                pretrim_events=row_events, hc_dropped_output_chars=d_c, hb_dropped_output_chars=d_b,
                hc_dropped_original_chars=cchar, hb_dropped_original_chars=bchar,
                hc_dropped_original_bits=cbits, hb_dropped_original_bits=bbits,
                trim_support_symmetric_difference_chars=abs(cchar-bchar),
                trim_support_symmetric_difference_bits=abs(cbits-bbits),
                common_support_start=a+start, common_support_stop=b,
                common_support_partition_disagreement_chars=partition_chars,
                common_support_partition_disagreement_bits=partition_bits,
                common_complete_units_content_equal=equal_content(trace, common_c, common_b, guard),
                common_complete_units_hc_chars=trace.nodes[common_c].summary.chars,
                common_complete_units_hb_chars=trace.nodes[common_b].summary.chars,
                common_start_straddling_hc_unit=(trace.prefix(hc, first_c)[0] != start),
                common_start_straddling_hb_unit=(trace.prefix(hb, first_b)[0] != start)))
    return dict(chunks=rows, schedule_locked=True, geometry=list(geometry),
        content_comparison='exact output words of complete units inside common original support; boundary-straddling units excluded and disclosed',
        pretrim_footprint_union_chars=union_size(pre),
        pretrim_footprint_multiplicity_chars=sum(b-a for a, b in pre),
        pretrim_footprint_union_bits=union_size(pre_bits),
        pretrim_footprint_multiplicity_bits=sum(b-a for a, b in pre_bits),
        common_partition_union_chars=union_size(common),
        common_partition_multiplicity_chars=sum(b-a for a, b in common),
        common_partition_union_bits=union_size(common_bits),
        common_partition_multiplicity_bits=sum(b-a for a, b in common_bits),
        hc_kept_union_chars=union_size(kept_c), hb_kept_union_chars=union_size(kept_b),
        hc_kept_multiplicity_chars=sum(b-a for a, b in kept_c),
        hb_kept_multiplicity_chars=sum(b-a for a, b in kept_b),
        hc_kept_union_bits=union_size(kept_c_bits), hb_kept_union_bits=union_size(kept_b_bits),
        hc_kept_multiplicity_bits=sum(b-a for a, b in kept_c_bits),
        hb_kept_multiplicity_bits=sum(b-a for a, b in kept_b_bits),
        no_inference=True, no_intrinsic_long_range_interaction_claim=True)
