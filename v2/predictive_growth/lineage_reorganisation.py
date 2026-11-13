"""B6f sparse cartography and coupled operational-piece controls. No file I/O."""
from collections import Counter, defaultdict
import itertools
import math

import numpy as np
from numba import njit

from . import finite_memory as memory


ALPHABET, ORDERS = 72, (1, 2, 3, 4)
PARTITIONS = ('copied_interiors', 'boundaries', 'certified_other', 'unknown')


def tokens(values):
    a = np.asarray(values)
    if a.ndim == 1 and not a.size:
        return np.empty(0, np.uint8)
    if a.ndim != 1 or a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a >= 72):
        raise ValueError('Expected one-dimensional integer symbols in 0..71')
    return np.ascontiguousarray(a, dtype=np.uint8)


@njit(cache=True)
def _word_keys(a, segments, k):
    keys = np.empty(len(a), np.uint32)
    positions = np.empty(len(a), np.int64)
    code, size = 0, 0
    modulus = 72**(k+1)
    run = 0
    for i in range(len(a)):
        if segments[i] < 0 or (i and segments[i] != segments[i-1]):
            code, run = 0, 0
        if segments[i] < 0:
            continue
        code = (code*72+int(a[i])) % modulus
        run += 1
        if run > k:
            keys[size], positions[size] = code, i
            size += 1
    return keys[:size], positions[:size]


def word_keys(a, k, segments=None):
    a = tokens(a)
    if k not in ORDERS:
        raise ValueError('Undeclared context order')
    s = np.zeros(len(a), np.int64) if segments is None else np.asarray(segments)
    if s.shape != a.shape or s.dtype.kind not in 'iu':
        raise ValueError('Segment shape/type differs')
    return _word_keys(a, np.ascontiguousarray(s, dtype=np.int64), k)


def counts(a, k, segments=None):
    keys, positions = word_keys(a, k, segments)
    unique, n = np.unique(keys, return_counts=True)
    return dict(order=k, keys=unique, counts=n.astype(np.int64), positions=positions)


def context_masses(table):
    contexts = table['keys'].astype(np.int64)//72
    if not len(contexts):
        return contexts, np.empty(0, np.int64)
    starts = np.r_[0, np.flatnonzero(contexts[1:] != contexts[:-1])+1]
    return contexts[starts], np.add.reduceat(table['counts'], starts)


def rows(table, contexts):
    """Expand only the requested batch, never all contexts x 72."""
    if len(contexts) > 256:
        raise ValueError('Residual row batch exceeds 256 contexts')
    requested = np.asarray(contexts, np.int64)[:, None]*72+np.arange(72)
    ix = np.searchsorted(table['keys'], requested)
    out = np.zeros(requested.shape, np.int64)
    good = ix < len(table['keys'])
    good[good] &= table['keys'][ix[good]] == requested[good]
    out[good] = table['counts'][ix[good]]
    return out


def residual(table, base, contexts):
    c = rows(table, contexts)
    b = rows(base, np.asarray(contexts, np.int64) % 72)
    p, q = (c+.5)/(c.sum(axis=1)[:, None]+36), (b+.5)/(b.sum(axis=1)[:, None]+36)
    r = np.log(p)-np.log(q)
    return r-r.mean(axis=1)[:, None], c.sum(axis=1)


def cartography(tables, bases, guard=lambda: None):
    """Tables are 23/low, 23/high, 24/low, 24/high in that fixed order."""
    source = [context_masses(t) for t in tables[:2]]
    common = np.intersect1d(source[0][0], source[1][0])
    weights = sum(m[np.searchsorted(c, common)] for c, m in source)
    denominator = int(weights.sum())
    result = []
    for begin in range(0, len(common), 256):
        guard()
        cs, ws = common[begin:begin+256], weights[begin:begin+256]
        computed = [residual(t, b, cs) for t, b in zip(tables, bases)]
        for j, context in enumerate(cs):
            vectors = [r[j] for r, _ in computed]
            masses = [int(m[j]) for _, m in computed]
            available = all(masses)
            interaction = (vectors[3]-vectors[1])-(vectors[2]-vectors[0]) if available else None
            result.append(dict(context=int(context), masses=masses,
                source_weight=int(ws[j])/denominator, available=bool(available),
                support32=all(n >= 32 for n in masses),
                scale_drift23=float(np.mean(np.abs(vectors[1]-vectors[0]))),
                interaction=interaction.tolist() if interaction is not None else None))
    occupancy = []
    for t in tables:
        cs, mass = context_masses(t)
        included = np.isin(cs, common)
        occupancy.append(dict(contexts=len(cs), visits=int(mass.sum()),
                              shared_source_mass=int(mass[included].sum())))
    return dict(rows=result, occupancy=occupancy, source_mass=denominator,
                available_weight=math.fsum(r['source_weight'] for r in result if r['available']))


def match_preimages(source, target, ancestry):
    s, t, a = map(np.asarray, (source, target, ancestry))
    if (s.ndim != 2 or t.ndim != 2 or s.shape[1] < 6 or t.shape[1] < 6
            or a.shape != (len(t), 5) or any(x.dtype.kind not in 'iu' for x in (s, t, a))
            or np.any(np.diff(s[:, 0]) <= 0) or np.any((a[:, 0] < 0) | (a[:, 0] > 2))):
        raise ValueError('Invalid occurrence/preimage schema')
    for events in (s, t):
        if (np.any(events[:, :4] < 0) or np.any(events[:, 0] >= events[:, 1])
                or np.any(events[:, 2] >= events[:, 3]) or np.any(events[:, 4] < 1)
                or np.any(events[:, 4] > 32) or np.any((events[:, 5] < 0) | (events[:, 5] > 1))):
            raise ValueError('Invalid dependency support/rank/value')
    known = a[:, 0] > 0
    if (np.any(a[~known, 1:] != -1) or np.any(a[known, 1:] < 0)
            or np.any(a[known, 1] >= a[known, 2]) or np.any(a[known, 3] >= a[known, 4])):
        raise ValueError('Invalid copy preimage/sentinel')
    out = np.full(len(t), -1, np.int64)
    for i in np.flatnonzero(a[:, 0]):
        j = int(np.searchsorted(s[:, 0], a[i, 1]))
        if (j < len(s) and np.array_equal(s[j, :4], a[i, 1:])
                and np.array_equal(s[j, 4:6], t[i, 4:6])):
            out[i] = j
    return out


def partition(a, ancestry, matches, k, segments=None, certified_other=None):
    keys, pos = word_keys(a, k, segments)
    ancestry, matches = np.asarray(ancestry), np.asarray(matches)
    if (ancestry.shape != (len(a), 5) or matches.shape != (len(a),)
            or np.any((ancestry[:, 0] < 0) | (ancestry[:, 0] > 2))):
        raise ValueError('Lineage/sequence length differs')
    other = np.zeros(len(a), bool) if certified_other is None else np.asarray(certified_other, bool)
    if other.shape != (len(a),) or np.any(other & (ancestry[:, 0] != 0)):
        raise ValueError('Other-certificate conflicts with copy certificate')
    groups = np.full(len(pos), 3, np.int8)
    for n, i in enumerate(pos):
        ix = slice(i-k, i+1)
        kinds, mapped = ancestry[ix, 0], matches[ix]
        if np.all(other[ix]):
            groups[n] = 2
        elif np.all(kinds > 0):
            if np.all(kinds == kinds[0]) and np.all(mapped >= 0) and np.all(np.diff(mapped) == 1):
                groups[n] = 0
            elif np.any(kinds != kinds[0]):
                groups[n] = 1
    return dict(keys=keys, positions=pos, groups=groups,
                counts=[int(np.count_nonzero(groups == k)) for k in range(4)])


def compiled_predictor(state):
    if any(len(c['word']) > 4 for c in state['contexts']):
        raise ValueError('Compatibility kernel requires order <=4')
    q0, q1, p, goto, best = memory.compile_state(state)
    table = np.asarray(state['transitions'], float)
    qa = np.empty_like(p)
    for i, c in enumerate(state['contexts']):
        mass, last = sum(c['counts']), c['word'][-1]
        if mass < 4 or mass > table[last].sum() or np.any(np.asarray(c['counts']) > table[last]):
            raise ValueError('Context is not a first-order subset')
        qa[i] = (mass*table[last]/table[last].sum()+8*q1[last])/(mass+8)
    return q1, p, qa, goto, best


@njit(cache=True)
def _edge_scores(heads, tails, edges, q1, p, qa, goto, best):
    out = np.zeros((len(edges), 4), np.float64)
    for j in range(len(edges)):
        left, right = edges[j]
        if left < 0 or right < 0 or tails[left, 0] < 0 or heads[right, 0] < 0:
            continue
        state, last = 0, -1
        for token in tails[left]:
            if token >= 0:
                state, last = goto[state, token], token
        for token in heads[right]:
            if token < 0:
                break
            cid = best[state]
            b = q1[last, token]
            x, y = (p[cid, token], qa[cid, token]) if cid >= 0 else (b, b)
            out[j, 0] += math.log2(x/b)
            out[j, 1] += math.log2(x/y)
            out[j, 2] += 1
            out[j, 3] += cid >= 0
            state, last = goto[state, token], token
    return out


def descriptors(pieces, view):
    heads, tails = np.full((len(pieces), 4), -1, np.int16), np.full((len(pieces), 4), -1, np.int16)
    for i, piece in enumerate(pieces):
        a = tokens(piece[view])
        if piece.get('head_available', True):
            heads[i, :min(4, len(a))] = a[:4]
        if piece.get('tail_available', True):
            tails[i, :min(4, len(a))] = a[-4:]
    return heads, tails


def edges(runs):
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) or i < -1
           for run in runs for i in run):
        raise ValueError('Piece IDs are nonnegative integers or the -1 unknown sentinel')
    return np.asarray([(a, b) for run in runs for a, b in zip(run, run[1:])
                       if a >= 0 and b >= 0], dtype=np.int64).reshape(-1, 2)


def edge_ledger(source, target):
    old, new = Counter(map(tuple, edges(source))), Counter(map(tuple, edges(target)))
    matched = sum(n for e, n in new.items() if e in old)
    # Duplicate images are not independent origins. Compare normalized rational counts.
    so, st = sum(old.values()), sum(new.values())
    inherited = bool(so and st and old.keys() == new.keys()
                     and all(old[e]*st == new[e]*so for e in old))
    unknown = sum(a < 0 or b < 0 for run in target for a, b in zip(run, run[1:]))
    source_unknown = sum(a < 0 or b < 0 for run in source for a, b in zip(run, run[1:]))
    return dict(n_edges_mapped_unchanged=matched, n_edges_changed_known=sum(new.values())-matched,
                n_edges_unknown=unknown, source_edges=so, target_edges=st,
                source_unknown_edges=source_unknown,
                inherited_certificate=inherited and not unknown and not source_unknown,
                unique_ancestral_pairs=len(new), source_counts=[[int(e[0]), int(e[1]), n] for e, n in sorted(old.items())],
                target_counts=[[int(e[0]), int(e[1]), n] for e, n in sorted(new.items())])


def permutation_classes(pieces, target):
    multiplicity = Counter(i for run in target for i in run if i >= 0)
    groups = defaultdict(list)
    for i, p in enumerate(pieces):
        availability = tuple(min(4, len(p[v])) for v in ('low', 'high'))
        key = (p['length_bits'], p.get('image_pattern', 'certified'), multiplicity[i],
               *availability, p.get('head_available', True), p.get('tail_available', True))
        groups[key].append(i)
    return list(groups.values())


def permutation_maps(groups, seed, replicas=127):
    size = sum(map(len, groups))
    if sorted(i for g in groups for i in g) != list(range(size)):
        raise ValueError('Classes must partition every piece exactly once')
    orbit = 1
    for group in groups:
        if len(group) > 5:
            orbit = replicas+2
            break
        orbit *= math.factorial(len(group))
        if orbit > replicas+1:
            break
    if orbit <= replicas+1:
        for values in itertools.product(*(itertools.permutations(g) for g in groups)):
            mapping = list(range(size))
            for group, replacement in zip(groups, values):
                for i, value in zip(group, replacement):
                    mapping[i] = value
            yield mapping
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        for _ in range(replicas):
            mapping = list(range(size))
            for group in groups:
                for i, value in zip(group, rng.permutation(group)):
                    mapping[i] = int(value)
            yield mapping


def remap(runs, mapping):
    return [[mapping[i] if i >= 0 else -1 for i in run] for run in runs]


def order_score(heads, tails, runs, predictor, quotient=False):
    e = edges(runs)
    if heads.shape != tails.shape or heads.ndim != 2 or heads.shape[1] != 4 or (e.size and e.max() >= len(heads)):
        raise ValueError('Descriptor or edge index outside compiled kernel domain')
    scores = _edge_scores(heads, tails, e, *predictor)
    valid = scores[:, 2] > 0
    frequencies = Counter(map(tuple, e))
    weights = np.asarray([1/frequencies[tuple(pair)] if quotient else 1. for pair in e])
    weights = weights[valid]
    n = float(weights.sum())
    means = scores[valid, :2]/scores[valid, 2:3]
    return dict(C=float(np.dot(weights, means[:, 0])/n) if n else None,
                K=float(np.dot(weights, means[:, 1])/n) if n else None,
                edges=int(valid.sum()), unique_edges=len({tuple(x) for x in e[valid]}),
                prefix_visits=int(scores[:, 2].sum()), active=int(scores[:, 3].sum()),
                eligible_edge_counts=[[int(pair[0]), int(pair[1]), n]
                    for pair, n in sorted(Counter(map(tuple, e[valid])).items())])


def classify_change(observed, reference, certificate=False):
    if certificate:
        if abs(observed) > 1e-11 or any(abs(x) > 1e-11 for x in reference):
            raise AssertionError('Certified inheritance must preserve the score under fixed weights')
        return 'certified-inheritance'
    if not reference:
        return 'unresolved'
    if abs(observed-math.fsum(reference)/len(reference)) <= 1e-12:
        return 'zero-net-contrast-unresolved'
    return 'mixed-change'
