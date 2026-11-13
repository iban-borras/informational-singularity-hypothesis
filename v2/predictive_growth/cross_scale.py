"""B6c segmented counts, unchanged B6b selection, and transfer accounting."""
import hashlib
import math

import numpy as np
from numba import njit

from . import dependency_grammar as grammar
from . import dependency_grammar_source as events
from . import finite_memory as memory
from .runtime import canonical


SCALES = tuple(range(20, 37, 2))
FIT_SCALES = (20, 22, 24)
STATES = (*memory.MODELS, 'MG')
CHANNELS = ('prediction', 'own_m0', 'own_f1', 'qa', 'local_m0', 'local_f1', 'local_family')
PARTITIONS = ('unknown-or-mixed', 'certified-unmatched', 'exact-indexed-copy')


def slots():
    return [dict(horizon=h, phase_quarters=p, ownership=o)
            for h in (16, 32) for p in range(4) for o in ('left', 'right')]


def slot_key(slot):
    return f'h{slot["horizon"]}-p{slot["phase_quarters"]}-{slot["ownership"]}'


def panel(slot, exponent):
    return events.panel_key(dict(slot, ell=1 << exponent))


def segmented_counts(segments, lengths=range(2, 33), guard=lambda: None):
    """Merge exact window records, never token streams; threshold AFTER pooling."""
    arrays = [grammar.tokens(a).astype(np.uint8) for a in segments]
    state = memory.base([])
    bases = [memory.base(a) for a in arrays]
    for name in ('unigram', 'transitions'):
        shape = (72,) if name == 'unigram' else (72, 72)
        state[name] = sum((np.asarray(s[name], np.int64) for s in bases),
                          np.zeros(shape, np.int64)).tolist()
    pool = []
    for k in lengths:
        guard()
        if not 2 <= k <= 32:
            raise ValueError('Context order outside 2..32')
        keys, counts, origins = [], [], []
        for sid, a in enumerate(arrays):
            if len(a) <= k:
                continue
            windows = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(a, k+1))
            unique, mass = np.unique(windows.view('V'+str(k+1)).ravel(), return_counts=True)
            keys.append(unique)
            counts.append(mass.astype(np.int64))
            origins.append(np.full(len(unique), sid, np.int16))
        if not keys:
            continue
        unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
        contribution = np.zeros((len(unique), len(arrays)), np.int64)
        np.add.at(contribution, (inverse, np.concatenate(origins)), np.concatenate(counts))
        total = contribution.sum(axis=1)
        records = unique.view(np.uint8).reshape(-1, k+1)
        starts, masses = memory._group(records, total, k)
        for group in np.flatnonzero(masses >= 4):
            lo, hi = int(starts[group]), int(starts[group+1])
            pool.append(dict(word=records[lo, :k].tolist(), mass=int(masses[group]),
                following=[[int(records[j, k]), int(total[j])] for j in range(lo, hi)],
                segment_mass=contribution[lo:hi].sum(axis=0).tolist()))
    return state, pool, bases


def fit(base, pool, name, budget, guard=lambda: None):
    """Isolated B6b selector with a supplied segmented base; old code is untouched."""
    if name not in memory.MODELS or budget not in grammar.BUDGETS:
        raise ValueError('Undeclared family/budget')
    state = dict(base)
    if len(canonical(state)) > budget:
        raise RuntimeError('Baseline exceeds retained-state ceiling')
    if name == 'F1':
        return state, []
    selected = [i for i, c in enumerate(pool) if name == 'S32' or len(c['word']) == int(name[1:])]
    selected.sort(key=lambda i: (-pool[i]['mass']*(len(pool[i]['word'])-1 if name == 'S32' else 1),
                                -len(pool[i]['word']) if name == 'S32' else 0, pool[i]['word']))
    body_size, context_count = len(canonical(dict(state, recognizer=[]))), 0
    trie, ledger = memory._TrieBound(), []
    for serial, i in enumerate(selected):
        if serial % 64 == 0:
            guard()
        c, counts = pool[i], [0]*72
        for a, n in c['following']:
            counts[a] = n
        entry = dict(word=c['word'], counts=counts)
        entry_bytes = len(canonical(entry))-1+int(context_count > 0)
        minimum, update = trie.trial(bytes(c['word']))
        lower, actual, accepted = body_size+entry_bytes+minimum-2, None, False
        if lower <= budget:
            rows = state['contexts']+[entry]
            trial = dict(state, contexts=rows, recognizer=grammar.recognizer([r['word'] for r in rows]))
            actual = len(canonical(trial))
            if lower > actual:
                raise AssertionError('Non-conservative trie cost bound')
            if actual <= budget:
                state, accepted = trial, True
                body_size += entry_bytes
                context_count += 1
                trie.accept(update)
        ledger.append(dict(candidate=i, retained=accepted, minimum_bytes=lower, trial_bytes=actual))
    memory.validate(state)
    return state, ledger


def compile_state(state):
    compiled = memory.compile_state(state)
    table = np.asarray(state['transitions'], np.float64)
    qa = np.empty((len(state['contexts']), 72), np.float64)
    for i, c in enumerate(state['contexts']):
        mass, last = sum(c['counts']), c['word'][-1]
        row = table[last]
        if mass < 4 or row.sum() < mass or np.any(np.asarray(c['counts']) > row):
            raise ValueError('Context following counts not contained in first-order row')
        qa[i] = (mass*row/row.sum()+8*compiled[1][last])/(mass+8)
    lengths = np.asarray([len(c['word']) for c in state['contexts']], np.int16)
    return compiled, qa, lengths


def trace(compiled, sequence):
    tables, qa, lengths = compiled
    a = grammar.tokens(sequence)
    old = grammar._losses(a, *tables, qa)
    ids = events.context_ids(a, tables[3], tables[4])
    used = np.zeros(len(a), np.int16)
    hit = ids >= 0
    used[hit] = lengths[ids[hit]]
    return old[:, [2, 0, 1, 3]], used


@njit(cache=True)
def copy_hits(train, train_tokens, target, target_tokens, ancestry, used):
    """Exact contiguous history+answer match, including scale-dependent labels."""
    hits = np.zeros(len(target), np.int16)
    starts = np.ascontiguousarray(train[:, 0])
    for i in range(128, len(target)):
        begin = i-max(1, int(used[i]))
        region = ancestry[i, 0]
        if not region:
            continue
        same_region = True
        for j in range(begin, i+1):
            if ancestry[j, 0] != region:
                same_region = False
                break
        if not same_region:
            continue
        candidate = np.searchsorted(starts, ancestry[begin, 1])
        while candidate < len(train) and starts[candidate] == ancestry[begin, 1]:
            equal = candidate+i-begin < len(train)
            if equal:
                for offset in range(i-begin+1):
                    j, k = begin+offset, candidate+offset
                    for col in range(4):
                        if train[k, col] != ancestry[j, col+1]:
                            equal = False
                    if (train[k, 4] != target[j, 4] or train[k, 5] != target[j, 5]
                            or train_tokens[k] != target_tokens[j]):
                        equal = False
                    if not equal:
                        break
            if equal:
                hits[i] += 1
            candidate += 1
    return hits


@njit(cache=True)
def regions(ancestry, used):
    out = np.zeros(len(ancestry), np.int8)
    for i in range(128, len(out)):
        kind = ancestry[i, 0]
        begin = i-max(1, int(used[i]))
        if kind:
            for j in range(begin, i):
                if ancestry[j, 0] != kind:
                    kind = 0
                    break
        out[i] = kind
    return out


def copy_diagnostics(training, target_events, target_tokens, ancestry, used):
    region = regions(ancestry, used)
    hits = np.zeros(len(used), np.int16)
    for train_events, train_tokens in training:
        hits += copy_hits(train_events, train_tokens, target_events, target_tokens, ancestry, used)
    partition = np.where(region == 0, 0, np.where(hits > 0, 2, 1)).astype(np.int8)
    return region, partition, hits


def sums(values, indices):
    return [math.fsum(values[indices, col].tolist()) for col in range(values.shape[1])]


def contrasts(total, n):
    if not n:
        return dict(loss_mean=None, A=None, G=None, K=None, E=None, D=None,
                    numerical_mean_tolerance=None, **{m+'_tolerance': None for m in ('loss_mean', 'A', 'G', 'K', 'E', 'D')})
    p, _, own, qa, _, local, family = total
    pairs = dict(A=(local, p), G=(own, p), K=(qa, p), E=(p, family), D=(own, local))
    tolerances = {m+'_tolerance': (2e-9+1e-12*(abs(a)+abs(b)))/n for m, (a, b) in pairs.items()}
    return dict(loss_mean=p/n, A=(local-p)/n, G=(own-p)/n, K=(qa-p)/n,
                E=(p-family)/n, D=(own-local)/n,
                numerical_mean_tolerance=tolerances['E_tolerance'],
                loss_mean_tolerance=(1e-9+1e-12*abs(p))/n, **tolerances)


def reduce(values, used, tokens, state, local_state, supports, copy, q):
    ix = memory.positions(len(tokens), q)
    n, total = len(ix), sums(values, ix)
    uni, table = np.asarray(state['unigram']), np.asarray(state['transitions'])
    known = uni[tokens[ix]] > 0
    transition_known = table[tokens[ix-1], tokens[ix]] > 0
    region, part, hits = copy
    diagnostic = dict(lengths=[], symbols=[], copy=[])
    for length in sorted(set(used[ix].tolist())):
        ids = ix[used[ix] == length]
        diagnostic['lengths'].append(dict(length=int(length), n=len(ids), sums=sums(values, ids)))
    for symbol in sorted(set(tokens[ix].tolist())):
        ids = ix[tokens[ix] == symbol]
        diagnostic['symbols'].append(dict(symbol=int(symbol), n=len(ids), sums=sums(values, ids)))
    for kind in range(3):
        for category in range(3):
            ids = ix[(region[ix] == kind) & (part[ix] == category)]
            diagnostic['copy'].append(dict(region=kind, category=PARTITIONS[category],
                                           n=len(ids), sums=sums(values, ids)))
    for ledger in diagnostic.values():
        if sum(r['n'] for r in ledger) != n or not np.allclose(
                np.sum([r['sums'] for r in ledger], axis=0) if ledger else np.zeros(7),
                total, rtol=1e-12, atol=1e-9):
            raise AssertionError('Diagnostic loss/count partition does not conserve totals')
    spans = supports[ix, 3]-supports[ix-np.maximum(used[ix], 1), 2]
    row = dict(q=q, n=n, **{name+'_sum': total[i] for i, name in enumerate(CHANNELS)},
        **contrasts(total, n), positions_sha256=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest().upper(),
        training_tokens=int(uni.sum()), target_tokens=len(tokens),
        sparse_training=bool(uni.sum() < 128), sparse_support=n < 1024,
        support_128=n >= 128, support_4096=n >= 4096,
        context_answers=int(np.count_nonzero(used[ix])), fallback_answers=int(np.count_nonzero(used[ix] == 0)),
        known_symbol_answers=int(known.sum()), known_transition_answers=int(transition_known.sum()),
        retained_bytes=len(canonical(state)), local_retained_bytes=len(canonical(local_state)),
        retained_contexts=len(state['contexts']),
        span_bits_min=int(spans.min()) if n else None, span_bits_max=int(spans.max()) if n else None,
        span_bits_quantiles=np.quantile(spans, [0, .25, .5, .75, 1]).tolist() if n else [],
        copy_matches=int(np.count_nonzero(hits[ix])), copy_multiple_matches=int(np.count_nonzero(hits[ix] > 1)),
        tail_tokens=len(tokens) % q, diagnostics=diagnostic)
    return row


def feature_inventory(a, sequence, exponent, meta):
    spans = a[:, 3]-a[:, 2]
    n = len(a)
    return dict(exponent=exponent, events=n, source_bits=meta['source_bits'],
        footprint_bits=int(spans.sum()), footprint_fraction=float(spans.sum()/meta['source_bits']) if meta['source_bits'] else None,
        rank_counts={str(int(k)): int(v) for k, v in zip(*np.unique(a[:, 4], return_counts=True))},
        token_counts=np.bincount(sequence, minlength=72).tolist(),
        span_bin_counts=np.bincount((sequence//2) % 6, minlength=6).tolist(),
        value_counts=np.bincount(sequence % 2, minlength=2).tolist(),
        cuts_counts={str(int(k)): int(v) for k, v in zip(*np.unique(a[:, 6], return_counts=True))},
        span_bits_quantiles=np.quantile(spans, [0, .25, .5, .75, 1]).tolist() if n else [],
        token_sha256=events.token_digest(sequence))


def synthetic(family, seed, exponent, split, n=32768):
    if family not in ('shared', 'specific', 'drift', 'copy') or seed not in range(1, 9):
        raise ValueError('Synthetic family/seed differs')
    namespace = ['B6c-v1', family, seed, exponent, split]
    if family == 'copy':
        namespace = ['B6c-v1', 'copy-dictionary', seed]
    material = hashlib.sha256(canonical(namespace)).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(material, 'big')))
    if family == 'drift':
        return (rng.random(n) < {20: 1/8, 22: 1/4, 24: 1/2, 26: 7/8}[exponent]).astype(np.uint8)
    if family == 'copy':
        blocks = rng.integers(0, 2, (8, 32), dtype=np.uint8)
        word = [0]
        for d in range(8):
            word = word+[d % 8]+word
        return np.resize(blocks[word].ravel(), n)
    a = rng.integers(0, 2, n, dtype=np.uint8)
    noise = rng.random(max(0, n-4)) < 1/8
    flip = family == 'specific' and exponent == 26
    for i in range(4, n):
        a[i] = a[i-4] ^ noise[i-4] ^ flip
    return a
