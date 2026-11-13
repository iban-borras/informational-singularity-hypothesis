"""B6d: frozen first-order log drift and anchor conditional-odds transport."""
import hashlib
import math

import numpy as np
from numba import njit

from . import cross_scale as previous
from . import finite_memory as memory
from .runtime import canonical


FORMULA = 'B6d-log-affine-residual-v1'
FAMILIES = ('constant', 'drift', 'memory', 'break')
CHANNELS = ('unchanged', 'anchor_f1', 'transport_f1', 'transport', 'transport_qa',
            'local_f1', 'local_family', 'local_mg', 'shared')
GAINS = dict(base_drift_gain=(1, 2), first_order_transport_gain=(0, 2), transport_gain=(0, 3), context_gain=(2, 3),
             qa_gain=(4, 3), A_T1=(5, 2), A_T2=(5, 3), E_U=(0, 6),
             E_T1=(2, 6), E_T2=(3, 6))


def bundle(anchor, reference, pair=(22, 24), targets=tuple(range(26, 37, 2)), routing=None):
    memory.validate(anchor)
    memory.validate(reference)
    result = dict(schema_version=1, formula=FORMULA, source_exponents=list(pair),
        target_exponents=list(targets), routing=dict(routing or {}), anchor=anchor,
        reference={k: reference[k] for k in ('unigram', 'transitions')})
    validate(result)
    return result


def validate(state):
    if (set(state) != {'schema_version', 'formula', 'source_exponents',
            'target_exponents', 'routing', 'anchor', 'reference'} or state['schema_version'] != 1
            or state['formula'] != FORMULA):
        raise ValueError('B6d serving schema differs')
    a, b = state['source_exponents']
    if type(a) is not int or type(b) is not int or a >= b:
        raise ValueError('Ordered source exponents required')
    targets = state['target_exponents']
    if not targets or len(set(targets)) != len(targets) or any(type(f) is not int for f in targets):
        raise ValueError('Target exponent domain differs')
    if not isinstance(state['routing'], dict):
        raise ValueError('Routing metadata must be serialized with the serving state')
    memory.validate(state['anchor'])
    ref = state['reference']
    if set(ref) != {'unigram', 'transitions'}:
        raise ValueError('Reference stores only prediction-relevant baseline counts')
    dummy = memory.base([])
    dummy.update(ref)
    memory.validate(dummy)
    return state


def log_normalize(weights):
    weights = np.asarray(weights, np.float64)
    if weights.shape[-1:] != (72,) or not np.isfinite(weights).all():
        raise ValueError('Invalid 72-way log weights')
    peak = np.max(weights, axis=-1, keepdims=True)
    out = weights-peak-np.log(np.exp(weights-peak).sum(axis=-1, keepdims=True))
    if not np.isfinite(out).all() or not np.allclose(np.exp(out).sum(axis=-1), 1., rtol=0, atol=1e-12):
        raise ValueError('Transport normalization failed')
    return np.ascontiguousarray(out)


def compile_state(state, target):
    validate(state)
    if target not in state['target_exponents']:
        raise ValueError('Undeclared target scale')
    a, b = state['source_exponents']
    delta = (target-b)/(b-a)
    anchor = state['anchor']
    (q0, qb, pg, goto, best), qa, lengths = previous.compile_state(anchor)
    ref = memory.base([])
    ref.update(state['reference'])
    r0, ra = memory.compile_state(ref)[:2]
    d0, d1 = np.log(q0)-np.log(r0), np.log(qb)-np.log(ra)
    t0, t1 = log_normalize(np.log(q0)+delta*d0), log_normalize(np.log(qb)+delta*d1)
    last = np.asarray([c['word'][-1] for c in anchor['contexts']], np.int64)
    tg = log_normalize(np.log(pg)+delta*d1[last]) if len(pg) else pg.copy()
    ta = log_normalize(np.log(qa)+delta*d1[last]) if len(qa) else qa.copy()
    return tuple(np.ascontiguousarray(x) for x in
        (np.log(q0), np.log(qb), np.log(pg), t0, t1, tg, ta, goto, best, lengths))


@njit(cache=True)
def _trace(tokens, l0, lb, lg, t0, t1, tg, ta, goto, best, lengths):
    losses = np.empty((len(tokens), 5), np.float64)
    used = np.zeros(len(tokens), np.int16)
    node = 0
    for i in range(len(tokens)):
        z, cid = tokens[i], best[node]
        base = l0[z] if i == 0 else lb[tokens[i-1], z]
        first = t0[z] if i == 0 else t1[tokens[i-1], z]
        p, transported, ablated = base, first, first
        if cid >= 0:
            p, transported, ablated = lg[cid, z], tg[cid, z], ta[cid, z]
            used[i] = lengths[cid]
        losses[i, 0], losses[i, 1] = -p/math.log(2.), -base/math.log(2.)
        losses[i, 2], losses[i, 3], losses[i, 4] = -first/math.log(2.), -transported/math.log(2.), -ablated/math.log(2.)
        node = goto[node, z]
    return losses, used


def trace(compiled, sequence):
    return _trace(memory.grammar.tokens(sequence), *compiled)


def synthetic(family, seed, exponent, split, n=32768):
    if family not in FAMILIES or seed not in range(1, 9) or exponent not in (20, 22, 24, 26):
        raise ValueError('Undeclared synthetic case')
    if split not in ('training', 'evaluation'):
        raise ValueError('Undeclared PRNG namespace')
    material = hashlib.sha256(canonical([FORMULA, family, seed, exponent, split])).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(material, 'big')))
    if family in ('constant', 'drift'):
        p = .5 if family == 'constant' else 1/(1+math.exp(-((exponent-24)/2)*math.log(3)))
        return (rng.random(n) < p).astype(np.uint8)
    bits = rng.integers(0, 2, n, dtype=np.uint8)
    noise = rng.random(max(0, n-4)) < 1/8
    return _lag4(bits, noise, family == 'break' and exponent == 26)


@njit(cache=True)
def _lag4(bits, noise, flip):
    for i in range(4, len(bits)):
        bits[i] = bits[i-4] ^ noise[i-4] ^ flip
    return bits


def totals(values, ix):
    return [math.fsum(values[ix, col].tolist()) for col in range(len(CHANNELS))]


def reduce(values, used, tokens, supports, ancestry, training, state, local, shared, q, copy=None, first_copy=None):
    if values.shape != (len(tokens), len(CHANNELS)) or not np.isfinite(values).all():
        raise ValueError('Malformed/nonfinite primitive loss ledger')
    ix = memory.positions(len(tokens), q)
    n, sums = len(ix), totals(values, ix)
    anchor = state['anchor']
    if copy is None:
        copy = previous.copy_diagnostics(training, supports, tokens, ancestry, used)
    if first_copy is None:
        first_copy = previous.copy_diagnostics(training, supports, tokens, ancestry, np.zeros_like(used))
    diagnostics = {}
    for label, (region, part, hits) in (('common_anchor_copy', copy), ('actual_first_order_copy', first_copy)):
        rows = []
        for kind in range(3):
            for category in range(3):
                ids = ix[(region[ix] == kind) & (part[ix] == category)]
                rows.append(dict(region=kind, category=previous.PARTITIONS[category],
                    n=len(ids), sums=totals(values, ids)))
        diagnostics[label] = rows
    for label, codes in (('used_lengths', used), ('symbols', tokens)):
        diagnostics[label] = [dict(code=int(k), n=len(ids), sums=totals(values, ids))
            for k in sorted(set(codes[ix].tolist())) for ids in [ix[codes[ix] == k]]]
    for rows in diagnostics.values():
        if sum(r['n'] for r in rows) != n or not np.allclose(
                np.sum([r['sums'] for r in rows], axis=0) if rows else np.zeros(len(CHANNELS)),
                sums, rtol=1e-12, atol=1e-9):
            raise AssertionError('Loss/count partition failed conservation')
    uni, table = np.asarray(anchor['unigram']), np.asarray(anchor['transitions'])
    ref_table = np.asarray(state['reference']['transitions'])
    spans = supports[ix, 3]-supports[ix-np.maximum(used[ix], 1), 2]
    return dict(q=q, n=n, sums=sums, channels=list(CHANNELS),
        contrasts={key: (sums[i]-sums[j])/n if n else None for key, (i, j) in GAINS.items()},
        positions_sha256=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest().upper(),
        target_tokens=len(tokens), context_answers=int(np.count_nonzero(used[ix])),
        fallback_answers=int(np.count_nonzero(used[ix] == 0)),
        known_symbols=int(np.count_nonzero(uni[tokens[ix]])),
        anchor_known_transitions=int(np.count_nonzero(table[tokens[ix-1], tokens[ix]])),
        reference_known_transitions=int(np.count_nonzero(ref_table[tokens[ix-1], tokens[ix]])),
        adequate_support=n >= 1024, tail_tokens=len(tokens) % q,
        serving_bytes=len(canonical(state)), anchor_bytes=len(canonical(anchor)),
        local_bytes=len(canonical(local)), shared_bytes=len(canonical(shared)),
        span_bits_min=int(spans.min()) if n else None, span_bits_max=int(spans.max()) if n else None,
        common_copy_matches=int(np.count_nonzero(copy[2][ix])),
        first_order_copy_matches=int(np.count_nonzero(first_copy[2][ix])),
        actual_history=dict(unchanged='anchor', anchor_f1='one', transport_f1='one',
                            transport='anchor', transport_qa='anchor'), diagnostics=diagnostics)


def activity(family, seed, rows):
    checks = []
    for r in rows:
        if r['target_scale'] != 26 or r['q'] != 1:
            continue
        keys = ('base_drift_gain',) if family == 'drift' and r['model'] == 'F1' and r['budget_bytes'] == 262144 else (
            ('context_gain', 'qa_gain') if family == 'memory' and r['model'] == 'F4' and r['budget_bytes'] == 262144 else ())
        for key in keys:
            value = r['contrasts'][key]
            checks.append(dict(family=family, seed=seed, metric=key, value=value,
                               threshold=.05, passed=value >= .05))
    return checks
