"""B6e: substitute a frozen target-scale source base, not a scale forecast."""
import math

import numpy as np

from . import cross_scale as previous
from . import finite_memory as memory
from . import scale_transport as transport
from .runtime import digest


FORMULA = 'B6e-source-local-base-frozen-residual-v1'
CHANNELS = (*transport.CHANNELS, 'qstar', 'pstar', 'qastar')
GAINS = dict(transport.GAINS, Cstar=(9, 10), Kstar=(11, 10),
             Delta_base=(3, 10), Estar=(10, 6), Dstar=(9, 5), Astar=(5, 10))


def baseline(state):
    memory.validate(state)
    return {k: state[k] for k in ('unigram', 'transitions')}


def bundle(anchor, bases, exponent=24, routing=None):
    result = dict(schema_version=1, formula=FORMULA, anchor=anchor,
        anchor_exponent=exponent, target_bases={str(e): baseline(s) for e, s in bases.items()},
        routing=dict(routing or {}))
    return validate(result)


def validate(state):
    if (set(state) != {'schema_version', 'formula', 'anchor', 'anchor_exponent', 'target_bases', 'routing'}
            or state['schema_version'] != 1 or state['formula'] != FORMULA
            or type(state['anchor_exponent']) is not int or not isinstance(state['routing'], dict)
            or not isinstance(state['target_bases'], dict) or not state['target_bases']):
        raise ValueError('B6e serving schema differs')
    memory.validate(state['anchor'])
    for exponent, counts in state['target_bases'].items():
        if str(int(exponent)) != exponent or set(counts) != {'unigram', 'transitions'}:
            raise ValueError('B6e target base domain differs')
        memory.validate(dict(memory.base([]), **counts))
    return state


def compile_state(state, target):
    validate(state)
    anchor = state['anchor']
    (q0, qb, pg, goto, best), qa, lengths = previous.compile_state(anchor)
    counts = state['target_bases'][str(target)]
    star0, star1 = memory.compile_state(dict(memory.base([]), **counts))[:2]
    last = np.asarray([c['word'][-1] for c in anchor['contexts']], np.int64)
    change = np.log(star1)-np.log(qb)
    pstar = transport.log_normalize(np.log(pg)+change[last]) if len(pg) else pg.copy()
    qastar = transport.log_normalize(np.log(qa)+change[last]) if len(qa) else qa.copy()
    # Reuse the audited forward recognizer/trace; only its supplied tables change.
    return tuple(np.ascontiguousarray(a) for a in
        (np.log(q0), np.log(qb), np.log(pg), np.log(star0), np.log(star1),
         pstar, qastar, goto, best, lengths))


def trace(compiled, sequence):
    losses, used = transport.trace(compiled, sequence)
    return np.ascontiguousarray(losses[:, 2:5]), used


def witness_state():
    anchor = memory.base([])
    anchor['unigram'][:2] = [128, 128]
    for row in anchor['transitions'][:2]:
        row[:2] = [64, 64]
    counts = [64]+[0]*71
    anchor['contexts'] = [dict(word=[0, 0], counts=counts)]
    anchor['recognizer'] = memory.grammar.recognizer([b'\0\0'])
    return anchor


def witnesses():
    anchor = witness_state()
    compiled = compile_state(bundle(anchor, {26: anchor}), 26)
    active, _ = trace(compiled, np.zeros(256, np.uint8))
    adverse, _ = trace(compiled, np.resize(np.array([0, 0, 1], np.uint8), 256))
    empty = memory.base([])
    zero, _ = trace(compile_state(bundle(empty, {26: anchor}), 26), np.zeros(256, np.uint8))
    values = (np.mean(active[128:, 0]-active[128:, 1]),
              np.mean(active[128:, 2]-active[128:, 1]),
              np.mean(adverse[128:, 0]-adverse[128:, 1]),
              np.max(np.abs(zero[:, 0]-zero[:, 1])))
    return [dict(name=name, value=float(v), threshold=t, passed=bool(ok))
        for name, v, t, ok in zip(('active_Cstar', 'active_Kstar', 'adverse_Cstar', 'zero_residual'),
            values, (.05, .05, -.05, 1e-11),
            (values[0] >= .05, values[1] >= .05, values[2] <= -.05, values[3] <= 1e-11))]


def extend(row, original, extra, used, target, supports, state, copy, first_copy):
    if (original.shape != (len(target), 9) or extra.shape != (len(target), 3)
            or not np.isfinite(extra).all()
            or not np.allclose(extra[:, 0], original[:, 5], rtol=1e-12, atol=1e-11)):
        raise ValueError('Qstar must equal the supplied local F1 on identical positions')
    ix = memory.positions(len(target), row['q'])
    def sums(ids):
        return [math.fsum(extra[ids, j].tolist()) for j in range(3)]
    diagnostics = {}
    for label, (region, part, _) in (('common_anchor_copy', copy), ('actual_first_order_copy', first_copy)):
        diagnostics[label] = [dict(r, sums=r['sums']+sums(ix[(region[ix] == k) & (part[ix] == c)]))
            for r, (k, c) in zip(row['diagnostics'][label], ((k, c) for k in range(3) for c in range(3)))]
    for label, codes in (('used_lengths', used), ('symbols', target)):
        diagnostics[label] = [dict(r, sums=r['sums']+sums(ix[codes[ix] == r['code']]))
                              for r in row['diagnostics'][label]]
    total = row['sums']+sums(ix)
    for group in diagnostics.values():
        if (sum(r['n'] for r in group) != len(ix) or not np.allclose(
                np.sum([r['sums'] for r in group], axis=0) if group else np.zeros(12), total,
                rtol=1e-12, atol=1e-9)):
            raise ValueError('B6e partition conservation failed')
    result = dict(row, channels=list(CHANNELS), sums=total, diagnostics=diagnostics,
        contrasts={k: (total[a]-total[b])/len(ix) if len(ix) else None for k, (a, b) in GAINS.items()},
        predecessor_bundle_sha256=row['bundle_sha256'], bundle_sha256=digest(state),
        serving_bytes=len(memory.grammar.canonical(state)),
        actual_history=dict(row['actual_history'], qstar='one', pstar='anchor', qastar='anchor'))
    base = state['target_bases'][str(row['target_scale'])]
    result.update(target_serving_bytes=len(memory.grammar.canonical(dict(state,
        target_bases={str(row['target_scale']): base}))), supplied_base_bytes=len(memory.grammar.canonical(base)),
        qstar_known_symbols=int(np.count_nonzero(np.asarray(base['unigram'])[target[ix]])),
        qstar_known_transitions=int(np.count_nonzero(np.asarray(base['transitions'])[target[ix-1], target[ix]])))
    return result
