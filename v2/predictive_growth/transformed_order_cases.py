"""Small, explicit B6g capability fixtures; no HSI data paths."""
import numpy as np

from . import finite_memory as memory
from . import interval_provenance as interval
from . import operation_state_graph as graph
from . import transformed_order as core


KINDS = ('exact-copy', 'changed-order', 'nested-collapse', 'seam', 'literal-alias',
         'unknown', 'overlapping-parents', 'immobile', 'flat', 'large-coordinate', 'hybrid')


def word(g, text):
    return g.join(g.add(graph.OPEN if c == '(' else graph.CLOSE) if c in '()'
                  else g.add(graph.RUN, (1, int(c))) for c in text)


def build(kind, seed):
    if kind not in KINDS or not isinstance(seed, int):
        raise ValueError('Unknown B6g synthetic case')
    n = 40
    units = ['(('+''.join(str((i+j*j+j//3) % 2) for j in range(16))+'))' for i in range(n)]
    p = interval.Demand()
    root = word(p.g, ''.join(units))
    base = 2**32+19 if kind == 'large-coordinate' else 0
    source = p.source(root, 'synthetic/B23', base, base)
    views = [p.slice(source, i*20, (i+1)*20) for i in range(n)]
    # Controlled descriptor words, not claims about HSI's operational events.
    symbols = [[(i+j) % 4 for j in range(12)] for i in range(n)]
    if kind == 'flat':
        symbols = [[0]*12 for _ in range(n)]
    targets = [(i, views[i], False) for i in range(n)]
    if kind in ('exact-copy', 'large-coordinate', 'flat'):
        targets *= 2
    elif kind == 'changed-order':
        targets = [targets[(seed-i) % n] for i in range(n)]
    elif kind in ('nested-collapse', 'hybrid'):
        targets = [(i, p.prune(p.prune(views[i], 'P1'), 'P2'), False)
                   if kind == 'nested-collapse' else (i, p.hybrid(views[i], (40, 12, 2), 'H1'), False)
                   for i in range(n)]
    elif kind == 'seam':
        targets = [(i, p.concat(p.slice(views[i], 0, 10), p.slice(views[(i+1) % n], 10, 20)), False)
                   for i in range(n)]
    elif kind == 'literal-alias':
        literal = p.literal('1', 'synthetic/state')
        targets = [(i, p.concat(views[i], literal), False) for i in range(n)]
    elif kind == 'unknown':
        targets[7] = (7, p.unknown(views[7], 'fixture-unresolved'), False)
    elif kind == 'overlapping-parents':
        targets = [(i, p.slice(source, max(0, i*20-1), min(n*20, (i+1)*20+1)), False) for i in range(n)]
    elif kind == 'immobile':
        targets = [(i, source, False) for i in range(n)]
    q, pieces = core.Queries(p), []

    def piece(track, pos, view, label, barrier):
        cert = q.certificate(view, 0, p.size(view))
        # Noncopy fixtures deliberately alter descriptors; they are independent
        # controlled inputs used to test the reference, not synthetic HSI fits.
        seq = symbols[label]
        if cert['physical_class'] == 'A':
            seq = [(x+label//4) % 4 for x in seq]
        result = dict(track=track, position=pos, bits=p.g.summaries[p.views[view].content].bits,
                      barrier_before=barrier, certificate=cert)
        for scale in ('low', 'high'):
            values = seq if scale == 'low' else seq[::2]+seq[1::2]
            result[scale] = dict(head=values[:4], tail=values[-4:])
        if kind == 'unknown' and label == 7 and track == 1:
            result['low']['head'] = [-1]*4
        return result

    pieces.extend(piece(0, i, v, i, i == 0) for i, v in enumerate(views))
    pieces.extend(piece(1, j, v, i, j == 0 or (j % n == 0 and len(targets) > n))
                  for j, (i, v, _) in enumerate(targets))
    all_symbols = np.asarray([v for seq in symbols for v in seq], np.int64)
    pool = memory.candidates(all_symbols, lengths=(3, 4))
    states = {name: memory.fit(all_symbols, pool, name, 65536)[0] for name in ('F3', 'F4')}
    bundle = core.bundle_maps(pieces, core.seed_for(kind, seed))
    scored = {name: core.score(pieces, bundle['maps'], state) for name, state in states.items()}
    diag = {name: core.diagnostics(pieces, bundle, rows) for name, rows in scored.items()}
    event_view = views[0]
    event = [0, 20, 0, 16, 2, 0]
    response = core.certify_event(p, event_view, event)
    return p.encode([source, *[v for _, v, _ in targets]]), dict(
        schema=core.SCHEMA, kind=kind, seed=seed, pieces=pieces, bundle=bundle,
        states=states, scores=scored, diagnostics=diag, response=dict(view=event_view, event=event, result=response),
        descriptor_scope='controlled-synthetic-inputs-not-HSI-operational-events',
        weighting='visits; ancestral-edge-family ledger not implemented for HSI')
