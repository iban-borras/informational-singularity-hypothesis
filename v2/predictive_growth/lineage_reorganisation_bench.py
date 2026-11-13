"""B6f synthetic inputs, capability cases and bounded resource profiles only."""
import hashlib
import io
import math
from collections import Counter
from pathlib import Path
import time

import numpy as np

from . import finite_memory as memory
from . import lineage_reorganisation as core
from . import ordered_composition as forest
from .runtime import atomic, read, replace, sha, Budget


KINDS = ('literal_copy', 'copy_multiplicity', 'phase_shift', 'piece_order',
         'active_order', 'flat_order', 'gap_barrier', 'certified_other',
         'occupancy_only', 'residual_change', 'sparse_coarse', 'balanced_change')
PROFILE_SIZES = (2**14, 2**18, 2**20)


def save_arrays(path, **arrays):
    out = io.BytesIO()
    np.savez(out, **arrays)
    atomic(path, out.getvalue())


def seed_for(key, purpose):
    return int.from_bytes(hashlib.sha256(f'B6f-v1/{key}/{purpose}'.encode()).digest()[:16], 'little')


def literal_events(raw, horizon=3, ell=None):
    tree = forest.Trace()
    root = tree.from_text(raw)
    result = tree.advance(root, horizon)
    cuts = (list(range(1, len(raw))) if ell is None else
            [tree.bit_cut(root, i, 'right') for i in range(ell, tree.nodes[root].summary.bits, ell)])
    return [list(e) for e in tree.events(result, cuts)]


def input_case(kind, seed):
    rng = np.random.Generator(np.random.PCG64(seed_for(f'{kind}-{seed}', 'inputs')))
    n = 64
    a = [1, 0, 0]
    offset = (seed-1) % 7
    for i in range(3, n*8+offset):
        a.append(a[i-1] ^ a[i-3])
    low = np.asarray(a[offset:offset+n*8], np.uint8)
    if seed >= 3:
        low = 1-low
    high = low.copy()
    if kind == 'flat_order':
        low[:] = high[:] = 0
    if kind == 'residual_change':
        high[::7] = 2
    pieces = [dict(length_bits=4*2**30, low=low[i*8:(i+1)*8].tolist(),
                   high=high[i*8:(i+1)*8].tolist()) for i in range(n)]
    if kind == 'sparse_coarse':
        for i, p in enumerate(pieces):
            p['high'] = [] if i % 3 else p['high'][:1]
    if kind == 'gap_barrier':
        pieces[3]['head_available'] = False
        pieces[7]['tail_available'] = False
    source_runs = [list(range(n))]
    target_runs = [list(range(n))]
    if kind in ('literal_copy', 'active_order', 'copy_multiplicity'):
        target_runs *= 4 if kind == 'copy_multiplicity' else 2
    if kind in ('piece_order', 'residual_change'):
        target_runs = [list(reversed(range(n)))]
    if kind == 'gap_barrier':
        target_runs = [list(range(10))+[-1]+list(range(11, n))]
    sequences = [low.copy(), high.copy(), low.copy(), high.copy()]
    if kind == 'residual_change':
        sequences[3][1::5] = 3
    if kind == 'occupancy_only':
        sequences[2], sequences[3] = np.tile(low, 2), np.tile(high, 2)
    segments = [np.zeros(len(x), np.int64) for x in sequences]
    if kind == 'gap_barrier':
        for s in segments:
            s[100] = -1
            s[101:] = 1
    raw = '(00)'*8 if kind == 'phase_shift' else ''.join(
        '('*r+''.join(map(str, rng.integers(0, 2, 2+i % 3)))+')'*r
        for i, r in enumerate((1, 2, 3, 1, 2, 3, 1, 2)))
    certificate = (dict(operation='bit-complement', parent_raw=raw,
                        output_raw=raw.translate(str.maketrans('01', '10')))
                   if kind == 'certified_other' else None)
    target_raw = raw+'1'+raw+(certificate['output_raw'] if certificate else '(00)(11)(01)')
    ell = 4 if kind == 'phase_shift' else None
    se, te = literal_events(raw, ell=ell), literal_events(target_raw, ell=ell)
    ancestry, other = [], []
    chars, bits = len(raw), sum(c in '01' for c in raw)
    for e in te:
        if e[1] <= chars:
            ancestry.append([1, *e[:4]])
        elif chars+1 <= e[0] and e[1] <= 2*chars+1:
            ancestry.append([2, e[0]-chars-1, e[1]-chars-1, e[2]-bits-1, e[3]-bits-1])
        else:
            ancestry.append([0, -1, -1, -1, -1])
        other.append(kind == 'certified_other' and ancestry[-1][0] == 0)
    return dict(kind=kind, seed=seed, pieces=pieces, source_runs=source_runs,
        target_runs=target_runs, sequences=[x.tolist() for x in sequences],
        segments=[s.tolist() for s in segments], source_raw=raw, target_raw=target_raw,
        horizon=3, ell=ell, source_events=se, target_events=te, ancestry=ancestry,
        certified_other=other, other_certificate=certificate,
        reference_seed=seed_for(f'{kind}-{seed}', 'references'))


def reference_orders(data, replicas):
    groups = core.permutation_classes(data['pieces'], data['target_runs'])
    return list(core.permutation_maps(groups, data['reference_seed'], replicas))


def analytic_controls():
    matrix = np.zeros((4, 4))
    for a, b, v in ((0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 2, 0), (2, 1, 2), (1, 3, 4)):
        matrix[a, b] = v
    before, after = [[0, 1, 2, 3]], [[0, 2, 1, 3]]
    def value(runs):
        return float(np.mean([matrix[a, b] for a, b in core.edges(runs)]))
    ds = [value(core.remap(after, p))-value(core.remap(before, p))
          for p in core.permutation_maps([[0, 1, 2, 3]], 0)]
    change = value(after)-value(before)
    ledger = core.edge_ledger(before, after)
    # Occupancy can change with an unchanged, uniform continuation law.
    r = []
    for mass in (10, 100):
        table = dict(order=2, keys=np.arange(72, dtype=np.uint32), counts=np.full(72, mass))
        base = dict(order=1, keys=np.arange(72, dtype=np.uint32), counts=np.full(72, 2*mass))
        r.append(core.residual(table, base, [0])[0])
    return dict(balanced=dict(observed=change, reference=ds, ledger=ledger,
        status=core.classify_change(change, ds, ledger['inherited_certificate'])),
        occupancy_zero_residual=bool(np.array_equal(r[0], r[1]) and np.all(r[0] == 0)))


def run_case(folder, data, replicas=127, guard=lambda: None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder/'case.json', dict(data, replicas=replicas))
    sequences = [np.asarray(x, np.uint8) for x in data['sequences']]
    segments = [np.asarray(x, np.int64) for x in data['segments']]
    tables, arrays = {}, {}
    for k in core.ORDERS:
        for i, (a, s) in enumerate(zip(sequences, segments)):
            guard()
            t = tables[i, k] = core.counts(a, k, s)
            for name in ('keys', 'counts', 'positions'):
                arrays[f'{i}-{k}-{name}'] = t[name]
    save_arrays(folder/'counts.npz', **arrays)
    drift = {str(k): core.cartography([tables[i, k] for i in range(4)],
             [tables[i, 1] for i in range(4)], guard) for k in core.ORDERS}
    atomic(folder/'cartography.json', drift)
    se = np.asarray(data['source_events'], np.int64).reshape(-1, 6)
    te = np.asarray(data['target_events'], np.int64).reshape(-1, 6)
    ancestry = np.asarray(data['ancestry'], np.int64).reshape(-1, 5)
    matches = core.match_preimages(se, te, ancestry)
    literal_tokens = te[:, 5].astype(np.uint8)
    parts = {str(k): core.partition(literal_tokens, ancestry, matches, k,
             certified_other=data['certified_other'])['counts'] for k in core.ORDERS}
    groups = core.permutation_classes(data['pieces'], data['target_runs'])
    maps = reference_orders(data, replicas)
    atomic(folder/'permutations.json', dict(classes=groups, maps=maps))
    ledger = core.edge_ledger(data['source_runs'], data['target_runs'])
    order_rows = []
    for view in ('low', 'high'):
        heads, tails = core.descriptors(data['pieces'], view)
        training = np.asarray([z for p in data['pieces'] for z in p[view]], np.uint8)
        pool = memory.candidates(training, (3, 4), guard)
        for k in (3, 4):
            for budget in (65536, 262144):
                state, _ = memory.fit(training, pool, f'F{k}', budget, guard)
                name = f'{view}-F{k}-{budget}'
                atomic(folder/(name+'.json'), state)
                predictor = core.compiled_predictor(state)
                for quotient in (False, True):
                    observed = [core.order_score(heads, tails, r, predictor, quotient)
                                for r in (data['source_runs'], data['target_runs'])]
                    references = []
                    for mapping in maps:
                        guard()
                        pair = [core.order_score(heads, tails, core.remap(r, mapping), predictor, quotient)
                                for r in (data['source_runs'], data['target_runs'])]
                        references.append(pair)
                    row = dict(view=view, model=f'F{k}', budget=budget, quotient=quotient,
                               observed=observed, references=references)
                    for channel in ('C', 'K'):
                        delta = (observed[1][channel]-observed[0][channel]
                                 if all(x[channel] is not None for x in observed) else None)
                        ds = [p[1][channel]-p[0][channel] for p in references
                              if all(x[channel] is not None for x in p)]
                        # The certificate also requires the eligible edge multiset, not a scalar tie.
                        eligible_same = bool(observed[0]['edges'] and observed[1]['edges'])
                        row[channel] = dict(observed_delta=delta, reference_deltas=ds,
                            double_contrast=delta-math.fsum(ds)/len(ds) if delta is not None and ds else None,
                            reference_range=[min(ds), max(ds)] if ds else None,
                            distinct_reference_deltas=len({round(x, 12) for x in ds}),
                            status=core.classify_change(delta, ds, ledger['inherited_certificate'] and eligible_same)
                                if delta is not None else 'missing')
                    order_rows.append(row)
    analytic = analytic_controls()
    checks = dict(partition_conservation=all(sum(parts[str(k)]) == max(0, len(te)-k) for k in core.ORDERS),
                  compensated_change_not_inherited=analytic['balanced']['status'] == 'zero-net-contrast-unresolved'
                      and analytic['balanced']['ledger']['n_edges_changed_known'] > 0,
                  occupancy_separation=analytic['occupancy_zero_residual'])
    checks['literal_copy_payloads_equal'] = all(
        data['source_raw'][a[1]:a[2]] == data['target_raw'][e[0]:e[1]]
        for a, e in zip(data['ancestry'], data['target_events']) if a[0])
    def inventories(runs):
        return Counter(i for run in runs for i in run)
    checks['coupled_inventories_preserved'] = all(inventories(core.remap(r, m)) == inventories(r)
        for m in maps for r in (data['source_runs'], data['target_runs']))
    if data['kind'] in ('literal_copy', 'copy_multiplicity', 'active_order'):
        checks['inheritance_zero'] = all(r[c]['status'] in ('certified-inheritance', 'missing')
                                       for r in order_rows for c in ('C', 'K'))
    if data['kind'] == 'active_order':
        active = next(r for r in order_rows if (r['view'], r['model'], r['budget'], r['quotient']) == ('low', 'F3', 65536, False))
        checks['active_continuation'] = all(active['observed'][0][c] > .01 and
            active['observed'][0][c]-math.fsum(p[0][c] for p in active['references'])/len(maps) > .01 for c in ('C', 'K'))
    if data['kind'] == 'phase_shift':
        checks['selection_censoring_visible'] = bool(np.any((ancestry[:, 0] > 0) & (matches < 0)))
    if data['kind'] == 'certified_other':
        checks['other_not_unknown'] = parts['1'][2] > 0
    if data['kind'] == 'piece_order':
        checks['changed_edges_visible'] = ledger['n_edges_changed_known'] > 0
        checks['changed_order_detected'] = any(abs(r[c]['observed_delta'] or 0) > .01
                                               for r in order_rows for c in ('C', 'K'))
    if data['kind'] == 'residual_change':
        checks['residual_change_visible'] = any(r['interaction'] is not None and
            max(map(abs, r['interaction'])) > .01 for d in drift.values() for r in d['rows'])
    if data['kind'] == 'gap_barrier':
        checks['barrier_censors_words'] = len(tables[0, 4]['positions']) < len(sequences[0])-4
        checks['unknown_edge_visible'] = ledger['n_edges_unknown'] > 0
    if data['kind'] == 'flat_order':
        checks['flat_reference_visible'] = all(max(p[0]['C'] for p in r['references'])-
            min(p[0]['C'] for p in r['references']) <= 1e-12 for r in order_rows)
    if data['kind'] == 'sparse_coarse':
        checks['coarse_sparse_visible'] = all(r['observed'][0]['prefix_visits'] < 128
                                             for r in order_rows if r['view'] == 'high')
    result = dict(kind=data['kind'], seed=data['seed'], matches=matches.tolist(), partitions=parts,
        ledger=ledger, order_rows=order_rows, analytic=analytic, checks=checks, passed=all(checks.values()),
        mobility=dict(distinct_maps=len({tuple(m) for m in maps}), references=len(maps),
            movable_pieces=sum(len(g) for g in groups if len(g) > 1),
            moved_instances=[sum(i != x for i, x in enumerate(m)) for m in maps]),
        snapshot_reads=0, synthetic_only=True, cartography_rows=sum(len(d['rows']) for d in drift.values()))
    atomic(folder/'result.json', result)
    return dict(passed=result['passed'], checks=checks, order_rows=len(order_rows),
                reference_pairs=sum(len(r['references']) for r in order_rows), cartography_rows=result['cartography_rows'])


def run_profile(folder, n, seed, guard=lambda: None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(seed_for(f'profile-{n}-{seed}', 'inputs')))
    a = rng.integers(0, 72, size=n, dtype=np.uint8)
    segments = np.arange(n, dtype=np.int64)//8192
    save_arrays(folder/'input.npz', tokens=a, segments=segments)
    profiles = []
    base = core.counts(a, 1, segments)
    for k in core.ORDERS:
        guard()
        started = time.monotonic()
        t = core.counts(a, k, segments)
        save_arrays(folder/f'counts-{k}.npz', **{p: t[p] for p in ('keys', 'counts', 'positions')})
        cs, masses = core.context_masses(t)
        r, m = core.residual(t, base, cs[:256])
        profiles.append(dict(order=k, contexts=len(cs), words=len(t['keys']), visits=int(masses.sum()),
            seconds=time.monotonic()-started, allocated_array_bytes=sum(t[p].nbytes for p in ('keys', 'counts', 'positions')),
            max_dense_batch=list(r.shape), residual=r.tolist(), masses=m.tolist()))
        del t, r
    result = dict(n=n, seed=seed, profiles=profiles, synthetic_only=True, snapshot_reads=0, passed=True)
    atomic(folder/'result.json', result)
    return dict(passed=True, tokens=n, orders=4, max_dense_rows=256)


def checkpoint(folder, identity, key):
    folder = Path(folder)
    if not (folder/'checkpoint.json').exists():
        return None
    value = read(folder/'checkpoint.json')
    actual = {p.name for p in folder.iterdir() if p.is_file() and p.name != 'checkpoint.json'}
    if value['identity'] != identity or value['key'] != key or actual != set(value['artifacts']):
        raise ValueError('Synthetic checkpoint identity/inventory differs')
    if any(sha(folder/name) != expected for name, expected in value['artifacts'].items()):
        raise ValueError('Synthetic checkpoint member differs')
    return value['payload']


def worker(task):
    folder = Path(task['folder'])
    if checkpoint(folder, task['identity'], task['key']) is not None:
        return task['key']
    folder.mkdir(parents=True, exist_ok=True)
    stale = sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith('.partial'))
    if stale:
        run = folder.resolve().parents[1]
        saved = []
        for p in stale:
            target = run/'interrupted'/task['key']/(p.name+'.interrupted')
            if folder.resolve() not in p.resolve().parents or run not in target.resolve().parents or target.exists():
                raise ValueError('Interrupted temporary escaped the owned run')
            target.parent.mkdir(parents=True, exist_ok=True)
            replace(p, target)
            saved.append(str(target.relative_to(run)))
        atomic(folder/'restart_receipt.json', dict(preserved_temporaries=saved))
    clock = Budget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if task['kind'] == 'profile':
        payload = run_profile(folder, task['n'], task['seed'], clock.sample)
    else:
        payload = run_case(folder, input_case(task['kind'], task['seed']), guard=clock.sample)
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    files = [p for p in folder.iterdir() if p.is_file() and p.name != 'checkpoint.json']
    if any(p.name.endswith('.partial') for p in files):
        raise ValueError('Unfinished atomic file remains; preserve and inspect it')
    atomic(folder/'checkpoint.json', dict(identity=task['identity'], key=task['key'], payload=payload,
           artifacts={p.name: sha(p) for p in sorted(files)}))
    return task['key']
