"""B6f saved-event adapter. No generator, snapshot reader, or predictor fitting."""
from collections import Counter, defaultdict
import hashlib
import io
import math
from pathlib import Path
import uuid
import zipfile

import numpy as np

from . import dependency_grammar_source as saved
from . import lineage_reorganisation as core
from .runtime import atomic, digest, read, replace, sha


SCALES = tuple(range(20, 37, 2))
PAIRS = tuple(sorted(set(zip(SCALES, SCALES[1:])) | {(24, f) for f in SCALES if f > 24}))
WEIGHTS = ('visits', 'ancestral-family', 'response-length')
LENSES = ('native', 'comparable-preimage')
MODELS = ('F3', 'F4')
BUDGETS = (65536, 262144)


def cells():
    return [dict(horizon=h, phase_quarters=p, ownership=o, low=g, high=f)
            for h in (16, 32) for p in range(4) for o in ('left', 'right') for g, f in PAIRS]


def cell_key(cell):
    return f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'


def panel(cell, f):
    return dict(horizon=cell['horizon'], phase_quarters=cell['phase_quarters'],
                ownership=cell['ownership'], ell=1 << f)


def blob_rows(a):
    a = np.ascontiguousarray(a, dtype='<i8')
    return a.view('V'+str(a.shape[1]*8)).reshape(-1)


def shared_indices(a, b):
    _, ia, ib = np.intersect1d(blob_rows(a[:, :6]), blob_rows(b[:, :6]), return_indices=True)
    return ia.astype(np.int64), ib.astype(np.int64)


def origin_ids(events):
    lengths = [len(a) for a in events]
    a = np.concatenate([blob_rows(x[:, :6]) for x in events])
    _, ids = np.unique(a, return_inverse=True)
    return np.split(ids.astype(np.int64), np.cumsum(lengths)[:-1])


def select_table(tokens, k, mask=None, eligible=None):
    segments = np.zeros(len(tokens), np.int64)
    if mask is not None:
        segments[~mask] = -1
    keys, pos = core.word_keys(tokens, k, segments)
    if eligible is not None:
        keep = eligible[pos]
        keys, pos = keys[keep], pos[keep]
    unique, counts = np.unique(keys, return_counts=True)
    return dict(order=k, keys=unique, counts=counts.astype(np.int64), positions=pos)


def source_weights(events, tokens, tables, k, ids):
    words, response_lengths, contexts = [], [], []
    for e, a, t, origins in zip(events, tokens, tables, ids):
        pos = t['positions']
        keys, pp = core.word_keys(a, k)
        if not np.array_equal(pos, pp):
            raise ValueError('Source weights require frozen native positions')
        contexts.append(keys.astype(np.int64)//72)
        response_lengths.append((e[pos, 3]-e[pos, 2]).astype(float))
        w = (np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(origins, k+1)[pos-k])
             if len(origins) > k else np.empty((0, k+1), np.int64))
        words.append(w.view('V'+str(8*(k+1))).reshape(-1))
    lengths = [len(w) for w in words]
    _, inverse, multiplicity = np.unique(np.concatenate(words), return_inverse=True, return_counts=True)
    families = np.split(1./multiplicity[inverse], np.cumsum(lengths)[:-1])
    cs = np.intersect1d(*[np.unique(c) for c in contexts])
    weights = np.zeros((len(cs), 3), float)
    for c, mass, family in zip(contexts, response_lengths, families):
        unique, ix = np.unique(c, return_inverse=True)
        for j, w in enumerate((np.ones(len(c)), family, mass)):
            values = np.bincount(ix, weights=w, minlength=len(unique))
            weights[:, j] += values[np.searchsorted(unique, cs)]
    return cs, weights


def geometry(events, ell, source_bits):
    n = (source_bits+ell-1)//ell
    heads = np.full((n, 4), -1, np.int16)
    tails = heads.copy()
    first = events[:, 2]//ell
    last = (events[:, 3]-1)//ell
    inside = first == last
    assignment = np.where(inside, first, -1).astype(np.int64)
    hd, td = np.zeros(n+1, np.int64), np.zeros(n+1, np.int64)
    cross = ~inside
    np.add.at(hd, first[cross]+1, 1)
    np.add.at(hd, last[cross]+1, -1)
    np.add.at(td, first[cross], 1)
    np.add.at(td, last[cross], -1)
    head_blocked, tail_blocked = np.cumsum(hd)[:n] > 0, np.cumsum(td)[:n] > 0
    # Coordinate products exceed 32 bits even when piece indices do not.
    return dict(assignment=assignment, heads=heads, tails=tails,
                head_blocked=head_blocked, tail_blocked=tail_blocked,
                lengths=np.minimum(ell, source_bits-np.arange(n, dtype=np.int64)*ell))


def describe(events, tokens, ell, source_bits):
    g = geometry(events, ell, source_bits)
    valid = np.flatnonzero(g['assignment'] >= 0)
    labels = g['assignment'][valid]
    begins = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1])+1, len(valid)] if len(valid) else [0]
    for begin, end in zip(begins, begins[1:]):
        ix = valid[begin:end]
        p = int(labels[begin])
        if not g['head_blocked'][p]:
            keep = ix[:4]
            stop = np.flatnonzero(np.diff(keep) != 1)
            keep = keep[:stop[0]+1] if len(stop) else keep
            g['heads'][p, :len(keep)] = tokens[keep]
        if not g['tail_blocked'][p]:
            keep = ix[-4:]
            stop = np.flatnonzero(np.diff(keep) != 1)
            keep = keep[stop[-1]+1:] if len(stop) else keep
            g['tails'][p, :len(keep)] = tokens[keep]
    return g


def frozen_groups(descriptors, image_pattern):
    groups = defaultdict(list)
    for i, length in enumerate(descriptors[0]['lengths']):
        availability = tuple(int(np.count_nonzero(d[name][i] >= 0))
                             for d in descriptors for name in ('heads', 'tails'))
        groups[int(length), image_pattern, availability].append(i)
    return list(groups.values())


def prepare_arrays(events, meta, cell):
    if len(events) != 2 or len(meta) != 2 or meta[0]['source_bits'] != meta[1]['source_bits']:
        raise ValueError('Pair source metadata differs')
    tokens = [saved.event_tokens(e, 1 << cell[v]).astype(np.uint8) for e, v in zip(events, ('low', 'high'))]
    ids = origin_ids(events)
    tables, arrays = {}, {}
    for k in core.ORDERS:
        tables[k] = [select_table(a, k) for a in tokens]
        cs, weights = source_weights(events, tokens, tables[k], k, ids)
        arrays[f'contexts-{k}'], arrays[f'weights-{k}'] = cs, weights
        for i, t in enumerate(tables[k]):
            for name in ('keys', 'counts', 'positions'):
                arrays[f'n{i}-k{k}-{name}'] = t[name]
    width = 4*(1 << cell['high'])
    descriptions = [describe(e, a, width, meta[0]['source_bits']) for e, a in zip(events, tokens)]
    # Only the retained prefix and first-frame translation are certified by B5.
    groups = frozen_groups(descriptions, 'prefix-and-first-frame')
    seed = int.from_bytes(hashlib.sha256(('B6f-source-v1/'+cell_key(cell)).encode()).digest()[:16], 'little')
    maps = np.asarray(list(core.permutation_maps(groups, seed, 127)), np.int64)
    arrays['maps'] = maps
    for i, d in enumerate(descriptions):
        for name in ('heads', 'tails', 'assignment', 'lengths'):
            arrays[f'piece{i}-{name}'] = d[name]
    result = dict(cell=cell, width_bits=width, source_bits=meta[0]['source_bits'],
        source_chars=meta[0]['source_chars'], pieces=len(descriptions[0]['heads']),
        groups=groups, seed=seed, replicas=len(maps), distinct_maps=len(np.unique(maps, axis=0)),
        mobile_pieces=sum(len(g) for g in groups if len(g) > 1),
        source_events=[len(e) for e in events], source_only=True, target_values_read=0,
        views=['low', 'high'], weights=list(WEIGHTS))
    return result, arrays


def copy_matches(source, target, ancestry):
    matches = core.match_preimages(source, target, ancestry)
    for i in np.flatnonzero((ancestry[:, 0] > 0) & (matches < 0)):
        j = int(np.searchsorted(source[:, 0], ancestry[i, 1]))
        if j < len(source) and np.array_equal(source[j, :4], ancestry[i, 1:]):
            raise ValueError('Certified copy changed dependency rank/value')
    return matches


def copy_data(source, target, ancestry, source_tokens, target_tokens, k):
    matches = copy_matches(source, target, ancestry)
    known = matches >= 0
    if np.any(source_tokens[matches[known]] != target_tokens[known]):
        raise ValueError('A certified same-view copy changed its operational symbol')
    part = core.partition(target_tokens, ancestry, matches, k)
    eligible = np.zeros(len(target), bool)
    eligible[part['positions']] = part['groups'] == 0
    return matches, part, eligible


def comparable_masks(source, target, ancestry, matches):
    si, sj = shared_indices(*source)
    ti, tj = shared_indices(*target)
    common_source = [np.zeros(len(s), bool) for s in source]
    common_source[0][si], common_source[1][sj] = True, True
    keep = (matches[0][ti] >= 0) & (matches[1][tj] >= 0)
    ti, tj = ti[keep], tj[keep]
    keep = common_source[0][matches[0][ti]] & common_source[1][matches[1][tj]]
    keep &= ancestry[0][ti, 0] == ancestry[1][tj, 0]
    ti, tj = ti[keep], tj[keep]
    masks = [np.zeros(len(x), bool) for x in (*source, *target)]
    for v, ix in enumerate((ti, tj)):
        masks[v+2][ix] = True
        masks[v][matches[v][ix]] = True
    return masks


def overlap(a, b):
    i, j, rows = 0, 0, []
    while i < len(a) and j < len(b):
        start, stop = max(a[i, 2], b[j, 2]), min(a[i, 3], b[j, 3])
        if start < stop:
            rows.append((i, j, int(stop-start)))
        if a[i, 3] <= b[j, 3]: i += 1
        else: j += 1
    matrix = np.asarray(rows, np.int64).reshape(-1, 3)
    covered = int(matrix[:, 2].sum())
    mass = [int((x[:, 3]-x[:, 2]).sum()) for x in (a, b)]
    return matrix, dict(left_support_bits=mass[0], right_support_bits=mass[1], intersection_bits=covered,
        left_uncovered_bits=mass[0]-covered, right_uncovered_bits=mass[1]-covered,
        exact_occurrences=len(shared_indices(a, b)[0]), overlap_pairs=len(matrix))


class Arrays:
    """One compressed NPZ with bounded batches, atomically published on close."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.path.with_name(self.path.name+'.'+uuid.uuid4().hex+'.partial')
        self.archive = zipfile.ZipFile(self.temp, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True)

    def put(self, name, value):
        stream = io.BytesIO()
        np.save(stream, np.asarray(value), allow_pickle=False)
        self.archive.writestr(name+'.npy', stream.getvalue())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.archive.close()
        if exc_type is None:
            replace(self.temp, self.path)


def save_arrays(path, arrays):
    with Arrays(path) as out:
        for name, a in arrays.items():
            out.put(name, a)


def drift(tables, bases, contexts, weights, out, prefix, guard=lambda: None):
    totals = weights.sum(axis=0)
    covered = np.zeros(3)
    absolute = np.zeros(3)
    signed = np.zeros((3, 72))
    support32, available_rows = 0, 0
    for begin in range(0, len(contexts), 256):
        guard()
        cs, w = contexts[begin:begin+256], weights[begin:begin+256]
        result = [core.residual(t, b, cs) for t, b in zip(tables, bases)]
        mass = np.asarray([m for _, m in result]).T
        available = np.all(mass > 0, axis=1)
        interaction = (result[3][0]-result[1][0])-(result[2][0]-result[0][0])
        interaction[~available] = np.nan
        a = interaction[available]
        ww = w[available]
        covered += ww.sum(axis=0)
        absolute += (ww*np.mean(np.abs(a), axis=1)[:, None]).sum(axis=0)
        signed += ww.T@a
        available_rows += int(available.sum())
        support32 += int(np.all(mass >= 32, axis=1).sum())
        name = f'{prefix}-b{begin//256:06}'
        for key, value in dict(contexts=cs, masses=mass, weights=w, available=available,
                               interaction=interaction, scale_drift23=result[1][0]-result[0][0]).items():
            out.put(name+'-'+key, value)
    occupancy = []
    for i, t in enumerate(tables):
        cs, mass = core.context_masses(t)
        own_source, _ = core.context_masses(tables[i % 2])
        outside = ~np.isin(cs, own_source)
        occupancy.append(dict(contexts=len(cs), visits=int(mass.sum()),
            shared_dictionary_mass=int(mass[np.isin(cs, contexts)].sum()),
            outside_source_contexts=int(outside.sum()), outside_source_mass=int(mass[outside].sum())))
    return dict(contexts=len(contexts), available_rows=available_rows, support32_rows=support32,
        occupancy=occupancy,
        visits=[int(t['counts'].sum()) for t in tables],
        weights={name: dict(source_mass=float(totals[i]), available_mass=float(covered[i]),
            available_fraction=float(covered[i]/totals[i]) if totals[i] else None,
            mean_abs_interaction=float(absolute[i]/covered[i]) if covered[i] else None,
            signed_interaction=(signed[i]/covered[i]).tolist() if covered[i] else None)
            for i, name in enumerate(WEIGHTS)})


def compress_runs(labels, images):
    result, previous = [], None
    for p, image in zip(labels, images):
        current = (int(p), int(image)) if p >= 0 else (-1, 0)
        if current == previous:
            continue
        if (previous and current[0] >= 0 and previous[0] >= 0 and current[1] == previous[1]
                and current[0] != previous[0]+1):
            result.append((-1, 0))
        result.append(current)
        previous = current
    return np.asarray(result, np.int64).reshape(-1, 2)


def target_pieces(ancestry, matches, source_assignment, n, width):
    ids = np.full(len(ancestry), -1, np.int64)
    known = ancestry[:, 0] > 0
    first, last = ancestry[:, 3]//width, (ancestry[:, 4]-1)//width
    inside = known & (first == last)
    ids[inside] = first[inside]
    good = np.ones((2, n), bool)
    expected_groups = defaultdict(list)
    for i, p in enumerate(source_assignment):
        if p >= 0:
            expected_groups[int(p)].append(i)
    for image in (1, 2):
        observed_groups = defaultdict(list)
        for p, m in zip(ids[ancestry[:, 0] == image], matches[ancestry[:, 0] == image]):
            if p >= 0:
                observed_groups[int(p)].append(int(m))
        for p in range(n):
            good[image-1, p] = expected_groups[p] == observed_groups[p]
    return compress_runs(ids, ancestry[:, 0]), good


def censor_classes(good, groups):
    result = good.copy()
    censored = 0
    for group in groups:
        for image in range(2):
            values = good[image, group]
            if len(values) and not np.all(values == values[0]):
                result[image, group] = False
                censored += len(group)
    return result, censored


def packed_edges(edges, n):
    return edges[:, 0].astype(np.int64)*n+edges[:, 1]


def edge_inputs(source, target, good):
    se = np.column_stack((np.arange(max(0, len(source)-1)), np.arange(1, len(source)))).astype(np.int64)
    te, unknown = [], 0
    for a, b in zip(target, target[1:]):
        if a[0] < 0 or b[0] < 0:
            unknown += 1
        elif good[a[1]-1, a[0]] and good[b[1]-1, b[0]]:
            te.append((a[0], b[0]))
    return se, np.asarray(te, np.int64).reshape(-1, 2), unknown


def paired_scores(heads, tails, edges, maps, state, guard=lambda: None):
    n = len(heads)
    all_maps = np.vstack((np.arange(n), maps))
    encoded = []
    for ee in edges:
        for mapping in all_maps:
            encoded.append(packed_edges(mapping[ee], n))
    unique = np.unique(np.concatenate(encoded))
    del encoded
    values = np.empty((len(unique), 4), float)
    predictor = core.compiled_predictor(state)
    for begin in range(0, len(unique), 32768):
        guard()
        keys = unique[begin:begin+32768]
        pairs = np.column_stack((keys//n, keys % n))
        values[begin:begin+len(keys)] = core._edge_scores(heads, tails, pairs, *predictor)
    result = np.full((2, len(all_maps), 2, 8), np.nan)
    for i, mapping in enumerate(all_maps):
        for d, ee in enumerate(edges):
            keys = packed_edges(mapping[ee], n)
            ix = np.searchsorted(unique, keys)
            scores = values[ix]
            valid = scores[:, 2] > 0
            _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            for quotient in (0, 1):
                weights = (1./counts[inv] if quotient else np.ones(len(keys)))[valid]
                total = float(weights.sum())
                means = scores[valid, :2]/scores[valid, 2:3]
                result[quotient, i, d, :2] = weights@means/total if total else np.nan
                result[quotient, i, d, 2:] = [int(valid.sum()), len(np.unique(keys[valid])),
                    int(scores[:, 2].sum()), int(scores[:, 3].sum()), total, len(unique)]
    return result


def order_summary(scores, maps, edges, unknown, censored, model, budget, view):
    rows = []
    for q, weighting in enumerate(('visits', 'ancestral-edge-family')):
        obs, refs = scores[q, 0], scores[q, 1:]
        frequencies = [Counter(map(tuple, e)) for e in edges]
        old, new = frequencies
        comparable = bool(old and new and old.keys() == new.keys())
        certificate = comparable and not unknown and not censored
        if not q and comparable:
            certificate &= all(old[e]*sum(new.values()) == new[e]*sum(old.values()) for e in old)
        distinct = len(np.unique(maps, axis=0))
        origins = len(set(edges[1].ravel().tolist()))
        row = dict(view=view, model=model, budget=budget, weighting=weighting,
            origin_count=origins, references=len(maps), distinct_maps=distinct,
            unknown_edges=unknown, censored_images=censored,
            scope='certified-selected-operational-pieces', channels={})
        for j, channel in enumerate(('C', 'K')):
            available = bool(np.all(np.isfinite(obs[:, j])) and np.all(np.isfinite(refs[:, :, j])))
            ds = (refs[:, 1, j]-refs[:, 0, j]).tolist() if available else []
            delta = float(obs[1, j]-obs[0, j]) if available else None
            spread = float(np.ptp(refs[:, 0, j])) if available else None
            status = core.classify_change(delta, ds, certificate) if available else 'missing'
            row['channels'][channel] = dict(observed=obs[:, j].tolist() if available else [None, None],
                observed_delta=delta, reference_deltas=ds,
                double_contrast=delta-math.fsum(ds)/len(ds) if available else None,
                reference_range=[min(ds), max(ds)] if ds else None,
                metric_flat=spread <= 1e-12 if spread is not None else None,
                immobile=distinct == 1 and np.array_equal(maps[0], np.arange(maps.shape[1])),
                limited=origins < 32 or distinct < 16 or bool(unknown or censored), status=status)
        rows.append(row)
    return rows


def analyse_arrays(folder, source, target, ancestry, meta, cell, frozen, arrays, models, guard=lambda: None):
    folder = Path(folder)
    for t, a, m in zip(target, ancestry, meta):
        saved.validate_lineage(t, a, m)
    token = [[saved.event_tokens(e, 1 << cell[v]).astype(np.uint8) for e, v in zip(es, ('low', 'high'))]
             for es in (source, target)]
    matches = []
    for v in range(2):
        match = copy_matches(source[v], target[v], ancestry[v])
        matches.append(match)
    masks = comparable_masks(source, target, ancestry, matches)
    base_eligible = [copy_data(source[v], target[v], ancestry[v], token[0][v], token[1][v], 1)[2]
                     for v in range(2)]
    base_native = [select_table(a, 1) for a in (*token[0], *token[1])]
    base_aligned = [select_table(a, 1, masks[i], base_eligible[i-2] if i >= 2 else None)
                    for i, a in enumerate((*token[0], *token[1]))]
    drift_results, partition_results = {}, {}
    with Arrays(folder/'counts.npz') as counts, Arrays(folder/'residual_drift.npz') as residuals:
        for k in core.ORDERS:
            guard()
            native = [select_table(a, k) for a in (*token[0], *token[1])]
            eligible = []
            for v in range(2):
                _, part, allowed = copy_data(source[v], target[v], ancestry[v], token[0][v], token[1][v], k)
                eligible.append(allowed)
                partition_results[f'{v}-{k}'] = part['counts']
                for g in range(4):
                    keys, mass = np.unique(part['keys'][part['groups'] == g], return_counts=True)
                    counts.put(f'partition{v}-k{k}-g{g}-keys', keys)
                    counts.put(f'partition{v}-k{k}-g{g}-counts', mass)
            aligned = [select_table(a, k, mask, eligible[i-2] if i >= 2 else None)
                       for i, (a, mask) in enumerate(zip((*token[0], *token[1]), masks))]
            for lens, tt in zip(LENSES, (native, aligned)):
                for i, t in enumerate(tt):
                    for name in ('keys', 'counts', 'positions'):
                        counts.put(f'{lens}-n{i}-k{k}-{name}', t[name])
                bases = base_native if lens == LENSES[0] else base_aligned
                prefix = f'{lens}-k{k}'
                drift_results[prefix] = drift(tt, bases, arrays[f'contexts-{k}'], arrays[f'weights-{k}'], residuals, prefix, guard)
    rows, order_ledgers = [], {}
    with Arrays(folder/'order_scores.npz') as scores_out:
        for v, view in enumerate(('low', 'high')):
            n = frozen['pieces']
            occurrences, good = target_pieces(ancestry[v], matches[v], arrays[f'piece{v}-assignment'], n, frozen['width_bits'])
            good, censored = censor_classes(good, frozen['groups'])
            se, te, unknown = edge_inputs(np.arange(n), occurrences, good)
            raw_counts = [len(se), len(te)]
            heads, tails = arrays[f'piece{v}-heads'], arrays[f'piece{v}-tails']
            selected = lambda e: e[(tails[e[:, 0], 0] >= 0) & (heads[e[:, 1], 0] >= 0)]
            se, te = selected(se), selected(te)
            unavailable = int(np.count_nonzero(~good))
            unavailable += int(np.count_nonzero((heads[:, 0] < 0) | (tails[:, 0] < 0)))
            for name, value in dict(source_edges=se, target_edges=te, occurrences=occurrences, available=good).items():
                scores_out.put(view+'-'+name, value)
            order_ledgers[view] = dict(source_edges=len(se), target_edges=len(te), unknown_edges=unknown,
                class_censored_images=censored, unavailable_images_or_descriptors=unavailable,
                raw_edge_counts=raw_counts, source_origins=n,
                nonempty_origins=int(np.count_nonzero(heads[:, 0] >= 0)))
            for model in MODELS:
                for budget in BUDGETS:
                    guard()
                    key = f'{view}-{model}-{budget}'
                    state = models[key]
                    scores = paired_scores(arrays[f'piece{v}-heads'], arrays[f'piece{v}-tails'], (se, te), arrays['maps'], state, guard)
                    scores_out.put(key, scores)
                    rows.extend(order_summary(scores, arrays['maps'], (se, te), unknown, unavailable, model, budget, view))
    source_overlap, source_support = overlap(*source)
    target_overlap, target_support = overlap(*target)
    save_arrays(folder/'correspondence.npz', {**{f'matches-{i}': a for i, a in enumerate(matches)},
                 **{f'comparable-mask-{i}': a for i, a in enumerate(masks)},
                 'source-overlap': source_overlap, 'target-overlap': target_overlap})
    result = dict(cell=cell, retrospective=True, descriptive_only=True, snapshot_reads=0,
        source_events=[len(s) for s in source], target_events=[len(t) for t in target],
        partition_names=list(core.PARTITIONS), partition_counts=partition_results,
        matched_events=[int(np.count_nonzero(m >= 0)) for m in matches],
        comparable_events=[int(m.sum()) for m in masks],
        support_overlap=dict(B23=source_support, B24=target_support),
        drift=drift_results, order_rows=rows, order_ledgers=order_ledgers,
        raw_gap_semantics='structural gaps recorded by B5; barriers here mean omitted selected event indices',
        attribution='partial; only retained-prefix and first-frame preimages certified')
    atomic(folder/'result.json', result)
    return result


def checkpoint(folder, identity, stage, key):
    folder = Path(folder)
    if not (folder/'checkpoint.json').exists():
        return None
    receipt = read(folder/'checkpoint.json')
    if (receipt['identity'] != identity or receipt['stage'] != stage or receipt['key'] != key
            or receipt['payload_sha256'] != digest(receipt['payload'])):
        raise ValueError('Source-adapter checkpoint binding differs')
    actual = {p.name for p in folder.iterdir() if p.is_file() and p.name != 'checkpoint.json'}
    if actual != set(receipt['artifacts']):
        raise ValueError('Source-adapter checkpoint inventory differs')
    for name, expected in receipt['artifacts'].items():
        if sha(folder/name) != expected:
            raise ValueError('Source-adapter checkpoint member differs: '+name)
    return receipt['payload']


def seal(folder, identity, stage, key, payload):
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != 'checkpoint.json')
    if any(p.name.endswith('.partial') for p in files):
        raise ValueError('Unfinished atomic file remains; preserve it before restarting')
    atomic(folder/'checkpoint.json', dict(identity=identity, stage=stage, key=key,
        payload=payload, payload_sha256=digest(payload), artifacts={p.name: sha(p) for p in files}))


def load_source(task, depth, predecessor_meta=None):
    result, meta, ancestry = [], [], []
    for i, binding in enumerate(task['bindings']):
        predecessor = None
        if depth == 24:
            if predecessor_meta is None:
                _, predecessor, _ = saved.load_events(task['source'], binding, 23, task['parent_identity'])
            else:
                predecessor = predecessor_meta[i]
        a, m, lineage = saved.load_events(task['source'], binding, depth, task['parent_identity'],
                            lineage=depth == 24, predecessor=predecessor)
        result.append(a)
        meta.append(m)
        ancestry.append(lineage)
        if depth == 23:
            receipt = read(saved.member(task['source'], binding['B24']['receipt'], 8 << 20))
            target_meta = receipt['payload']
            if (receipt['identity'] != task['parent_identity'] or receipt['payload_sha256'] != digest(target_meta)
                    or target_meta['source_bits'] < 2*m['source_bits']+1
                    or target_meta['source_chars'] < 2*m['source_chars']+2):
                raise ValueError('Geometry does not certify a complete prefix and first-frame image')
    return result, meta, ancestry


def load_models(task, source, cell):
    result = {}
    for v, view in enumerate(('low', 'high')):
        tokens = saved.event_tokens(source[v], 1 << cell[view])
        base = core.memory.base(tokens)
        for model in MODELS:
            for budget in BUDGETS:
                key = f'{view}-{model}-{budget}'
                state = read(saved.member(task['models'], task['model_records'][key], 1 << 20))
                core.memory.validate(state)
                if state['unigram'] != base['unigram'] or state['transitions'] != base['transitions']:
                    raise ValueError('Frozen model and source-event symbols differ')
                if any(len(c['word']) != int(model[1:]) for c in state['contexts']):
                    raise ValueError('Frozen predictor order differs')
                result[key] = state
    return result


def synthetic_inputs(kind):
    cell = dict(horizon=16, phase_quarters=0, ownership='left', low=3, high=4)
    n = 5 if kind == 'immobile' else 256
    rows, char, bit = [], 0, 0
    for i in range(n):
        span = 1+i % 5
        rows.append([char, char+span+2, bit, bit+span, 1+i % 3, (i//3+i) % 2, 1, 0, 0])
        char += span+2
        bit += span
    a = np.asarray(rows, np.int64).reshape(-1, 9)
    meta = dict(source_bits=bit, source_chars=char)
    source = [a.copy(), a.copy()]
    if kind == 'phase-censored':
        source[1] = source[1][np.arange(n) % 7 != 3]
    target, ancestors = [], []
    for v, s in enumerate(source):
        shift = np.array([char+2, char+2, bit+1, bit+1, 0, 0, 0, 0, 0])
        t = np.vstack((s, s+shift))
        ancestry = np.vstack((np.column_stack((np.ones(len(s), np.int64), s[:, :4])),
                              np.column_stack((np.full(len(s), 2, np.int64), s[:, :4]))))
        if kind in ('heterogeneous-availability', 'phase-censored'):
            keep = np.ones(len(t), bool)
            if kind == 'heterogeneous-availability':
                keep[len(s)+1] = False
            else:
                keep[len(s)+1::11] = False
            t, ancestry = t[keep], ancestry[keep]
        if kind == 'unknown-and-boundary':
            ancestry[len(s)+5, :] = [0, -1, -1, -1, -1]
        if kind == 'empty-target':
            t, ancestry = t[:0], ancestry[:0]
        if kind == 'missing-context':
            t, ancestry = t[:3], ancestry[:3]
        for e in (s, t):
            if len(e):
                e[0, 7:9] = e[0, [0, 2]]
                e[1:, 7] = e[1:, 0]-e[:-1, 1]
                e[1:, 8] = e[1:, 2]-e[:-1, 3]
        target.append(t)
        ancestors.append(ancestry)
    if kind not in FIXTURES:
        raise ValueError('Unknown source-adapter fixture')
    return source, target, ancestors, [dict(meta), dict(meta)], cell


FIXTURES = ('native-copy', 'phase-censored', 'unknown-and-boundary',
            'heterogeneous-availability', 'partial-crossing', 'immobile',
            'empty-target', 'missing-context')


def fixture(folder, kind, guard=lambda: None):
    source, target, ancestry, meta, cell = synthetic_inputs(kind)
    frozen, arrays = prepare_arrays(source, meta, cell)
    save_arrays(folder/'fixture_inputs.npz', {**{f'source{i}': a for i, a in enumerate(source)},
        **{f'target{i}': a for i, a in enumerate(target)}, **{f'ancestry{i}': a for i, a in enumerate(ancestry)}})
    atomic(folder/'fixture.json', dict(kind=kind, meta=meta, cell=cell))
    models = {}
    for v, view in enumerate(('low', 'high')):
        tokens = saved.event_tokens(source[v], 1 << cell[view])
        pool = core.memory.candidates(tokens, (3, 4), guard)
        for model in MODELS:
            for budget in BUDGETS:
                state, _ = core.memory.fit(tokens, pool, model, budget, guard)
                key = f'{view}-{model}-{budget}'
                models[key] = state
                atomic(folder/(key+'.json'), state)
    atomic(folder/'frozen.json', frozen)
    save_arrays(folder/'frozen.npz', arrays)
    result = analyse_arrays(folder, source, target, ancestry, meta, cell, frozen, arrays, models, guard)
    checks = fixture_checks(kind, frozen, arrays, result)
    atomic(folder/'activity.json', checks)
    if not all(checks.values()):
        raise ValueError('Source-adapter fixture did not exercise its declared capability')
    return dict(order_rows=len(result['order_rows']), source_only=False, synthetic_only=True, passed=True, checks=checks)


def fixture_checks(kind, frozen, arrays, result):
    checks = dict(complete_domain=len(result['order_rows']) == 16,
        three_weights=all(set(r['weights']) == set(WEIGHTS) for r in result['drift'].values()),
        partition_conservation=all(sum(result['partition_counts'][f'{v}-{k}']) == max(0, result['target_events'][v]-k)
                                   for v in range(2) for k in core.ORDERS))
    if kind == 'native-copy':
        checks['all_copy_events_matched'] = result['matched_events'] == result['target_events']
    elif kind == 'phase-censored':
        checks['phase_selection_visible'] = any(d['unavailable_images_or_descriptors'] for d in result['order_ledgers'].values())
    elif kind == 'unknown-and-boundary':
        checks['unknown_not_promoted'] = any(result['partition_counts'][f'{v}-1'][3] > 0 for v in range(2))
    elif kind == 'heterogeneous-availability':
        checks['whole_class_censored'] = any(d['class_censored_images'] > 0 for d in result['order_ledgers'].values())
    elif kind == 'partial-crossing':
        checks['crossing_not_trimmed'] = bool(np.any(arrays['piece0-assignment'] < 0))
    elif kind == 'immobile':
        checks['immobile_not_positive'] = frozen['pieces'] == 1 and all(r['channels']['C']['immobile'] for r in result['order_rows'])
    elif kind == 'empty-target':
        checks['missing_not_zero'] = all(r['channels']['C']['observed_delta'] is None for r in result['order_rows'])
    elif kind == 'missing-context':
        checks['absent_context_not_imputed'] = result['drift']['native-k4']['available_rows'] == 0
    return checks


def worker(task):
    from hsi_v2_b_lineage_reorganisation_source import RunBudget
    folder, stage, key = Path(task['folder']), task['stage'], task['key']
    if checkpoint(folder, task['identity'], stage, key) is not None:
        return key
    folder.mkdir(parents=True, exist_ok=True)
    stale = [p for p in folder.iterdir() if p.is_file() and p.name.endswith('.partial')]
    for p in stale:
        target = folder.parent.parent/'interrupted'/key/(p.name+'.interrupted')
        if target.exists():
            raise ValueError('Previously preserved temporary exists; inspect rather than overwrite')
        target.parent.mkdir(parents=True, exist_ok=True)
        replace(p, target)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if stage == 'fixtures':
        payload = fixture(folder, task['kind'], clock.sample)
    else:
        source, meta, _ = load_source(task, 23)
        models = load_models(task, source, task['cell'])
        if stage == 'prepare':
            frozen, arrays = prepare_arrays(source, meta, task['cell'])
            atomic(folder/'frozen.json', frozen)
            save_arrays(folder/'frozen.npz', arrays)
            for name, state in models.items():
                atomic(folder/(name+'.json'), state)
            payload = dict(pieces=frozen['pieces'], order_rows=0, source_only=True, target_values_read=0)
        else:
            prepared = Path(task['prepared'])/'cells'/key
            if checkpoint(prepared, task['prepared_identity'], 'prepare', key) is None:
                raise ValueError('Prepared cell checkpoint is missing')
            frozen = read(prepared/'frozen.json')
            with np.load(prepared/'frozen.npz', allow_pickle=False) as f:
                arrays = {name: f[name] for name in f.files}
            target, _, ancestry = load_source(task, 24, meta)
            result = analyse_arrays(folder, source, target, ancestry, meta, task['cell'], frozen, arrays, models, clock.sample)
            payload = dict(order_rows=len(result['order_rows']), source_only=False, descriptive_only=True)
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    seal(folder, task['identity'], stage, key, payload)
    return key
