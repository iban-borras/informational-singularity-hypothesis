"""Independent B6f source oracle: literal event keys, suffix lookup and reductions.

Imports only the prior independent oracle, never source/core executor helpers.
"""
from collections import Counter, defaultdict
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np

from . import lineage_reorganisation_verify as literal


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array_equal(a, b):
    require(a.shape == b.shape, 'Independent array shape differs')
    if a.dtype.kind == 'f' or b.dtype.kind == 'f':
        require(np.array_equal(np.isnan(a), np.isnan(b)), 'Independent missingness differs')
        require(np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True), 'Independent float array differs')
    else:
        require(np.array_equal(a, b), 'Independent integer array differs')


def symbols(events, ell):
    result = []
    for e in events:
        require(1 <= e[4] <= 32 and e[5] in (0, 1), 'Operational rank/value differs')
        rank = next(i for i, edge in enumerate((1, 2, 4, 8, 16, 32)) if e[4] <= edge)
        n = int(e[3]-e[2])
        span = 0 if 4*n < ell else 1 if 2*n < ell else 2 if n < ell else 3 if n < 2*ell else 4 if n < 4*ell else 5
        result.append((rank*6+span)*2+int(e[5]))
    return result


def following(sequence, k, mask=None, eligible=None):
    segments = [0 if mask is None or mask[i] else -1 for i in range(len(sequence))]
    counts, positions = literal.literal_words(sequence, k, segments)
    if eligible is not None:
        positions = [i for i in positions if eligible[i]]
        counts = Counter(tuple(sequence[i-k:i+1]) for i in positions)
    return counts, positions


def weights(events, tokens, k):
    records = []
    frequency = Counter()
    for es, a in zip(events, tokens):
        for i in range(k, len(a)):
            family = tuple(tuple(int(v) for v in e[:6]) for e in es[i-k:i+1])
            records.append((tuple(a[i-k:i]), family, int(es[i, 3]-es[i, 2])))
            frequency[family] += 1
    domains = [{tuple(a[i-k:i]) for i in range(k, len(a))} for a in tokens]
    common = sorted(domains[0] & domains[1])
    values = defaultdict(lambda: [0., 0., 0.])
    for c, family, length in records:
        values[c][0] += 1
        values[c][1] += 1/frequency[family]
        values[c][2] += length
    return common, np.asarray([values[c] for c in common], float).reshape(-1, 3)


def descriptions(events, tokens, width, nbits):
    n = (nbits+width-1)//width
    groups, assignment = defaultdict(list), []
    blocked_head, blocked_tail = set(), set()
    for i, e in enumerate(events):
        first, last = int(e[2]//width), int((e[3]-1)//width)
        assignment.append(first if first == last else -1)
        if first == last:
            groups[first].append(i)
        else:
            blocked_head.update(range(first+1, last+1))
            blocked_tail.update(range(first, last))
    heads, tails = np.full((n, 4), -1, np.int16), np.full((n, 4), -1, np.int16)
    for p, indices in groups.items():
        if p not in blocked_head:
            chosen = [indices[0]]
            for i in indices[1:4]:
                if i != chosen[-1]+1:
                    break
                chosen.append(i)
            heads[p, :len(chosen)] = [tokens[i] for i in chosen]
        if p not in blocked_tail:
            chosen = [indices[-1]]
            for i in reversed(indices[-4:-1]):
                if i != chosen[-1]-1:
                    break
                chosen.append(i)
            chosen.reverse()
            tails[p, :len(chosen)] = [tokens[i] for i in chosen]
    return dict(heads=heads, tails=tails, assignment=np.asarray(assignment, np.int64),
                lengths=np.asarray([min(width, nbits-i*width) for i in range(n)], np.int64))


def groups_for(desc):
    result = defaultdict(list)
    for i, n in enumerate(desc[0]['lengths']):
        available = tuple(int(np.count_nonzero(d[key][i] >= 0)) for d in desc for key in ('heads', 'tails'))
        result[int(n), 'prefix-and-first-frame', available].append(i)
    return list(result.values())


def maps_for(groups, seed):
    n, orbit = sum(map(len, groups)), 1
    for g in groups:
        if len(g) > 5:
            orbit = 129
            break
        orbit *= math.factorial(len(g))
        if orbit > 128:
            break
    result = []
    if orbit <= 128:
        replacements = itertools.product(*(itertools.permutations(g) for g in groups))
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        replacements = ([rng.permutation(g).tolist() for g in groups] for _ in range(127))
    for replacement in replacements:
        m = list(range(n))
        for group, values in zip(groups, replacement):
            for i, v in zip(group, values):
                m[i] = int(v)
        result.append(m)
    return np.asarray(result, np.int64)


def verify_prepare(folder, events, meta, cell):
    folder = Path(folder)
    frozen = literal.read(folder/'frozen.json')
    tokens = [symbols(e, 1 << cell[v]) for e, v in zip(events, ('low', 'high'))]
    width = 4*(1 << cell['high'])
    desc = [descriptions(e, a, width, meta[0]['source_bits']) for e, a in zip(events, tokens)]
    groups = groups_for(desc)
    key = f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'
    seed = int.from_bytes(hashlib.sha256(('B6f-source-v1/'+key).encode()).digest()[:16], 'little')
    maps = maps_for(groups, seed)
    expected = dict(cell=cell, width_bits=width, source_bits=meta[0]['source_bits'], source_chars=meta[0]['source_chars'],
        pieces=len(desc[0]['heads']), groups=groups, seed=seed, replicas=len(maps),
        distinct_maps=len({tuple(m) for m in maps}), mobile_pieces=sum(len(g) for g in groups if len(g) > 1),
        source_events=[len(e) for e in events], source_only=True, target_values_read=0,
        views=['low', 'high'], weights=['visits', 'ancestral-family', 'response-length'])
    literal.equal(expected, frozen)
    with np.load(folder/'frozen.npz', allow_pickle=False) as arrays:
        array_equal(maps, arrays['maps'])
        for v, d in enumerate(desc):
            for name, a in d.items():
                array_equal(a, arrays[f'piece{v}-{name}'])
        for k in (1, 2, 3, 4):
            cs, w = weights(events, tokens, k)
            array_equal(np.asarray([literal.packed(c) for c in cs], np.int64), arrays[f'contexts-{k}'])
            array_equal(w, arrays[f'weights-{k}'])
            for i, a in enumerate(tokens):
                counter, positions = following(a, k)
                literal.check_counts({name: arrays[f'n{i}-k{k}-{name}'] for name in ('keys', 'counts', 'positions')}, counter, positions)
    return frozen, desc, tokens, maps


def matches_for(source, target, ancestry):
    index = {tuple(map(int, e[:4])): i for i, e in enumerate(source)}
    result = []
    for e, a in zip(target, ancestry):
        j = index.get(tuple(map(int, a[1:])), -1) if a[0] else -1
        if j >= 0:
            require(tuple(e[4:6]) == tuple(source[j, 4:6]), 'Certified rank/value changed')
        result.append(j)
    return np.asarray(result, np.int64)


def masks_for(source, target, ancestry, matches):
    source_common = set(map(tuple, source[0][:, :6])) & set(map(tuple, source[1][:, :6]))
    target_index = [{tuple(e[:6]): i for i, e in enumerate(t)} for t in target]
    masks = [np.zeros(len(x), bool) for x in (*source, *target)]
    for key in target_index[0].keys() & target_index[1].keys():
        ii = [d[key] for d in target_index]
        jj = [int(m[i]) for m, i in zip(matches, ii)]
        if (min(jj) >= 0 and all(tuple(s[j, :6]) in source_common for s, j in zip(source, jj))
                and ancestry[0][ii[0], 0] == ancestry[1][ii[1], 0]):
            for v in range(2):
                masks[v][jj[v]] = masks[v+2][ii[v]] = True
    return masks


def overlaps(a, b):
    rows = []
    j = 0
    for i, x in enumerate(a):
        while j < len(b) and b[j, 3] <= x[2]: j += 1
        z = j
        while z < len(b) and b[z, 2] < x[3]:
            n = int(min(x[3], b[z, 3])-max(x[2], b[z, 2]))
            if n > 0: rows.append((i, z, n))
            z += 1
    matrix = np.asarray(rows, np.int64).reshape(-1, 3)
    mass = [sum(int(e[3]-e[2]) for e in x) for x in (a, b)]
    covered = sum(r[2] for r in rows)
    return matrix, dict(left_support_bits=mass[0], right_support_bits=mass[1], intersection_bits=covered,
        left_uncovered_bits=mass[0]-covered, right_uncovered_bits=mass[1]-covered,
        exact_occurrences=len(set(map(tuple, a[:, :6])) & set(map(tuple, b[:, :6]))), overlap_pairs=len(rows))


def validate_copy_geometry(source, target, ancestry, meta):
    for s, t, aa, m in zip(source, target, ancestry, meta):
        for e in (s, t):
            require(e.dtype == np.dtype('int64') and e.ndim == 2 and e.shape[1] == 9, 'Event schema differs')
            require(np.all(e[:, 0] < e[:, 1]) and np.all(e[:, 2] < e[:, 3])
                    and np.all(e[:, :4] >= 0) and np.all((e[:, 5] == 0) | (e[:, 5] == 1)), 'Event support/value differs')
            require(np.all(e[1:, 0] >= e[:-1, 1]) and np.all(e[1:, 2] >= e[:-1, 3]), 'Event supports overlap or reorder')
        require(aa.dtype == np.dtype('int64') and aa.shape == (len(t), 5), 'Copy schema differs')
        for e, a in zip(t, aa):
            require(a[0] in (0, 1, 2), 'Copy kind differs')
            if not a[0]: require(list(a[1:]) == [-1]*4, 'Unknown sentinel differs')
            else:
                shift = [0]*4 if a[0] == 1 else [m['source_chars']+2]*2+[m['source_bits']+1]*2
                require(list(e[:4]-shift) == list(a[1:]), 'Copy translation differs')
                require(min(a[1:]) >= 0 and max(a[1:3]) <= m['source_chars'] and max(a[3:]) <= m['source_bits'], 'Copy preimage bounds differ')


def partitions(sequence, ancestry, matches, k):
    groups, eligible = [], np.zeros(len(sequence), bool)
    for i in range(k, len(sequence)):
        region = ancestry[i-k:i+1, 0].tolist()
        parents = matches[i-k:i+1].tolist()
        group = 3
        if all(region):
            if len(set(region)) > 1:
                group = 1
            elif min(parents) >= 0 and parents == list(range(parents[0], parents[0]+k+1)):
                group = 0
        eligible[i] = group == 0
        groups.append(group)
    return groups, eligible


def drift_replay(tables, bases, contexts, weights, stored, prefix):
    total, covered = weights.sum(axis=0), np.zeros(3)
    signed, absolute = np.zeros((3, 72)), np.zeros(3)
    n_available, support = 0, 0
    for begin in range(0, len(contexts), 256):
        cs, ww = contexts[begin:begin+256], weights[begin:begin+256]
        computed = [[literal.residual(t, b, c) for c in cs] for t, b in zip(tables, bases)]
        mass = np.asarray([[m for _, m in x] for x in computed], np.int64).T
        available = np.all(mass > 0, axis=1)
        rr = np.asarray([[r for r, _ in x] for x in computed])
        interaction = (rr[3]-rr[1])-(rr[2]-rr[0])
        interaction[~available] = np.nan
        name = f'{prefix}-b{begin//256:06}'
        expected = dict(contexts=np.asarray([literal.packed(c) for c in cs]), masses=mass,
            weights=ww, available=available, interaction=interaction, scale_drift23=rr[1]-rr[0])
        for key, value in expected.items():
            array_equal(value, stored[name+'-'+key])
        for i, valid in enumerate(available):
            if valid:
                covered += ww[i]
                absolute += ww[i]*math.fsum(abs(v) for v in interaction[i])/72
                signed += ww[i, :, None]*interaction[i]
        n_available += int(available.sum())
        support += int(np.all(mass >= 32, axis=1).sum())
    occupancy = []
    dictionary = set(contexts)
    for i, table in enumerate(tables):
        cm = literal.marginal(table)
        old = literal.marginal(tables[i % 2])
        outside = set(cm)-set(old)
        occupancy.append(dict(contexts=len(cm), visits=sum(cm.values()),
            shared_dictionary_mass=sum(v for c, v in cm.items() if c in dictionary),
            outside_source_contexts=len(outside), outside_source_mass=sum(cm[c] for c in outside)))
    return dict(contexts=len(contexts), available_rows=n_available, support32_rows=support,
        occupancy=occupancy, visits=[sum(t.values()) for t in tables],
        weights={name: dict(source_mass=float(total[i]), available_mass=float(covered[i]),
            available_fraction=float(covered[i]/total[i]) if total[i] else None,
            mean_abs_interaction=float(absolute[i]/covered[i]) if covered[i] else None,
            signed_interaction=(signed[i]/covered[i]).tolist() if covered[i] else None)
            for i, name in enumerate(('visits', 'ancestral-family', 'response-length'))})


def target_geometry(ancestry, matches, assignment, n, width, groups):
    labels = []
    for a in ancestry:
        labels.append(int(a[3]//width) if a[0] and a[3]//width == (a[4]-1)//width else -1)
    observed = defaultdict(list)
    expected = defaultdict(list)
    for i, p in enumerate(assignment):
        if p >= 0:
            expected[int(p)].append(i)
    for p, a, m in zip(labels, ancestry, matches):
        if p >= 0:
            observed[int(a[0]), p].append(int(m))
    good = np.asarray([[observed[image, p] == expected[p] for p in range(n)] for image in (1, 2)])
    censored = 0
    for group in groups:
        for image in range(2):
            values = good[image, group]
            if any(v != values[0] for v in values):
                good[image, group] = False
                censored += len(group)
    run = []
    for p, a in zip(labels, ancestry):
        item = (p, int(a[0])) if p >= 0 else (-1, 0)
        if run and item == run[-1]:
            continue
        if run and min(p, run[-1][0]) >= 0 and item[1] == run[-1][1] and p != run[-1][0]+1:
            run.append((-1, 0))
        run.append(item)
    return np.asarray(run, np.int64).reshape(-1, 2), good, censored


def predictor(state, sequence):
    require(all(state.get(k) == v for k, v in dict(schema_version=1, alphabet=72, alpha=.5,
                backoff=8., warmup=128, max_expansion=128).items()), 'Frozen predictor parameters differ')
    words = {}
    uni, pairs = Counter(sequence), Counter(zip(sequence, sequence[1:]))
    literal.equal([uni[z] for z in range(72)], state['unigram'])
    literal.equal([[pairs[u, z] for z in range(72)] for u in range(72)], state['transitions'])
    counts = {k: following(sequence, k)[0] for k in {len(c['word']) for c in state['contexts']}}
    for c in state['contexts']:
        context = tuple(c['word'])
        require(2 <= len(context) <= 4 and context not in words, 'Frozen context domain differs')
        following_counts = [counts[len(context)][context+(z,)] for z in range(72)]
        literal.equal(following_counts, c['counts'])
        words[context] = (following_counts, sum(following_counts))
    return words, state['transitions'], [sum(row) for row in state['transitions']]


def pair_score(head, tail, state):
    head, history = [int(x) for x in head if x >= 0], [int(x) for x in tail if x >= 0]
    if not head or not history:
        return [0., 0., 0., 0.]
    words, table, totals = state
    c, k, active = 0., 0., 0
    for z in head:
        last = history[-1]
        q = (table[last][z]+.5)/(totals[last]+36)
        found = next((words[tuple(history[-n:])] for n in (4, 3, 2)
                      if n <= len(history) and tuple(history[-n:]) in words), None)
        p = qa = q
        if found:
            row, mass = found
            p = (row[z]+8*q)/(mass+8)
            qa = (mass*table[last][z]/totals[last]+8*q)/(mass+8)
            active += 1
        c += math.log2(p/q)
        k += math.log2(p/qa)
        history.append(z)
    return [c, k, len(head), active]


def paired(heads, tails, edges, maps, model, guard=lambda: None):
    mappings = [list(range(len(heads))), *maps.tolist()]
    # Suffix oracle cache covers only actually requested edge pairs, never all pieces squared.
    requested = {(m[int(a)], m[int(b)]) for ee in edges for m in mappings for a, b in ee}
    cache = {}
    for i, (a, b) in enumerate(sorted(requested)):
        if i % 4096 == 0:
            guard()
        cache[a, b] = pair_score(heads[b], tails[a], model)
    result = np.full((2, len(mappings), 2, 8), np.nan)
    for i, m in enumerate(mappings):
        for d, ee in enumerate(edges):
            pairs = [(m[int(a)], m[int(b)]) for a, b in ee]
            counts = Counter(pairs)
            scores = [cache[p] for p in pairs]
            for q in (0, 1):
                valid = [(p, s) for p, s in zip(pairs, scores) if s[2]]
                weights = [1/counts[p] if q else 1. for p, _ in valid]
                denominator = math.fsum(weights)
                if denominator:
                    for j in (0, 1):
                        result[q, i, d, j] = math.fsum(w*s[j]/s[2] for w, (_, s) in zip(weights, valid))/denominator
                result[q, i, d, 2:] = [len(valid), len({p for p, _ in valid}),
                    sum(s[2] for s in scores), sum(s[3] for s in scores), denominator, len(requested)]
    return result


def summary(scores, maps, edges, unknown, unavailable, model, budget, view):
    rows = []
    old, new = [Counter(map(tuple, e)) for e in edges]
    distinct = len({tuple(m) for m in maps})
    for q, weight in enumerate(('visits', 'ancestral-edge-family')):
        obs, refs = scores[q, 0], scores[q, 1:]
        certificate = bool(old and new and old.keys() == new.keys() and not unknown and not unavailable)
        if not q and certificate:
            certificate = all(old[e]*sum(new.values()) == new[e]*sum(old.values()) for e in old)
        origins = len(set(edges[1].ravel().tolist()))
        row = dict(view=view, model=model, budget=budget, weighting=weight, origin_count=origins,
            references=len(maps), distinct_maps=distinct, unknown_edges=unknown,
            censored_images=unavailable, scope='certified-selected-operational-pieces', channels={})
        for j, name in enumerate(('C', 'K')):
            available = bool(np.all(np.isfinite(obs[:, j])) and np.all(np.isfinite(refs[:, :, j])))
            delta = float(obs[1, j]-obs[0, j]) if available else None
            changes = [float(b-a) for a, b in refs[:, :, j]] if available else []
            row['channels'][name] = dict(observed=obs[:, j].tolist() if available else [None, None],
                observed_delta=delta, reference_deltas=changes,
                double_contrast=delta-math.fsum(changes)/len(changes) if available else None,
                reference_range=[min(changes), max(changes)] if changes else None,
                metric_flat=(float(np.ptp(refs[:, 0, j])) <= 1e-12) if available else None,
                immobile=distinct == 1 and list(maps[0]) == list(range(maps.shape[1])),
                limited=origins < 32 or distinct < 16 or bool(unknown or unavailable),
                status=literal.change_status(delta, changes, certificate) if available else 'missing')
        rows.append(row)
    return rows


def verify_analysis(folder, prepared, source, target, ancestry, meta, cell, models, guard=lambda: None):
    folder, prepared = Path(folder), Path(prepared)
    validate_copy_geometry(source, target, ancestry, meta)
    frozen, desc, source_tokens, maps = verify_prepare(prepared, source, meta, cell)
    target_tokens = [symbols(t, 1 << cell[v]) for t, v in zip(target, ('low', 'high'))]
    seq = [*source_tokens, *target_tokens]
    matches = [matches_for(s, t, a) for s, t, a in zip(source, target, ancestry)]
    masks = masks_for(source, target, ancestry, matches)
    actual = literal.read(folder/'result.json')
    literal.equal(cell, actual['cell'])
    require(actual['snapshot_reads'] == 0 and actual['descriptive_only'] and actual['retrospective'], 'Source-result scope differs')
    literal.equal([len(s) for s in source], actual['source_events'])
    literal.equal([len(t) for t in target], actual['target_events'])
    literal.equal([int(np.count_nonzero(m >= 0)) for m in matches], actual['matched_events'])
    literal.equal([int(m.sum()) for m in masks], actual['comparable_events'])
    with np.load(folder/'correspondence.npz', allow_pickle=False) as f:
        for i, m in enumerate(matches): array_equal(m, f[f'matches-{i}'])
        for i, m in enumerate(masks): array_equal(m, f[f'comparable-mask-{i}'])
        s_overlap, s_support = overlaps(*source)
        t_overlap, t_support = overlaps(*target)
        array_equal(s_overlap, f['source-overlap'])
        array_equal(t_overlap, f['target-overlap'])
    literal.equal(dict(B23=s_support, B24=t_support), actual['support_overlap'])
    expected_drift = {}
    first_eligible = [partitions(a, anc, m, 1)[1] for a, anc, m in zip(target_tokens, ancestry, matches)]
    base_native = [following(a, 1)[0] for a in seq]
    base_aligned = [following(a, 1, masks[i], first_eligible[i-2] if i >= 2 else None)[0] for i, a in enumerate(seq)]
    with np.load(folder/'counts.npz', allow_pickle=False) as counts, np.load(folder/'residual_drift.npz', allow_pickle=False) as drifts:
        for k in (1, 2, 3, 4):
            guard()
            eligible = []
            for v in range(2):
                groups, allowed = partitions(target_tokens[v], ancestry[v], matches[v], k)
                eligible.append(allowed)
                literal.equal([groups.count(g) for g in range(4)], actual['partition_counts'][f'{v}-{k}'])
                for g in range(4):
                    c = Counter(tuple(target_tokens[v][i-k:i+1]) for i in range(k, len(target_tokens[v])) if groups[i-k] == g)
                    keys = np.asarray([literal.packed(w) for w in sorted(c)], np.uint32)
                    mass = np.asarray([c[w] for w in sorted(c)], np.int64)
                    array_equal(keys, counts[f'partition{v}-k{k}-g{g}-keys'])
                    array_equal(mass, counts[f'partition{v}-k{k}-g{g}-counts'])
            common, w = weights(source, source_tokens, k)
            for lens in ('native', 'comparable-preimage'):
                tt = []
                for i, a in enumerate(seq):
                    table, pos = following(a, k, masks[i] if lens != 'native' else None,
                               eligible[i-2] if lens != 'native' and i >= 2 else None)
                    literal.check_counts({n: counts[f'{lens}-n{i}-k{k}-{n}'] for n in ('keys', 'counts', 'positions')}, table, pos)
                    tt.append(table)
                prefix = f'{lens}-k{k}'
                expected_drift[prefix] = drift_replay(tt, base_native if lens == 'native' else base_aligned, common, w, drifts, prefix)
    literal.equal(expected_drift, actual['drift'])
    rows, ledgers = [], {}
    with np.load(folder/'order_scores.npz', allow_pickle=False) as stored:
        for v, view in enumerate(('low', 'high')):
            n = frozen['pieces']
            occurrences, good, censored = target_geometry(ancestry[v], matches[v], desc[v]['assignment'], n, frozen['width_bits'], frozen['groups'])
            se = [(i, i+1) for i in range(n-1)]
            te, unknown = [], 0
            for a, b in zip(occurrences, occurrences[1:]):
                if min(a[0], b[0]) < 0: unknown += 1
                elif good[a[1]-1, a[0]] and good[b[1]-1, b[0]]: te.append((a[0], b[0]))
            raw = [len(se), len(te)]
            heads, tails = desc[v]['heads'], desc[v]['tails']
            ee = [np.asarray([(a, b) for a, b in e if tails[a, 0] >= 0 and heads[b, 0] >= 0], np.int64).reshape(-1, 2) for e in (se, te)]
            unavailable = int(np.count_nonzero(~good))+sum(heads[i, 0] < 0 or tails[i, 0] < 0 for i in range(n))
            for name, value in dict(source_edges=ee[0], target_edges=ee[1], occurrences=occurrences, available=good).items():
                array_equal(value, stored[view+'-'+name])
            ledgers[view] = dict(source_edges=len(ee[0]), target_edges=len(ee[1]), unknown_edges=unknown,
                class_censored_images=censored, unavailable_images_or_descriptors=unavailable,
                raw_edge_counts=raw, source_origins=n, nonempty_origins=int(np.count_nonzero(heads[:, 0] >= 0)))
            for model in ('F3', 'F4'):
                for budget in (65536, 262144):
                    guard()
                    key = f'{view}-{model}-{budget}'
                    values = paired(heads, tails, ee, maps, predictor(models[key], source_tokens[v]), guard)
                    array_equal(values, stored[key])
                    rows.extend(summary(values, maps, ee, unknown, unavailable, model, budget, view))
    literal.equal(ledgers, actual['order_ledgers'])
    literal.equal(rows, actual['order_rows'])
    require(len(rows) == 16, 'Incomplete source order domain')
    return dict(order_rows=len(rows), reference_pairs=sum(len(maps) for _ in rows), verified=True)


def member(root, record, limit=64 << 20):
    root = Path(root).resolve()
    p = (root/record['path']).resolve()
    require(root in p.parents and p.is_file() and p.stat().st_size <= limit, 'External source path/size differs')
    require(literal.sha(p) == record['sha256'], 'External source digest differs')
    return p


def read_events(identity, binding, depth):
    root, refs = identity['source'], binding[f'B{depth}']
    receipt = literal.read(member(root, refs['receipt'], 8 << 20))
    meta = receipt['payload']
    # Receipt hashes are already bound by the source manifest, but its payload
    # is also canonicalized independently to check the declared internal digest.
    import json
    canonical = (json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    require(receipt['identity'] == identity['parent_identity']
            and receipt['payload_sha256'] == hashlib.sha256(canonical).hexdigest().upper(), 'External receipt binding differs')
    require(meta['depth'] == depth and meta['key'] == f'B{depth}-{binding["key"]}', 'External panel depth/key differs')
    require(all(meta.get(k) == v for k, v in binding['panel'].items()), 'External panel geometry differs')
    e = np.load(member(root, refs['events']), mmap_mode='r', allow_pickle=False)
    require(e.dtype == np.dtype('int64') and e.shape == (meta['events'], 9), 'External event schema differs')
    require(meta['event_fields'] == ['start', 'stop', 'bit_start', 'bit_stop', 'rank', 'value', 'crossed_cuts', 'gap_chars', 'gap_bits'], 'External event fields differ')
    require(np.all(e[:, :4] >= 0) and np.all(e[:, 0] < e[:, 1]) and np.all(e[:, 2] < e[:, 3])
            and np.all(e[:, 1] <= meta['source_chars']) and np.all(e[:, 3] <= meta['source_bits'])
            and np.all(e[:, 4] >= 1) and np.all(e[:, 4] <= meta['horizon'])
            and np.all((e[:, 5] == 0) | (e[:, 5] == 1)), 'External event values/supports differ')
    if len(e):
        require(np.all(e[1:, 0] >= e[:-1, 1]) and np.all(e[1:, 2] >= e[:-1, 3]), 'External event ordering differs')
        require(e[0, 7] == e[0, 0] and e[0, 8] == e[0, 2]
                and np.array_equal(e[1:, 7], e[1:, 0]-e[:-1, 1])
                and np.array_equal(e[1:, 8], e[1:, 2]-e[:-1, 3]), 'External gaps differ')
    ancestry = None
    if depth == 24:
        ancestry = np.load(member(root, refs['lineage']), mmap_mode='r', allow_pickle=False)
        require(ancestry.dtype == np.dtype('int64') and ancestry.shape == (len(e), 5), 'External lineage schema differs')
        _, parent, _ = read_events(identity, binding, 23)
        for event, a in zip(e, ancestry):
            require(a[0] in (0, 1, 2), 'External lineage kind differs')
            if not a[0]: require(list(a[1:]) == [-1]*4, 'External unknown sentinel differs')
            else:
                shift = [0]*4 if a[0] == 1 else [parent['source_chars']+2]*2+[parent['source_bits']+1]*2
                require(list(event[:4]-shift) == list(a[1:]), 'External copy translation differs')
    return e, meta, ancestry


def verify_cell(folder, identity, task, guard=lambda: None):
    folder, stage = Path(folder), identity['stage']
    guard()
    if stage == 'fixtures':
        with np.load(folder/'fixture_inputs.npz', allow_pickle=False) as f:
            source = [f[f'source{i}'] for i in range(2)]
            target = [f[f'target{i}'] for i in range(2)]
            ancestry = [f[f'ancestry{i}'] for i in range(2)]
        spec = literal.read(folder/'fixture.json')
        require(spec['kind'] == task['kind'], 'Fixture kind differs')
        meta, cell = spec['meta'], spec['cell']
        prepared = folder
        models = {f'{v}-{m}-{b}': literal.read(folder/f'{v}-{m}-{b}.json')
                  for v in ('low', 'high') for m in ('F3', 'F4') for b in (65536, 262144)}
    else:
        source, meta = [], []
        for binding in task['bindings']:
            e, m, _ = read_events(identity, binding, 23)
            target_meta = literal.read(member(identity['source'], binding['B24']['receipt'], 8 << 20))['payload']
            require(target_meta['source_bits'] >= 2*m['source_bits']+1
                    and target_meta['source_chars'] >= 2*m['source_chars']+2, 'Certified image geometry is incomplete')
            source.append(e)
            meta.append(m)
        cell = task['cell']
        for view, binding in zip(('low', 'high'), task['bindings']):
            require(binding['panel'] == dict(horizon=cell['horizon'], phase_quarters=cell['phase_quarters'],
                    ownership=cell['ownership'], ell=1 << cell[view]), 'Source cell/panel pairing differs')
        if stage == 'prepare':
            verify_prepare(folder, source, meta, cell)
            for view in ('low', 'high'):
                for model in ('F3', 'F4'):
                    for budget in (65536, 262144):
                        key = f'{view}-{model}-{budget}'
                        external = literal.read(member(identity['models'], task['model_records'][key], 1 << 20))
                        literal.equal(external, literal.read(folder/(key+'.json')))
                        predictor(external, symbols(source[('low', 'high').index(view)], 1 << cell[view]))
            return dict(verified=True, order_rows=0, reference_pairs=0)
        target, ancestry = [], []
        for binding in task['bindings']:
            e, _, a = read_events(identity, binding, 24)
            target.append(e)
            ancestry.append(a)
        prepared = Path(identity['prepared'])/'cells'/task['key']
        models = {key: literal.read(member(identity['models'], record, 1 << 20))
                  for key, record in task['model_records'].items()}
    checked = verify_analysis(folder, prepared, source, target, ancestry, meta, cell, models, guard)
    if stage == 'fixtures':
        actual = literal.read(folder/'result.json')
        frozen = literal.read(folder/'frozen.json')
        checks = dict(complete_domain=len(actual['order_rows']) == 16,
            three_weights=all(set(d['weights']) == {'visits', 'ancestral-family', 'response-length'} for d in actual['drift'].values()),
            partition_conservation=all(sum(actual['partition_counts'][f'{v}-{k}']) == max(0, len(target[v])-k)
                                       for v in range(2) for k in (1, 2, 3, 4)))
        kind = task['kind']
        if kind == 'native-copy': checks['all_copy_events_matched'] = actual['matched_events'] == actual['target_events']
        elif kind == 'phase-censored': checks['phase_selection_visible'] = any(d['unavailable_images_or_descriptors'] for d in actual['order_ledgers'].values())
        elif kind == 'unknown-and-boundary': checks['unknown_not_promoted'] = any(actual['partition_counts'][f'{v}-1'][3] for v in range(2))
        elif kind == 'heterogeneous-availability': checks['whole_class_censored'] = any(d['class_censored_images'] for d in actual['order_ledgers'].values())
        elif kind == 'partial-crossing':
            with np.load(folder/'frozen.npz') as f: checks['crossing_not_trimmed'] = bool(np.any(f['piece0-assignment'] < 0))
        elif kind == 'immobile': checks['immobile_not_positive'] = frozen['pieces'] == 1 and all(r['channels']['C']['immobile'] for r in actual['order_rows'])
        elif kind == 'empty-target': checks['missing_not_zero'] = all(r['channels']['C']['observed_delta'] is None for r in actual['order_rows'])
        elif kind == 'missing-context': checks['absent_context_not_imputed'] = actual['drift']['native-k4']['available_rows'] == 0
        checks = {k: bool(v) for k, v in checks.items()}
        literal.equal(checks, literal.read(folder/'activity.json'))
        require(all(checks.values()), 'Source fixture activity failed')
        checked['activity_passed'] = True
    return checked


def domain(identity):
    if identity['stage'] == 'fixtures':
        kinds = ('native-copy', 'phase-censored', 'unknown-and-boundary', 'heterogeneous-availability',
                 'partial-crossing', 'immobile', 'empty-target', 'missing-context')
        require(identity['tasks'] == [dict(key=k, kind=k) for k in kinds], 'Incomplete fixture domain')
    else:
        scales = tuple(range(20, 37, 2))
        pairs = sorted(set(zip(scales, scales[1:])) | {(24, f) for f in scales if f > 24})
        expected = [dict(horizon=h, phase_quarters=p, ownership=o, low=g, high=f)
                    for h in (16, 32) for p in range(4) for o in ('left', 'right') for g, f in pairs]
        require([t['cell'] for t in identity['tasks']] == expected, 'Incomplete source scale domain')
        for t in identity['tasks']:
            c = t['cell']
            require(t['key'] == f'h{c["horizon"]}-p{c["phase_quarters"]}-{c["ownership"]}-f{c["low"]}-{c["high"]}', 'Source cell key differs')


def check_receipt(folder, identity, task, checked):
    import json
    receipt = literal.read(Path(folder)/'checkpoint.json')
    canonical = lambda v: (json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    digest = lambda v: hashlib.sha256(canonical(v)).hexdigest().upper()
    require(receipt['identity'] == digest(identity) and receipt['stage'] == identity['stage']
            and receipt['key'] == task['key'], 'Independent checkpoint identity differs')
    require(receipt['payload_sha256'] == digest(receipt['payload']), 'Independent payload digest differs')
    if identity['stage'] == 'prepare':
        frozen = literal.read(Path(folder)/'frozen.json')
        expected = dict(pieces=frozen['pieces'], order_rows=0, source_only=True, target_values_read=0)
    elif identity['stage'] == 'fixtures':
        expected = dict(order_rows=checked['order_rows'], source_only=False, synthetic_only=True,
                        passed=True, checks=literal.read(Path(folder)/'activity.json'))
    else:
        expected = dict(order_rows=checked['order_rows'], source_only=False, descriptive_only=True)
    literal.equal(expected, receipt['payload'])
