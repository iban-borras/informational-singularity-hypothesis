"""Independent B6c replay: reverse suffix trie, literal counts and copy oracle.

No imports of the B6c executor, learner, probability tables or forward automaton.
"""
import hashlib
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

from .finite_memory_verify import inventory, oracle, read, require, sha


NAMES = ('F1', 'F2', 'F3', 'F4', 'F8', 'F16', 'F32', 'S32')
CHANNELS = ('prediction', 'own_m0', 'own_f1', 'qa', 'local_m0', 'local_f1', 'local_family')
SC = tuple(range(20, 37, 2))


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def reverse_trie(state):
    oracle(state, [])  # Independent schema and probability-normalization checks.
    children, terminal = [{}], [-1]
    for cid, c in enumerate(state['contexts']):
        node = 0
        for symbol in reversed(c['word']):
            if symbol not in children[node]:
                children[node][symbol] = len(children)
                children.append({})
                terminal.append(-1)
            node = children[node][symbol]
        require(terminal[node] == -1, 'Duplicate suffix')
        terminal[node] = cid
    edges = np.full((len(children), 72), -1, np.int64)
    for node, row in enumerate(children):
        for a, nxt in row.items():
            edges[node, a] = nxt
    counts = np.asarray([c['counts'] for c in state['contexts']], np.int64).reshape(-1, 72)
    return edges, np.asarray(terminal, np.int64), counts


@njit(cache=True)
def replay(a, uni, table, edges, terminal, counts):
    out = np.empty((len(a), 4), np.float64)
    used = np.zeros(len(a), np.int16)
    u_total, totals = uni.sum(), table.sum(axis=1)
    masses = counts.sum(axis=1)
    for i in range(len(a)):
        symbol = a[i]
        p0 = (uni[symbol]+.5)/(u_total+36)
        p1 = p0 if i == 0 else (table[a[i-1], symbol]+.5)/(totals[a[i-1]]+36)
        hit, width, node = -1, 0, 0
        for k in range(1, min(i, 128)+1):
            node = edges[node, a[i-k]]
            if node < 0:
                break
            if terminal[node] >= 0:
                hit, width = terminal[node], k
        pp, pq = p1, p1
        if hit >= 0:
            mass, last = masses[hit], a[i-1]
            pp = (counts[hit, symbol]+8*p1)/(mass+8)
            pq = (mass*table[last, symbol]/totals[last]+8*p1)/(mass+8)
            used[i] = width
        out[i, 0], out[i, 1] = -math.log2(pp), -math.log2(p0)
        out[i, 2], out[i, 3] = -math.log2(p1), -math.log2(pq)
    return out, used


def trace(state, a, compiled=None):
    arrays = reverse_trie(state) if compiled is None else compiled
    return replay(np.asarray(a, np.int64), np.asarray(state['unigram'], np.int64),
                  np.asarray(state['transitions'], np.int64), *arrays)


@njit(cache=True)
def retained_counts(a, edges, terminal, number):
    counts = np.zeros((number, 72), np.int64)
    for i in range(len(a)):
        node = 0
        for k in range(1, min(i, 128)+1):
            node = edges[node, a[i-k]]
            if node < 0:
                break
            cid = terminal[node]
            if cid >= 0:
                counts[cid, a[i]] += 1
    return counts


def verify_fit(folder, guard=lambda: None):
    folder = Path(folder)
    segments = read(folder/'segments.json')
    seqs, u, t = [], np.zeros(72, np.int64), np.zeros((72, 72), np.int64)
    for record in segments:
        a = np.load(folder/f'train-{record["exponent"]}.npy', allow_pickle=False)
        require(a.dtype == np.uint8 and a.ndim == 1 and np.all(a < 72), 'Training token domain differs')
        require(len(a) == record['tokens'] and hashlib.sha256(a.tobytes()).hexdigest().upper() ==
                record['token_sha256'], 'Training token digest differs')
        su, st = np.bincount(a, minlength=72), np.zeros((72, 72), np.int64)
        for b, c in zip(a[:-1], a[1:]):
            st[b, c] += 1
        require(su.tolist() == record['unigram'] and st.tolist() == record['transitions'], 'Segment counts differ')
        u += su
        t += st
        seqs.append(a)
    for budget in (65536, 262144):
        for name in NAMES:
            guard()
            path = folder/f'{name}-{budget}.json'
            state = read(path)
            require(path.read_bytes() == canonical(state) and path.stat().st_size <= budget, 'State cost/encoding differs')
            require(state['unigram'] == u.tolist() and state['transitions'] == t.tolist(), 'Pooled base counts differ')
            if name != 'S32':
                require(all(len(c['word']) == int(name[1:]) for c in state['contexts']), 'Family order differs')
            edges, terminal, counts = reverse_trie(state)
            contributions = [retained_counts(a.astype(np.int64), edges, terminal, len(counts)) for a in seqs]
            combined = sum(contributions, np.zeros_like(counts))
            require(np.array_equal(combined, counts), 'Retained segmented following counts differ')
            ledger = read(folder/f'{name}-{budget}-contributions.json')
            expected = [dict(word=c['word'], mass=int(combined[i].sum()),
                segment_mass=[int(part[i].sum()) for part in contributions]) for i, c in enumerate(state['contexts'])]
            require(ledger == expected, 'Source contribution ledger differs')
    return sum(map(len, seqs))


@njit(cache=True)
def copy_oracle(training, training_tokens, target, tokens, ancestry, used):
    hits = np.zeros(len(tokens), np.int16)
    for i in range(128, len(tokens)):
        lo = i-max(1, int(used[i]))
        if ancestry[i, 0] == 0:
            continue
        okay = True
        for j in range(lo, i+1):
            if ancestry[j, 0] != ancestry[i, 0]:
                okay = False
        if not okay:
            continue
        # Lower-bound search written independently of the forward executor.
        left, right = 0, len(training)
        coordinate = ancestry[lo, 1]
        while left < right:
            mid = (left+right)//2
            if training[mid, 0] < coordinate:
                left = mid+1
            else:
                right = mid
        while left < len(training) and training[left, 0] == coordinate:
            if left+i-lo < len(training):
                equal = True
                for j in range(lo, i+1):
                    k = left+j-lo
                    for c in range(4):
                        if training[k, c] != ancestry[j, c+1]:
                            equal = False
                    if (training[k, 4] != target[j, 4] or training[k, 5] != target[j, 5]
                            or training_tokens[k] != tokens[j]):
                        equal = False
                if equal:
                    hits[i] += 1
            left += 1
    return hits


def copy_partition(training, target, tokens, ancestry, used):
    hits = np.zeros(len(tokens), np.int16)
    for a, x in training:
        hits += copy_oracle(a, x, target, tokens, ancestry, used)
    region = np.zeros(len(tokens), np.int8)
    # Each maximal same-kind run, not the answer's kind alone.
    boundary = 0
    for i, kind in enumerate(ancestry[:, 0]):
        if i == 0 or kind != ancestry[i-1, 0]:
            boundary = i
        if i >= 128 and kind and i-max(1, int(used[i])) >= boundary:
            region[i] = kind
    parts = np.where(region == 0, 0, np.where(hits == 0, 1, 2))
    return region, parts, hits


def near(a, b, what):
    if b is None:
        require(a is None, what)
    else:
        require(np.allclose(a, b, rtol=1e-12, atol=1e-9), what)


def check_rows(rows, state, local, tokens, supports, ancestry, training, compiled=None):
    losses, used = trace(state, tokens, compiled)
    local_losses, _ = trace(local, tokens)
    values = np.column_stack((losses, local_losses[:, 1:3], local_losses[:, 0]))
    region, parts, hits = copy_partition(training, supports, tokens, ancestry, used)
    uni, table = np.asarray(state['unigram']), np.asarray(state['transitions'])
    def sums(ids):
        return [math.fsum(values[ids, col].tolist()) for col in range(7)]
    require([r['q'] for r in rows] == [1, 4, 16, 64], 'q domain differs')
    for row in rows:
        q = row['q']
        ix = np.arange(128, len(tokens)//q*q, q, dtype=np.int64)
        n, total = len(ix), sums(ix)
        require(row['n'] == n and row['positions_sha256'] ==
                hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest().upper(), 'Scored positions differ')
        for c, s in zip(CHANNELS, total):
            near(row[c+'_sum'], s, 'Independent loss sum differs: '+c)
        p, _, own, qa, _, lf, local_family = total
        expected = dict(loss_mean=p/n, A=(lf-p)/n, G=(own-p)/n, K=(qa-p)/n,
                        E=(p-local_family)/n, D=(own-lf)/n) if n else dict.fromkeys(('loss_mean', 'A', 'G', 'K', 'E', 'D'))
        for c, s in expected.items():
            if n:
                pairs = dict(A=(lf, p), G=(own, p), K=(qa, p), E=(p, local_family), D=(own, lf))
                tolerance = (1e-9+1e-12*abs(p))/n if c == 'loss_mean' else (
                    2e-9+1e-12*sum(abs(v) for v in pairs[c]))/n
                require(abs(row[c]-s) <= tolerance, 'Contrast differs: '+c)
                near(row[c+'_tolerance'], tolerance, 'Propagated mean tolerance differs')
            else:
                require(row[c] is None and row[c+'_tolerance'] is None, 'Empty mean/tolerance differs')
        require(row['context_answers'] == int(np.count_nonzero(used[ix]))
                and row['fallback_answers']+row['context_answers'] == n, 'Context use differs')
        require(row['retained_bytes'] == len(canonical(state)) and
                row['local_retained_bytes'] == len(canonical(local)), 'Charged bytes differ')
        require(row['state_sha256'] == hashlib.sha256(canonical(state)).hexdigest().upper()
                and row['local_state_sha256'] == hashlib.sha256(canonical(local)).hexdigest().upper(), 'State binding differs')
        require(row['training_tokens'] == int(uni.sum()) and row['target_tokens'] == len(tokens), 'Token counts differ')
        require(row['sparse_training'] == (uni.sum() < 128) and row['sparse_support'] == (n < 1024)
                and row['support_128'] == (n >= 128) and row['support_4096'] == (n >= 4096), 'Support flags differ')
        require(row['known_symbol_answers'] == int(np.count_nonzero(uni[tokens[ix]])) and
                row['known_transition_answers'] == int(np.count_nonzero(table[tokens[ix-1], tokens[ix]])), 'Coverage differs')
        require(row['tail_tokens'] == len(tokens) % q and row['retained_contexts'] == len(state['contexts']), 'State/tail counts differ')
        spans = supports[ix, 3]-supports[ix-np.maximum(used[ix], 1), 2]
        require(row['span_bits_min'] == (int(spans.min()) if n else None) and
                row['span_bits_max'] == (int(spans.max()) if n else None), 'Original support extent differs')
        near(row['span_bits_quantiles'], np.quantile(spans, [0, .25, .5, .75, 1]).tolist() if n else [], 'Support quantiles differ')
        require(row['copy_matches'] == int(np.count_nonzero(hits[ix])) and
                row['copy_multiple_matches'] == int(np.count_nonzero(hits[ix] > 1)), 'Copy match counts differ')
        groups = dict(lengths=[(int(k), ix[used[ix] == k]) for k in sorted(set(used[ix].tolist()))],
            symbols=[(int(k), ix[tokens[ix] == k]) for k in sorted(set(tokens[ix].tolist()))],
            copy=[((kind, cat), ix[(region[ix] == kind) & (parts[ix] == cat)])
                  for kind in range(3) for cat in range(3)])
        for label, groupset in groups.items():
            stored = row['diagnostics'][label]
            require(len(stored) == len(groupset), 'Diagnostic domain differs')
            for record, (key, ids) in zip(stored, groupset):
                require(record['n'] == len(ids), 'Diagnostic count differs')
                if label == 'copy':
                    require((record['region'], record['category']) == (key[0],
                        ('unknown-or-mixed', 'certified-unmatched', 'exact-indexed-copy')[key[1]]), 'Copy stratum differs')
                else:
                    require(record['length' if label == 'lengths' else 'symbol'] == key, 'Diagnostic key differs')
                near(record['sums'], sums(ids), 'Diagnostic primitive loss differs')
    return len(rows), len(tokens)


def slot_key(slot):
    return f'h{slot["horizon"]}-p{slot["phase_quarters"]}-{slot["ownership"]}'


def panel_key(slot, e):
    return f'e{e}-p{slot["phase_quarters"]}-{slot["ownership"]}-h{slot["horizon"]:02}'


def load_events(identity, key, depth):
    binding = next(b for b in identity['bindings'] if b['key'] == key)
    record = binding['B'+str(depth)]
    root = Path(identity['source_run'])
    for name in ('events', 'lineage', 'receipt'):
        path = (root/record[name]['path']).resolve()
        require(root.resolve() in path.parents and sha(path) == record[name]['sha256'], 'Pinned event input differs')
    a = np.load(root/record['events']['path'], allow_pickle=False)
    lineage = np.load(root/record['lineage']['path'], allow_pickle=False) if depth == 24 else None
    return a, lineage


def synthetic_support(a):
    out = np.zeros((len(a), 9), np.int64)
    out[:, 0] = out[:, 2] = np.arange(len(a))
    out[:, 1] = out[:, 3] = np.arange(1, len(a)+1)
    out[:, 4], out[:, 5], out[:, 6] = 1, a, 1
    return out


def synthetic_reference(family, seed, e, split, n):
    namespace = ['B6c-v1', 'copy-dictionary', seed] if family == 'copy' else ['B6c-v1', family, seed, e, split]
    h = hashlib.sha256(canonical(namespace)).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(h, 'big')))
    if family == 'drift':
        return np.array(rng.random(n) < (1/8, 1/4, 1/2, 7/8)[(e-20)//2], dtype=np.uint8)
    if family == 'copy':
        dictionary = rng.integers(0, 2, (8, 32), dtype=np.uint8)
        word = [0]
        for level in range(8):
            old = list(word)
            word.extend([level % 8])
            word.extend(old)
        expanded = np.array([bit for index in word for bit in dictionary[index]], np.uint8)
        return expanded[np.arange(n) % len(expanded)]
    values = rng.integers(0, 2, n, dtype=np.uint8)
    innovations = rng.random(n-4)
    for j, innovation in enumerate(innovations, 4):
        bit = int(values[j-4])
        if innovation < .125:
            bit = 1-bit
        if family == 'specific' and e == 26:
            bit = 1-bit
        values[j] = bit
    return values


def check_token_map(a, tokens, exponent):
    require(len(a) == len(tokens), 'Event/token length differs')
    width = 2**exponent
    thresholds = np.array([1, 2, 4, 8, 16, 32])
    r = np.searchsorted(thresholds, a[:, 4], side='left')
    spans = a[:, 3]-a[:, 2]
    b = np.searchsorted(np.array([width//4, width//2, width, 2*width, 4*width]), spans, side='right')
    require(np.array_equal(2*(6*r+b)+a[:, 5], tokens), 'Independent scale/token map differs')


def check_tables(root, rows, summary, identity):
    with (root/'scores.csv').open(newline='', encoding='utf-8') as stream:
        table = list(csv.DictReader(stream))
    expected = []
    for r in rows:
        flat = {k: ('' if v is None else str(v)) for k, v in r.items() if k != 'diagnostics'}
        flat['span_bits_quantiles'] = ' '.join(map(str, r['span_bits_quantiles']))
        expected.append(flat)
    require(table == expected, 'Merged CSV differs from the fully replayed task rows')
    if identity['stage'] == 'synthetic':
        expected_checks = []
        for family in ('shared', 'specific'):
            for seed in range(1, 9):
                for budget in (65536, 262144):
                    chosen = [r for r in rows if r['family'] == family and r['seed'] == seed
                        and r['instrument'] == 'shared' and r['target_scale'] == 26
                        and r['model'] == 'F4' and r['budget_bytes'] == budget and r['q'] == 1]
                    require(len(chosen) == 1, 'Activity-check domain differs')
                    value = chosen[0]['G' if family == 'shared' else 'E']
                    expected_checks.append(dict(family=family, seed=seed, budget_bytes=budget,
                        metric='own_f1_gain' if family == 'shared' else 'penalty_vs_local',
                        value=value, threshold=.05, passed=value >= .05))
        require(summary['activity_checks'] == expected_checks and summary['activity_passed'] ==
                all(c['passed'] for c in expected_checks), 'Synthetic activity ruling differs')
        return
    groups, macros = defaultdict(list), defaultdict(list)
    for r in rows:
        for population in ('all', 'adequate'):
            if population == 'adequate' and (r['sparse_support'] or r['sparse_training']):
                continue
            key = (population, r['instrument'], str(r['source_scale']), r['target_scale'], r['model'],
                   r['budget_bytes'], r['horizon'], r['q'])
            groups[key].append(r)
            if r['n']:
                mk = (population, r['instrument'], str(r['source_scale']), r['model'], r['budget_bytes'],
                      r['horizon'], r['phase_quarters'], r['ownership'], r['q'])
                macros[mk].append(r)
    for filename, expected_groups, names in (
            ('aggregates.csv', groups, ('population', 'instrument', 'source_scale', 'target_scale', 'model', 'budget_bytes', 'horizon', 'q')),
            ('scale_macro.csv', macros, ('population', 'instrument', 'source_scale', 'model', 'budget_bytes', 'horizon', 'phase_quarters', 'ownership', 'q'))):
        with (root/filename).open(newline='', encoding='utf-8') as stream:
            aggregates = list(csv.DictReader(stream))
        require(len(aggregates) == len(expected_groups), 'Aggregate domain size differs')
        for row, (key, group) in zip(aggregates, sorted(expected_groups.items())):
            require(tuple(row[n] for n in names) == tuple(map(str, key)), 'Aggregate key differs')
            selected = [r for r in group if r['n']]
            n = sum(r['n'] for r in selected)
            require(int(row['n']) == n, 'Aggregate answer count differs')
            for m in ('loss_mean', 'A', 'G', 'K', 'E', 'D'):
                aw = math.fsum(r[m]*r['n'] for r in selected)/n if n else None
                equal = math.fsum(r[m] for r in selected)/len(selected) if selected else None
                for suffix, val in (('_answer_weighted', aw),
                                    ('_scale_macro' if filename == 'scale_macro.csv' else '_equal_panel', equal)):
                    near(float(row[m+suffix]) if row[m+suffix] else None, val, 'Aggregate weighting differs')
            if filename == 'aggregates.csv':
                require(int(row['panels']) == len(group) and int(row['scored_panels']) == len(selected)
                        and int(row['empty_panels']) == len(group)-len(selected), 'Aggregate support counts differ')
                for eps in (0, .01, .05):
                    expected_count = sum(r['E'] <= (r['E_tolerance'] if eps == 0 else eps) for r in selected)
                    require(int(row['E_le_'+str(eps)]) == expected_count, 'Penalty-coverage count differs')
            else:
                require(int(row['target_scales']) == len(selected), 'Scale macro domain differs')
    portfolios = read(root/'portfolios.json')
    require(len(portfolios) == 512, 'Portfolio domain size differs')
    seen = set()
    for r in portfolios:
        slot = {k: r[k] for k in ('horizon', 'phase_quarters', 'ownership')}
        key = (slot_key(slot), r['model'], r['budget_bytes'], r['domain'])
        require(key not in seen, 'Duplicate portfolio')
        seen.add(key)
        scales = SC if r['domain'] == 'all-nine' else SC[3:]
        shared = read(Path(identity['prepared_run'])/'panels'/slot_key(slot)/f'{r["model"]}-{r["budget_bytes"]}.json')
        states = [read(Path(identity['b6b_prepared_run'])/'panels'/panel_key(slot, e)/f'{r["model"]}-{r["budget_bytes"]}.json') for e in scales]
        ids = [hashlib.sha256(canonical(s)).hexdigest().upper() for s in states]
        sid = hashlib.sha256(canonical(shared)).hexdigest().upper()
        require(r['shared_predictive_bytes'] == len(canonical(shared)) and
                r['independent_predictive_bytes'] == sum(len(canonical(s)) for s in states), 'Portfolio charged bytes differ')
        require(r['routing'] == dict(scales=list(scales), shared_state=sid, independent_states=ids), 'Portfolio identities differ')
        require(r['shared_routing_bytes'] == len(canonical(dict(target_scales=list(scales), state=sid))) and
                r['independent_routing_bytes'] == len(canonical(dict(target_scales=list(scales), states=ids))), 'Routing costs differ')


def verify(root, expected=None, progress=lambda *args: None):
    root = Path(root)
    manifest = inventory(root, expected)
    identity, summary = read(root/'identity.json'), read(root/'summary.json')
    require(manifest['identity_sha256'] == hashlib.sha256(canonical(identity)).hexdigest().upper(), 'Identity binding differs')
    stage, rows_checked, tokens_checked = identity['stage'], 0, 0
    required_slots = [dict(horizon=h, phase_quarters=p, ownership=o) for h in (16, 32) for p in range(4) for o in ('left', 'right')]
    required_keys = ([f'{f}-seed{s}' for f in ('shared', 'specific', 'drift', 'copy') for s in range(1, 9)] if stage == 'synthetic' else
        [slot_key(s) for s in required_slots] if stage == 'prepare' else
        [slot_key(s)+'--'+str(e) for s in required_slots for e in (*SC, 'shared')])
    require(identity['keys'] == required_keys, 'Declared task domain differs')
    if stage != 'synthetic':
        for name in ('b6_prepared_run', 'b6b_prepared_run'):
            inventory(identity[name], identity['pinned_manifests'][name])
        source_manifest = Path(identity['source_run'])/'manifest.json'
        require(sha(source_manifest) == identity['pinned_manifests']['source_run'], 'Pinned B5 manifest differs')
        old_source = read(source_manifest)
        for binding in identity['bindings']:
            for depth in ('B23', 'B24'):
                for record in binding[depth].values():
                    require(old_source['artifacts'][record['path']] == record['sha256'], 'B5 binding differs from pinned manifest')
        if stage == 'evaluate':
            inventory(identity['b6b_evaluated_run'], identity['pinned_manifests']['b6b_evaluated_run'])
            inventory(identity['prepared_run'], identity['prepared_manifest_sha256'])
            print('[verify shared counts] Replaying all 16 B23 segmented fits before target losses', flush=True)
            for slot in required_slots:
                verify_fit(Path(identity['prepared_run'])/'panels'/slot_key(slot),
                           lambda: progress(0, len(identity['keys'])))
    flat_rows = []
    for index, key in enumerate(identity['keys']):
        progress(index, len(identity['keys']))
        folder = root/'panels'/key
        receipt = read(folder/'checkpoint.json')
        require(receipt['key'] == key and receipt['identity_sha256'] == manifest['identity_sha256']
                and receipt['payload_sha256'] == hashlib.sha256(canonical(receipt['payload'])).hexdigest().upper(), 'Checkpoint binding differs')
        if stage == 'prepare':
            verify_fit(folder, lambda: progress(index, len(identity['keys'])))
            slot = receipt['payload']['slot']
            require(slot_key(slot) == key, 'Prepared slot binding differs')
            for e in (20, 22, 24):
                path = Path(identity['b6b_prepared_run'])/'panels'/panel_key(slot, e)/'train.npy'
                a = np.load(path, allow_pickle=False)
                require(np.array_equal(a, np.load(folder/f'train-{e}.npy', allow_pickle=False)), 'Pooled input differs from frozen B23')
                supports, _ = load_events(identity, panel_key(slot, e), 23)
                check_token_map(supports, a, e)
            continue
        if stage == 'synthetic':
            family, seed = key.split('-seed')
            for name in ('shared', 'local-20', 'local-22', 'local-24', 'local-26'):
                verify_fit(folder/name, lambda: progress(index, len(identity['keys'])))
            for e in (20, 22, 24, 26):
                for split, path in (('training', folder/f'local-{e}/train-{e}.npy'),
                                    ('evaluation', folder/f'target-{e}.npy')):
                    a = np.load(path, allow_pickle=False)
                    require(np.array_equal(a, synthetic_reference(family, int(seed), e, split, len(a))), 'Synthetic construction differs')
                    if split == 'training' and e <= 24:
                        require(np.array_equal(a, np.load(folder/f'shared/train-{e}.npy', allow_pickle=False)), 'Synthetic pooled input differs')
        records = iter(lines(folder/'rows.jsonl'))
        if stage == 'synthetic':
            config = [(origin, target, name, budget) for origin in (20, 22, 24, 26, 'shared')
                      for budget in (65536, 262144) for name in NAMES for target in (20, 22, 24, 26)]
        else:
            slot, origin = receipt['payload']['slot'], receipt['payload']['origin']
            require(key == slot_key(slot)+'--'+str(origin), 'Evaluation slot binding differs')
            config = [(origin, target, name, budget) for target in SC for budget in (65536, 262144)
                      for name in NAMES if origin == 'shared'] if origin == 'shared' else [
                (origin, target, name, budget) for target in SC for budget in (65536, 262144) for name in (*NAMES, 'MG')]
        cached_states, cached_arrays, cached_events, compiled_states = {}, {}, {}, {}
        def state_at(path):
            path = Path(path)
            if path not in cached_states:
                cached_states[path] = read(path)
            return cached_states[path]
        def array_at(path):
            path = Path(path)
            if path not in cached_arrays:
                cached_arrays[path] = np.load(path, mmap_mode='r', allow_pickle=False)
            return cached_arrays[path]
        def events_at(key, depth):
            if (key, depth) not in cached_events:
                cached_events[key, depth] = load_events(identity, key, depth)
            return cached_events[key, depth]
        for config_index, (origin, f, name, budget) in enumerate(config):
            progress(index+config_index/len(config), len(identity['keys']))
            rows = [next(records) for _ in range(4)]
            require(all((r['source_scale'], r['target_scale'], r['model'], r['budget_bytes']) ==
                    (origin, f, name, budget) for r in rows), 'Transfer task domain/order differs')
            for r in rows:
                require(r['delta_exponent'] == (f-origin if origin != 'shared' else None)
                    and r['dilation'] == (2.**(f-origin) if origin != 'shared' else None)
                    and r['from_max_fit_exponent'] == (f-24 if origin == 'shared' else None)
                    and r['from_max_fit_dilation'] == (2.**(f-24) if origin == 'shared' else None), 'Scale direction/dilation differs')
            if stage == 'synthetic':
                state_folder = folder/('shared' if origin == 'shared' else f'local-{origin}')
                state, local = state_at(state_folder/f'{name}-{budget}.json'), state_at(folder/f'local-{f}/{name}-{budget}.json')
                tokens = array_at(folder/f'target-{f}.npy')
                supports = synthetic_support(tokens)
                ancestry = np.full((len(tokens), 5), -1, np.int64)
                ancestry[:, 0] = 0
                training = []
                for e in (20, 22, 24) if origin == 'shared' else (origin,):
                    tr = array_at(folder/f'local-{e}/train-{e}.npy')
                    training.append((synthetic_support(tr), tr))
                if receipt['payload']['family'] == 'copy':
                    ancestry[:, 0], ancestry[:, 1:] = 1, supports[:, :4]
            else:
                target_key = panel_key(slot, f)
                state_path = (Path(identity['prepared_run'])/'panels'/slot_key(slot) if origin == 'shared'
                              else Path(identity['b6b_prepared_run'])/'panels'/panel_key(slot, origin))
                state = state_at(state_path/f'{name}-{budget}.json')
                local = state_at(Path(identity['b6b_prepared_run'])/'panels'/target_key/f'{name}-{budget}.json')
                tokens = array_at(Path(identity['b6b_evaluated_run'])/'panels'/target_key/'target.npy')
                supports, ancestry = events_at(target_key, 24)
                training = []
                for e in (20, 22, 24) if origin == 'shared' else (origin,):
                    tk = panel_key(slot, e)
                    tr, _ = events_at(tk, 23)
                    tt = array_at(Path(identity['b6b_prepared_run'])/'panels'/tk/'train.npy')
                    training.append((tr, tt))
                    check_token_map(tr, tt, e)
                check_token_map(supports, tokens, f)
                if origin == f:
                    reference_name, col = (f'baselines-{budget}.npy', 2) if name == 'MG' else (f'losses-{budget}.npy', NAMES.index(name))
                    reference = np.load(Path(identity['b6b_evaluated_run'])/'panels'/target_key/reference_name, mmap_mode='r', allow_pickle=False)[:, col]
                    actual, _ = trace(state, tokens)
                    require(np.all(np.abs(actual[:, 0]-reference) <= 1e-11), 'Independent full diagonal replay differs')
            sid = id(state)
            if sid not in compiled_states:
                compiled_states[sid] = reverse_trie(state)
            count, checked = check_rows(rows, state, local, tokens, supports, ancestry, training, compiled_states[sid])
            rows_checked += count
            tokens_checked += checked
            flat_rows.extend({k: v for k, v in r.items() if k != 'diagnostics'} for r in rows)
        require(next(records, None) is None, 'Unexpected extra score row')
    require(rows_checked == summary['rows'], 'Summary row count differs')
    require(rows_checked == (40960 if stage == 'synthetic' else 102528 if stage == 'evaluate' else 0), 'Full declared row domain differs')
    if stage != 'prepare':
        check_tables(root, flat_rows, summary, identity)
    progress(len(identity['keys']), len(identity['keys']))
    return dict(status='verified', rows=rows_checked, full_probability_replay=True,
        independent_reverse_suffix_tokens=tokens_checked, full_copy_replay=stage != 'prepare',
        full_retained_segment_counts=True, manifest_sha256=sha(root/'manifest.json'),
        no_statistical_inference=True)
