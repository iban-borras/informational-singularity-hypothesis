"""B6d independent raw-count probabilities and reverse-suffix replay.

Does not import the B6d executor, compiler, reducer or fitted-probability code.
"""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from numba import njit

from . import cross_scale_verify as old
from .finite_memory_verify import inventory, read, require, sha


NAMES = ('F1', 'F2', 'F3', 'F4', 'F8', 'F16', 'F32', 'S32')
CHANNELS = ('unchanged', 'anchor_f1', 'transport_f1', 'transport', 'transport_qa',
            'local_f1', 'local_family', 'local_mg', 'shared')
GAINS = dict(base_drift_gain=(1, 2), first_order_transport_gain=(0, 2), transport_gain=(0, 3), context_gain=(2, 3),
             qa_gain=(4, 3), A_T1=(5, 2), A_T2=(5, 3), E_U=(0, 6), E_T1=(2, 6), E_T2=(3, 6))


def normalize(weights):
    top = max(weights)
    denominator = math.log(math.fsum(math.exp(v-top) for v in weights))
    return [v-top-denominator for v in weights]


def probabilities(state, target):
    require(state['formula'] == 'B6d-log-affine-residual-v1' and state['schema_version'] == 1,
            'Independent serving schema differs')
    a, b = state['source_exponents']
    require(type(a) is int and type(b) is int and a < b and target in state['target_exponents'], 'Scale domain differs')
    anchor, ref = state['anchor'], state['reference']
    edges, terminal, _ = old.reverse_trie(anchor)
    def smoothed(row):
        require(len(row) == 72 and all(type(n) is int and n >= 0 for n in row), 'Invalid count row')
        return [(n+.5)/(sum(row)+36) for n in row]
    qb = [smoothed(anchor['unigram']), *[smoothed(row) for row in anchor['transitions']]]
    qa = [smoothed(ref['unigram']), *[smoothed(row) for row in ref['transitions']]]
    delta = (target-b)/(b-a)
    logbase = np.log(np.asarray(qb, np.float64))
    change = [[delta*(math.log(q)-math.log(r)) for q, r in zip(br, ar)] for br, ar in zip(qb, qa)]
    first = np.asarray([normalize([math.log(q)+d for q, d in zip(row, drift)]) for row, drift in zip(qb, change)])
    pg, tg, ag = [], [], []
    for c in anchor['contexts']:
        last, mass = c['word'][-1], sum(c['counts'])
        counts = anchor['transitions'][last]
        require(mass >= 4 and sum(counts) >= mass and all(x <= y for x, y in zip(c['counts'], counts)), 'Invalid context subset')
        p = [(n+8*q)/(mass+8) for n, q in zip(c['counts'], qb[last+1])]
        ablated = [(mass*n/sum(counts)+8*q)/(mass+8) for n, q in zip(counts, qb[last+1])]
        pg.append([math.log(v) for v in p])
        tg.append(normalize([math.log(v)+d for v, d in zip(p, change[last+1])]))
        ag.append(normalize([math.log(v)+d for v, d in zip(ablated, change[last+1])]))
    arrays = [logbase, first, np.asarray(pg).reshape(-1, 72), np.asarray(tg).reshape(-1, 72),
              np.asarray(ag).reshape(-1, 72), edges, terminal]
    return tuple(np.ascontiguousarray(x) for x in arrays)


@njit(cache=True)
def replay(tokens, base, first, pg, tg, ag, edges, terminal):
    out = np.empty((len(tokens), 5), np.float64)
    used = np.zeros(len(tokens), np.int16)
    for i in range(len(tokens)):
        row, z = 0 if i == 0 else int(tokens[i-1])+1, tokens[i]
        p, t, ablated = base[row, z], first[row, z], first[row, z]
        node, hit, width = 0, -1, 0
        for k in range(1, min(i, 128)+1):
            node = edges[node, tokens[i-k]]
            if node < 0:
                break
            if terminal[node] >= 0:
                hit, width = terminal[node], k
        if hit >= 0:
            p, t, ablated = pg[hit, z], tg[hit, z], ag[hit, z]
            used[i] = width
        out[i, 0], out[i, 1] = -p/math.log(2.), -base[row, z]/math.log(2.)
        out[i, 2], out[i, 3], out[i, 4] = -first[row, z]/math.log(2.), -t/math.log(2.), -ablated/math.log(2.)
    return out, used


def trace(state, target, tokens):
    return replay(np.asarray(tokens, np.int64), *probabilities(state, target))


def fit_counts(state, tokens, baseline_only=False):
    u = np.bincount(tokens, minlength=72).tolist()
    t = np.bincount(72*tokens[:-1].astype(np.int64)+tokens[1:], minlength=5184).reshape(72, 72).tolist()
    require(state['unigram'] == u and state['transitions'] == t, 'Source counts differ from saved training tokens')
    if not baseline_only:
        edges, terminal, counts = old.reverse_trie(state)
        actual = old.retained_counts(np.asarray(tokens, np.int64), edges, terminal, len(counts))
        require(np.array_equal(counts, actual), 'Retained context counts differ')


def check_rows(rows, state, references, target, supports, ancestry, training, values, used):
    first, expected_used = trace(state, rows[0]['target_scale'], target)
    local, mg, shared = (references[k] for k in ('local', 'mg', 'shared'))
    local_loss, _ = old.trace(local, target)
    mg_loss, _ = old.trace(mg, target)
    shared_loss, _ = old.trace(shared, target)
    expected = np.column_stack((first, local_loss[:, 2], local_loss[:, 0], mg_loss[:, 0], shared_loss[:, 0]))
    require(values.shape == expected.shape and np.allclose(values, expected, rtol=1e-12, atol=1e-11),
            'Independent probability replay differs')
    require(np.array_equal(used, expected_used), 'Independent suffix lengths differ')
    partition = old.copy_partition(training, supports, target, ancestry, used)
    first_part = old.copy_partition(training, supports, target, ancestry, np.zeros_like(used))
    def sums(ix):
        return [math.fsum(expected[ix, col].tolist()) for col in range(9)]
    require([r['q'] for r in rows] == [1, 4, 16, 64], 'q domain differs')
    for r in rows:
        q = r['q']
        ix = np.arange(128, len(target)//q*q, q, dtype=np.int64)
        total, n = sums(ix), len(ix)
        require(r['channels'] == list(CHANNELS) and r['n'] == n and r['target_tokens'] == len(target), 'Row domain differs')
        require(r['positions_sha256'] == hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest().upper(), 'Positions differ')
        require(np.allclose(r['sums'], total, rtol=1e-12, atol=1e-9), 'Primitive reductions differ')
        require(set(r['contrasts']) == set(GAINS), 'Contrast domain differs')
        for metric, (a, b) in GAINS.items():
            value = (total[a]-total[b])/n if n else None
            if n:
                require(abs(r['contrasts'][metric]-value) <= (2e-9+1e-12*(abs(total[a])+abs(total[b])))/n,
                        'Paired contrast differs: '+metric)
            else:
                require(r['contrasts'][metric] is None, 'Empty mean is not null')
        require(r['bundle_sha256'] == hashlib.sha256(old.canonical(state)).hexdigest().upper()
                and r['references_sha256'] == hashlib.sha256(old.canonical(references)).hexdigest().upper(), 'State identity differs')
        for field, obj in (('serving_bytes', state), ('anchor_bytes', state['anchor']), ('local_bytes', local), ('shared_bytes', shared)):
            require(r[field] == len(old.canonical(obj)), 'Serving cost differs')
        uni, counts = np.asarray(state['anchor']['unigram']), np.asarray(state['anchor']['transitions'])
        ref = np.asarray(state['reference']['transitions'])
        require(r['context_answers'] == int(np.count_nonzero(used[ix])) and
                r['fallback_answers'] == int(np.count_nonzero(used[ix] == 0)), 'Context usage differs')
        require(r['known_symbols'] == int(np.count_nonzero(uni[target[ix]])) and
                r['anchor_known_transitions'] == int(np.count_nonzero(counts[target[ix-1], target[ix]])) and
                r['reference_known_transitions'] == int(np.count_nonzero(ref[target[ix-1], target[ix]])), 'Coverage differs')
        require(r['adequate_support'] == (n >= 1024) and r['tail_tokens'] == len(target) % q, 'Support flags differ')
        require(r['actual_history'] == dict(unchanged='anchor', anchor_f1='one', transport_f1='one',
                    transport='anchor', transport_qa='anchor'), 'Actual history labels differ')
        nc, nr = len(state['anchor']['contexts']), len(state['anchor']['recognizer'])
        runtime_bytes = 8*(2*72+2*72*72+3*nc*72+nr*72+nr)+2*nc
        require(r['runtime_table_bytes'] == runtime_bytes, 'Runtime array bytes differ')
        spans = supports[ix, 3]-supports[ix-np.maximum(used[ix], 1), 2]
        require(r['span_bits_min'] == (int(spans.min()) if n else None) and r['span_bits_max'] == (int(spans.max()) if n else None), 'Support spans differ')
        require(r['common_copy_matches'] == int(np.count_nonzero(partition[2][ix])) and
                r['first_order_copy_matches'] == int(np.count_nonzero(first_part[2][ix])), 'Copy counts differ')
        categories = ('unknown-or-mixed', 'certified-unmatched', 'exact-indexed-copy')
        groups = {}
        for label, (region, part, _) in (('common_anchor_copy', partition), ('actual_first_order_copy', first_part)):
            groups[label] = [dict(region=k, category=categories[c], n=len(ids), sums=sums(ids))
                for k in range(3) for c in range(3) for ids in [ix[(region[ix] == k) & (part[ix] == c)]]]
        for label, codes in (('used_lengths', used), ('symbols', target)):
            groups[label] = [dict(code=int(k), n=len(ids), sums=sums(ids))
                for k in sorted(set(codes[ix].tolist())) for ids in [ix[codes[ix] == k]]]
        require(set(groups) == set(r['diagnostics']), 'Partition domain differs')
        for name, expected_rows in groups.items():
            actual = r['diagnostics'][name]
            require(len(actual) == len(expected_rows), 'Partition size differs')
            for aa, bb in zip(actual, expected_rows):
                require({k: v for k, v in aa.items() if k != 'sums'} == {k: v for k, v in bb.items() if k != 'sums'}, 'Partition membership differs')
                require(np.allclose(aa['sums'], bb['sums'], rtol=1e-12, atol=1e-9), 'Partition loss differs')
    return len(rows)


def verify_panel(folder, stage, trained=None, guard=lambda: None):
    folder, trained = Path(folder), Path(trained or folder)
    rows = list(old.lines(folder/'rows.jsonl'))
    indexed = {}
    for r in rows:
        indexed.setdefault(r['primitive_tag'], []).append(r)
    expected_targets = (24, 26) if stage == 'synthetic' else (24,) if stage == 'prepare' else tuple(range(26, 37, 2))
    require(len(rows) == len(expected_targets)*64 and len(indexed) == len(expected_targets)*16, 'Complete panel row domain differs')
    require({(r['target_scale'], r['model'], r['budget_bytes']) for r in rows} ==
        {(f, m, b) for f in expected_targets for m in NAMES for b in (65536, 262144)}, 'Panel model grid differs')
    checked = 0
    for tag, group in indexed.items():
        guard()
        row = group[0]
        exponent, model, budget = row['target_scale'], row['model'], row['budget_bytes']
        require(exponent in expected_targets and model in NAMES and budget in (65536, 262144), 'Model/scale domain differs')
        expected_tag = f'diagnostic-{model}-{budget}' if stage == 'prepare' else f'f{exponent}-{model}-{budget}'
        require(tag == expected_tag and all((r['target_scale'], r['model'], r['budget_bytes']) == (exponent, model, budget) for r in group), 'Primitive tag binding differs')
        def load(root, name):
            return np.load(Path(root)/name, mmap_mode='r', allow_pickle=False)
        if stage == 'synthetic':
            state = read(folder/(tag+'-bundle.json'))
            target = load(folder, f'target-{exponent}.npy')
            supports = np.zeros((len(target), 9), np.int64)
            supports[:, 0] = supports[:, 2] = np.arange(len(target))
            supports[:, 1] = supports[:, 3] = np.arange(1, len(target)+1)
            supports[:, 4], supports[:, 5], supports[:, 6] = 1, target, 1
            ancestry = np.zeros((len(target), 5), np.int64)
            training = []
            for e in state['source_exponents']:
                tokens = load(folder, f'train-{e}.npy')
                saved = supports.copy()
                saved[:, 5] = tokens
                training.append((saved, tokens))
        elif stage == 'prepare':
            state = read(folder/f'diagnostic-{model}-{budget}.json')
            target, supports = load(folder, 'train-24.npy'), load(folder, 'events-24.npy')
            ancestry = np.zeros((len(target), 5), np.int64)
            training = [(load(folder, f'events-{e}.npy'), load(folder, f'train-{e}.npy')) for e in (20, 22)]
        else:
            state = read(trained/f'{model}-{budget}.json')
            target, supports, ancestry = [load(folder, f'{s}-{exponent}.npy') for s in ('target', 'supports', 'ancestry')]
            training = [(load(trained, f'events-{e}.npy'), load(trained, f'train-{e}.npy')) for e in (22, 24)]
        require(target.dtype == np.uint8 and target.ndim == 1 and (not len(target) or target.max() < 72)
                and supports.shape == (len(target), 9) and ancestry.shape == (len(target), 5), 'Token/support/ancestry domain differs')
        if stage == 'synthetic':
            require(state['source_exponents'] == ([20, 22] if exponent == 24 else [22, 24]) and
                    state['target_exponents'] == [exponent] and
                    state['routing'] == dict(family=row['family'], seed=row['seed']), 'Synthetic serving domain differs')
        fit_counts(state['reference'], training[0][1], True)
        fit_counts(state['anchor'], training[1][1])
        references = read(folder/(tag+'-references.json'))
        checked += check_rows(group, state, references, target, supports, ancestry, training,
            load(folder, tag+'-losses.npy'), load(folder, tag+'-used.npy'))
    return rows, checked


def source_bindings(identity, key, folder, trained, stage, rows):
    """Bind saved copies to pinned operational arrays; never open raw snapshots."""
    def panel(e, row):
        return f'e{e}-p{row["phase_quarters"]}-{row["ownership"]}-h{row["horizon"]:02}'
    slot = rows[0]
    root = Path(identity['source_run']).resolve()
    require(sha(root/'manifest.json') == identity['pinned_manifests']['source_run'], 'Pinned B5 manifest differs')
    bindings = {b['key']: b for b in identity['bindings']}
    def bound(e, depth, field):
        record = bindings[panel(e, slot)][f'B{depth}'][field]
        path = (root/record['path']).resolve()
        require(root in path.parents and sha(path) == record['sha256'], 'Pinned event/lineage member differs')
        return np.load(path, mmap_mode='r', allow_pickle=False)
    def same(a, b, what):
        require(np.array_equal(a, b), what)
    def load(root, name):
        return np.load(Path(root)/name, mmap_mode='r', allow_pickle=False)
    for e in (20, 22, 24) if stage == 'prepare' else (22, 24):
        same(load(trained, f'events-{e}.npy'), bound(e, 23, 'events'), 'Prepared B23 events differ')
        original = Path(identity['b6b_prepared_run'])/'panels'/panel(e, slot)/'train.npy'
        same(load(trained, f'train-{e}.npy'), np.load(original, mmap_mode='r', allow_pickle=False), 'Prepared B23 tokens differ')
    def original(e, m, b):
        return read(Path(identity['b6b_prepared_run'])/'panels'/panel(e, slot)/f'{m}-{b}.json')
    for m in NAMES:
        for b in (65536, 262144):
            state = read(trained/f'{m}-{b}.json')
            ref = original(22, 'F1', b)
            require(state['source_exponents'] == [22, 24] and state['target_exponents'] == list(range(26, 37, 2)) and
                    state['routing'] == {k: slot[k] for k in ('horizon', 'phase_quarters', 'ownership')} and
                    state['anchor'] == original(24, m, b) and state['reference'] == {k: ref[k] for k in ('unigram', 'transitions')}, 'Production bundle differs from frozen source states')
            fit_counts(state['reference'], load(trained, 'train-22.npy'), True)
            fit_counts(state['anchor'], load(trained, 'train-24.npy'))
    for r in rows[::4]:
        e, m, b = r['target_scale'], r['model'], r['budget_bytes']
        references = read(folder/(r['primitive_tag']+'-references.json'))
        shared = read(Path(identity['b6c_prepared_run'])/'panels'/key/f'{m}-{b}.json')
        require(references == dict(local=original(e, m, b), mg=original(e, 'MG', b), shared=shared), 'Local/shared predecessor references differ')
        if stage == 'prepare':
            diagnostic = read(folder/f'diagnostic-{m}-{b}.json')
            ref = original(20, 'F1', b)
            require(diagnostic['source_exponents'] == [20, 22] and diagnostic['target_exponents'] == [24] and
                    diagnostic['routing'] == {k: slot[k] for k in ('horizon', 'phase_quarters', 'ownership')} and
                    diagnostic['anchor'] == original(22, m, b) and diagnostic['reference'] == {k: ref[k] for k in ('unigram', 'transitions')}, 'Diagnostic source states differ')
    if stage == 'evaluate':
        for e in range(26, 37, 2):
            same(load(folder, f'supports-{e}.npy'), bound(e, 24, 'events'), 'B24 event copy differs')
            same(load(folder, f'ancestry-{e}.npy'), bound(e, 24, 'lineage'), 'B24 lineage copy differs')
            original_target = Path(identity['b6b_evaluated_run'])/'panels'/panel(e, slot)/'target.npy'
            same(load(folder, f'target-{e}.npy'), np.load(original_target, mmap_mode='r', allow_pickle=False), 'B24 target copy differs')


def csv_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_tables(root, rows):
    flat = csv_rows(root/'contrasts.csv')
    require(len(flat) == len(rows), 'Flat CSV row count differs')
    for c, r in zip(flat, rows):
        expected = {k: v for k, v in r.items() if k in c}
        expected.update(r['contrasts'])
        require(set(expected) == set(c) and all(c[k] == ('' if v is None else str(v)) for k, v in expected.items()), 'Flat CSV differs')
    aggregates = csv_rows(root/'aggregates.csv')
    keys = {(r['instrument'], r.get('horizon', 0), r.get('family', ''), r['model'], r['budget_bytes'], r['target_scale'], r['q']) for r in rows}
    require(len(aggregates) == len(keys)*2*len(GAINS), 'Aggregate domain size differs')
    seen = set()
    for c in aggregates:
        key = (c['instrument'], int(c['horizon']), c['family'], c['model'], int(c['budget_bytes']), int(c['target_scale']), int(c['q']))
        adequate, metric = c['adequate_only'] == 'True', c['metric']
        require(key in keys and metric in GAINS and (key, adequate, metric) not in seen, 'Aggregate duplicate/domain differs')
        seen.add((key, adequate, metric))
        selected = [r for r in rows if (r['instrument'], r.get('horizon', 0), r.get('family', ''), r['model'], r['budget_bytes'], r['target_scale'], r['q']) == key
                    and r['n'] and (not adequate or r['adequate_support'])]
        n, (a, b) = sum(r['n'] for r in selected), GAINS[metric]
        weighted = math.fsum(r['sums'][a]-r['sums'][b] for r in selected)/n if n else None
        equal = math.fsum(r['contrasts'][metric] for r in selected)/len(selected) if selected else None
        for name, value in (('answer_weighted', weighted), ('equal_panel', equal)):
            require(c[name] == ('' if value is None else str(value)), 'Aggregate weighting differs')
        require(int(c['evaluable_panels']) == len(selected) and int(c['answer_visits']) == n and
                int(c['positive_rows']) == sum(r['contrasts'][metric] > 0 for r in selected), 'Aggregate counts differ')
        within = sum(r['contrasts'][metric] <= .05 for r in selected) if metric.startswith('E_') else None
        require(c['within_band_rows'] == ('' if within is None else str(within)), 'Band classification differs')
    portfolios = csv_rows(root/'portfolios.csv')
    def pkey(r):
        return tuple(r.get(k, d) for k, d in (('instrument', ''), ('horizon', 0), ('phase_quarters', 0),
            ('ownership', ''), ('family', ''), ('seed', 0), ('model', ''), ('budget_bytes', 0), ('q', 0)))
    pkeys, seen = {pkey(r) for r in rows}, set()
    require(len(portfolios) == len(pkeys), 'Portfolio domain size differs')
    for c in portfolios:
        key = tuple(int(c[k]) if k in ('horizon', 'phase_quarters', 'seed', 'budget_bytes', 'q') else c[k]
            for k in ('instrument', 'horizon', 'phase_quarters', 'ownership', 'family', 'seed', 'model', 'budget_bytes', 'q'))
        require(key in pkeys and key not in seen, 'Portfolio duplicate/domain differs')
        seen.add(key)
        members = [r for r in rows if pkey(r) == key]
        selected = [r for r in members if r['n']]
        n = sum(r['n'] for r in selected)
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        expected = dict(declared_targets=len(members), evaluable_targets=len(selected), answer_visits=n,
            transport_serving_bytes=sum(bundles.values()), local_serving_bytes=sum(r['local_bytes'] for r in members),
            shared_serving_bytes=max(r['shared_bytes'] for r in members),
            weighted_transport_excess=math.fsum(r['sums'][3] for r in selected)-math.fsum(r['sums'][6] for r in selected),
            equal_target_transport_excess=math.fsum(r['contrasts']['E_T2'] for r in selected)/len(selected) if selected else None)
        expected['weighted_transport_excess'] = expected['weighted_transport_excess']/n if n else None
        require(all(c[k] == ('' if v is None else str(v)) for k, v in expected.items()), 'Portfolio cost/loss differs')


def verify(root, progress=lambda done, total: None, guard=lambda: None):
    root = Path(root)
    manifest = inventory(root)
    identity, summary = read(root/'identity.json'), read(root/'summary.json')
    require(hashlib.sha256(old.canonical(identity)).hexdigest().upper() == manifest['identity_sha256'], 'Identity binding differs')
    stage = identity['stage']
    expected_keys = ([f'{f}-seed{s}' for f in ('constant', 'drift', 'memory', 'break') for s in range(1, 9)]
        if stage == 'synthetic' else [f'h{h}-p{p}-{o}' for h in (16, 32) for p in range(4) for o in ('left', 'right')])
    require(identity['keys'] == expected_keys, 'Complete task domain differs')
    outcomes = dict(synthetic='synthetic-scale-transport-capabilities-measured',
        prepare='scale-transport-states-frozen', evaluate='descriptive-scale-probability-transport-completed')
    expected_summary = dict(outcome=outcomes[stage], tasks=len(expected_keys), snapshot_reads=0,
        teacher_forcing=True, no_statistical_inference=True, retrospective=stage != 'synthetic', channels=list(CHANNELS))
    require(all(summary.get(k) == v for k, v in expected_summary.items()), 'Summary scope/status differs')
    if stage != 'synthetic':
        require(summary['activity_checks'] == [] and summary['activity_passed'] is None, 'Source activity fields differ')
    if stage != 'synthetic':
        for name in ('b6b_prepared_run', 'b6c_prepared_run'):
            inventory(identity[name], identity['pinned_manifests'][name])
    if stage == 'evaluate':
        inventory(identity['prepared_run'], identity['prepared_manifest_sha256'])
        inventory(identity['b6b_evaluated_run'], identity['pinned_manifests']['b6b_evaluated_run'])
    rows, count = [], 0
    for i, key in enumerate(identity['keys']):
        trained = Path(identity['prepared_run'])/'panels'/key if stage == 'evaluate' else None
        values, checked = verify_panel(root/'panels'/key, stage, trained, guard)
        if stage != 'synthetic':
            source_bindings(identity, key, root/'panels'/key, trained or root/'panels'/key, stage, values)
        rows.extend(values)
        count += checked
        progress(i+1, len(identity['keys']))
    require(count == {'synthetic': 4096, 'prepare': 1024, 'evaluate': 6144}[stage], 'Full source/synthetic row domain differs')
    require(list(old.lines(root/'rows.jsonl')) == rows and summary['rows'] == count, 'Merged primitive rows differ')
    verify_tables(root, rows)
    checks = []
    if stage == 'synthetic':
        for r in rows:
            if r['target_scale'] != 26 or r['q'] != 1 or r['budget_bytes'] != 262144:
                continue
            metrics = ('base_drift_gain',) if r['family'] == 'drift' and r['model'] == 'F1' else (
                ('context_gain', 'qa_gain') if r['family'] == 'memory' and r['model'] == 'F4' else ())
            for metric in metrics:
                v = r['contrasts'][metric]
                checks.append(dict(family=r['family'], seed=r['seed'], metric=metric, value=v, threshold=.05, passed=v >= .05))
        require(len(checks) == 24 and summary['activity_checks'] == checks and
                summary['activity_passed'] == all(c['passed'] for c in checks), 'Activity gates differ')
    return dict(status='verified', stage=stage, rows=count, tasks=len(identity['keys']),
        full_probability_replay=True, full_copy_replay=True, full_source_count_replay=True,
        full_paired_reductions=True, no_statistical_inference=True, manifest_sha256=sha(root/'manifest.json'))
