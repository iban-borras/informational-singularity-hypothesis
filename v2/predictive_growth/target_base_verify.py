"""Independent B6e literal probabilities, reverse suffixes and paired ledgers.

No imports of the B6e executor, compiler, adapter or result reducer.
"""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from . import cross_scale_verify as old
from . import scale_transport_verify as prior
from .finite_memory_verify import inventory, read, require, sha


CHANNELS = (*prior.CHANNELS, 'qstar', 'pstar', 'qastar')
GAINS = dict(prior.GAINS, Cstar=(9, 10), Kstar=(11, 10), Delta_base=(3, 10),
             Estar=(10, 6), Dstar=(9, 5), Astar=(5, 10))
FORMULA = 'B6e-source-local-base-frozen-residual-v1'


def digest(value):
    return hashlib.sha256(old.canonical(value)).hexdigest().upper()


def array(root, name):
    return np.load(Path(root)/name, mmap_mode='r', allow_pickle=False)


def trace(state, exponent, tokens):
    require(set(state) == {'schema_version', 'formula', 'anchor', 'anchor_exponent', 'target_bases', 'routing'}
            and state['formula'] == FORMULA and state['schema_version'] == 1, 'B6e schema differs')
    anchor = state['anchor']
    edges, terminal, _ = old.reverse_trie(anchor)
    def smooth(row):
        require(len(row) == 72 and all(type(n) is int and n >= 0 for n in row), 'Invalid source count row')
        return [(n+.5)/(sum(row)+36) for n in row]
    qb = [smooth(anchor['unigram']), *map(smooth, anchor['transitions'])]
    counts = state['target_bases'][str(exponent)]
    star = [smooth(counts['unigram']), *map(smooth, counts['transitions'])]
    pg, ag = [], []
    for context in anchor['contexts']:
        last, mass = context['word'][-1], sum(context['counts'])
        following = anchor['transitions'][last]
        require(mass >= 4 and all(a <= b for a, b in zip(context['counts'], following)), 'Context subset differs')
        p = [(n+8*q)/(mass+8) for n, q in zip(context['counts'], qb[last+1])]
        qa = [(mass*n/sum(following)+8*q)/(mass+8) for n, q in zip(following, qb[last+1])]
        pg.append(prior.normalize([math.log(s)+math.log(v)-math.log(q)
                                  for s, v, q in zip(star[last+1], p, qb[last+1])]))
        ag.append(prior.normalize([math.log(s)+math.log(v)-math.log(q)
                                  for s, v, q in zip(star[last+1], qa, qb[last+1])]))
    logs = np.log(np.asarray(star, np.float64))
    dummy = np.asarray(pg, np.float64).reshape(-1, 72)
    ablated = np.asarray(ag, np.float64).reshape(-1, 72)
    # Existing reverse-suffix replay is independent of the forward recognizer.
    values, used = prior.replay(np.asarray(tokens, np.int64), logs, logs, dummy, dummy, ablated, edges, terminal)
    return values[:, 2:5], used


def activity_checks():
    q = 64.5/164
    p0, p1 = (64+8*q)/72, 8*q/72
    qa0 = (32+8*q)/72
    n = len(range(128, 256))
    hits = sum(i % 3 == 2 for i in range(128, 256))
    values = (math.log2(p0/q), math.log2(p0/qa0), hits/n*math.log2(p1/q), 0.)
    return [dict(name=name, value=v, threshold=t, passed=ok) for name, v, t, ok in zip(
        ('active_Cstar', 'active_Kstar', 'adverse_Cstar', 'zero_residual'), values, (.05, .05, -.05, 1e-11),
        (values[0] >= .05, values[1] >= .05, values[2] <= -.05, values[3] <= 1e-11))]


def frozen_state(inputs, key, model, budget, state):
    slot = next(dict(horizon=h, phase_quarters=p, ownership=o) for h in (16, 32)
        for p in range(4) for o in ('left', 'right') if key == f'h{h}-p{p}-{o}')
    source = Path(inputs['b6d_prepared_run'])/'panels'/key
    predecessor = read(source/f'{model}-{budget}.json')
    counts = {}
    for exponent in range(26, 37, 2):
        panel = f'e{exponent}-p{slot["phase_quarters"]}-{slot["ownership"]}-h{slot["horizon"]:02}'
        folder = Path(inputs['b6b_prepared_run'])/'panels'/panel
        original = read(folder/f'F1-{budget}.json')
        prior.fit_counts(original, array(folder, 'train.npy'), True)
        counts[str(exponent)] = {k: original[k] for k in ('unigram', 'transitions')}
        local = read(folder/f'{model}-{budget}.json')
        require({k: local[k] for k in counts[str(exponent)]} == counts[str(exponent)], 'Local source baseline differs')
    expected = dict(schema_version=1, formula=FORMULA, anchor=predecessor['anchor'],
                    anchor_exponent=24, target_bases=counts, routing=slot)
    require(state == expected, 'Frozen diagnostic bundle differs from B23 inputs')
    prior.fit_counts(state['anchor'], array(source, 'train-24.npy'))


def check_group(folder, source, trained, state, group, original_rows):
    r, original = group[0], original_rows[0]
    tag, f = r['primitive_tag'], r['target_scale']
    target = array(source, f'target-{f}.npy')
    if r['instrument'] == 'synthetic':
        n = len(target)
        supports = np.zeros((n, 9), np.int64)
        supports[:, 0] = supports[:, 2] = np.arange(n)
        supports[:, 1] = supports[:, 3] = np.arange(1, n+1)
        supports[:, 4], supports[:, 5], supports[:, 6] = 1, target, 1
        ancestry = np.zeros((n, 5), np.int64)
        oldstate = read(source/(tag+'-bundle.json'))
        bases = read(source/f'local-{f}-F1-{r["budget_bytes"]}.json')
        expected = dict(schema_version=1, formula=FORMULA, anchor=oldstate['anchor'],
            anchor_exponent=oldstate['source_exponents'][-1], routing=oldstate['routing'],
            target_bases={str(f): {k: bases[k] for k in ('unigram', 'transitions')}})
        require(state == expected, 'Synthetic bundle differs from frozen inputs')
        prior.fit_counts(bases, array(source, f'train-{f}.npy'), True)
        prior.fit_counts(state['anchor'], array(source, f'train-{state["anchor_exponent"]}.npy'))
        training = []
        for e in oldstate['source_exponents']:
            tokens = array(source, f'train-{e}.npy')
            saved = supports.copy()
            saved[:, 5] = tokens
            training.append((saved, tokens))
    else:
        supports, ancestry = (array(source, f'{s}-{f}.npy') for s in ('supports', 'ancestry'))
        training = [(array(trained, f'events-{e}.npy'), array(trained, f'train-{e}.npy')) for e in (22, 24)]
    extra, used = trace(state, f, target)
    oldvalues = array(source, tag+'-losses.npy')
    actual, actual_used = array(folder, tag+'-losses.npy'), array(folder, tag+'-used.npy')
    require(actual.shape == (len(target), 12) and np.array_equal(actual[:, :9], oldvalues), 'Predecessor losses changed')
    require(np.allclose(actual[:, 9:], extra, rtol=1e-12, atol=1e-11), 'Independent probability replay differs')
    require(np.array_equal(actual_used, used) and np.array_equal(used, array(source, tag+'-used.npy')), 'Suffix usage differs')
    require(np.allclose(extra[:, 0], oldvalues[:, 5], rtol=1e-12, atol=1e-11), 'Dstar identity failed')
    values = np.column_stack((oldvalues, extra))
    copy = old.copy_partition(training, supports, target, ancestry, used)
    first = old.copy_partition(training, supports, target, ancestry, np.zeros_like(used))
    require([r['q'] for r in group] == [1, 4, 16, 64], 'q domain differs')
    for r, source_row in zip(group, original_rows):
        q = r['q']
        ix = np.arange(128, len(target)//q*q, q, dtype=np.int64)
        def sums(ids):
            return [math.fsum(values[ids, j].tolist()) for j in range(12)]
        total, n = sums(ix), len(ix)
        changed = {'channels', 'sums', 'diagnostics', 'contrasts', 'bundle_sha256', 'serving_bytes',
                   'actual_history', 'runtime_table_bytes'}
        require(all(r[k] == v for k, v in source_row.items() if k not in changed), 'Predecessor row metadata changed')
        require(r['source_row_sha256'] == digest(source_row) and r['predecessor_bundle_sha256'] == source_row['bundle_sha256'], 'Predecessor row binding differs')
        require(r['n'] == n and r['channels'] == list(CHANNELS) and np.allclose(r['sums'], total, rtol=1e-10, atol=1e-10), 'Primitive loss sums differ')
        require(set(r['contrasts']) == set(GAINS), 'Contrast domain differs')
        for name, (a, b) in GAINS.items():
            v = (total[a]-total[b])/n if n else None
            require(r['contrasts'][name] is None if not n else math.isclose(r['contrasts'][name], v, rel_tol=1e-10, abs_tol=1e-10), 'Paired contrast differs: '+name)
        require(r['bundle_sha256'] == digest(state) and r['serving_bytes'] == len(old.canonical(state)), 'Serving cost/identity differs')
        counts = state['target_bases'][str(f)]
        require(r['supplied_base_bytes'] == len(old.canonical(counts)) and
                r['target_serving_bytes'] == len(old.canonical(dict(state, target_bases={str(f): counts}))), 'Per-target serving cost differs')
        require(r['qstar_known_symbols'] == int(np.count_nonzero(np.asarray(counts['unigram'])[target[ix]]))
                and r['qstar_known_transitions'] == int(np.count_nonzero(np.asarray(counts['transitions'])[target[ix-1], target[ix]])), 'Supplied-base coverage differs')
        nc, nr = len(state['anchor']['contexts']), len(state['anchor']['recognizer'])
        require(r['runtime_table_bytes'] == 8*(2*72+2*72*72+3*nc*72+nr*72+nr)+2*nc, 'Runtime bytes differ')
        require(r['actual_history'] == dict(source_row['actual_history'], qstar='one', pstar='anchor', qastar='anchor'), 'History labels differ')
        expected_groups = {}
        for label, (region, part, _) in (('common_anchor_copy', copy), ('actual_first_order_copy', first)):
            expected_groups[label] = [dict(region=k, category=category, n=len(ids), sums=sums(ids))
                for k in range(3) for c, category in enumerate(('unknown-or-mixed', 'certified-unmatched', 'exact-indexed-copy'))
                for ids in [ix[(region[ix] == k) & (part[ix] == c)]]]
        for label, codes in (('used_lengths', used), ('symbols', target)):
            expected_groups[label] = [dict(code=int(k), n=len(ids), sums=sums(ids))
                                     for k in sorted(set(codes[ix].tolist())) for ids in [ix[codes[ix] == k]]]
        require(set(expected_groups) == set(r['diagnostics']), 'Partition labels differ')
        for label, expected_rows in expected_groups.items():
            require(len(r['diagnostics'][label]) == len(expected_rows), 'Partition size differs')
            for a, b in zip(r['diagnostics'][label], expected_rows):
                require({k: v for k, v in a.items() if k != 'sums'} == {k: v for k, v in b.items() if k != 'sums'}
                        and np.allclose(a['sums'], b['sums'], rtol=1e-10, atol=1e-10), 'Partition loss/count differs')


def verify_tables(root, rows):
    def csvrows(name):
        with (root/(name+'.csv')).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    def same(a, b):
        require(a == {k: '' if v is None else str(v) for k, v in b.items()}, 'Reduced CSV differs')
    flat = csvrows('contrasts')
    require(len(flat) == len(rows), 'Flat row count differs')
    for c, r in zip(flat, rows):
        same(c, dict({k: r[k] for k in c if k not in GAINS}, **r['contrasts']))
    names = ('instrument', 'horizon', 'family', 'model', 'budget_bytes', 'target_scale', 'q')
    def key(r, fields):
        return tuple(r.get(k, 0 if k in ('horizon', 'phase_quarters', 'seed') else '') for k in fields)
    groups, portfolios = {}, {}
    pnames = ('instrument', 'horizon', 'phase_quarters', 'ownership', 'family', 'seed', 'model', 'budget_bytes', 'q')
    for r in rows:
        groups.setdefault(key(r, names), []).append(r)
        portfolios.setdefault(key(r, pnames), []).append(r)
    expected = []
    for k, members in sorted(groups.items()):
        for adequate in (False, True):
            selected = [r for r in members if r['n'] and (not adequate or r['adequate_support'])]
            n = sum(r['n'] for r in selected)
            for metric, (a, b) in GAINS.items():
                vals = [r['contrasts'][metric] for r in selected]
                expected.append(dict(zip(names, k), adequate_only=adequate, metric=metric,
                    evaluable_panels=len(selected), answer_visits=n,
                    answer_weighted=math.fsum(r['sums'][a]-r['sums'][b] for r in selected)/n if n else None,
                    equal_panel=math.fsum(vals)/len(vals) if vals else None,
                    positive_rows=sum(v > 0 for v in vals),
                    within_band_rows=sum(v <= .05 for v in vals) if metric.startswith('E') else None))
    actual = csvrows('aggregates')
    require(len(actual) == len(expected), 'Aggregate domain differs')
    for a, b in zip(actual, expected):
        same(a, b)
    expected = []
    for k, members in sorted(portfolios.items()):
        selected = [r for r in members if r['n']]
        n = sum(r['n'] for r in selected)
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        expected.append(dict(zip(pnames, k), declared_targets=len(members), evaluable_targets=len(selected),
            answer_visits=n, diagnostic_serving_bytes=sum(bundles.values()),
            local_serving_bytes=sum(r['local_bytes'] for r in members),
            weighted_excess=math.fsum(r['sums'][10]-r['sums'][6] for r in selected)/n if n else None,
            equal_target_excess=math.fsum(r['contrasts']['Estar'] for r in selected)/len(selected) if selected else None))
    actual = csvrows('portfolios')
    require(len(actual) == len(expected), 'Portfolio domain differs')
    for a, b in zip(actual, expected):
        same(a, b)


def verify(root, progress=lambda done, total: None, guard=lambda: None):
    root = Path(root)
    manifest, identity = inventory(root), read(root/'identity.json')
    stage, keys = identity['stage'], identity['keys']
    require(digest(identity) == manifest['identity_sha256'], 'Identity binding differs')
    synthetic_keys = [f'{f}-seed{s}' for f in ('constant', 'drift', 'memory', 'break') for s in range(1, 9)]
    source_keys = [f'h{h}-p{p}-{o}' for h in (16, 32) for p in range(4) for o in ('left', 'right')]
    require(keys == (synthetic_keys if stage == 'synthetic' else source_keys), 'Task domain differs')
    for name, expected_sha in identity['pinned_manifests'].items():
        inventory(identity[name], expected_sha)
    if stage == 'evaluate':
        inventory(identity['prepared_run'], identity['prepared_manifest_sha256'])
    all_rows = []
    for i, key in enumerate(keys):
        folder = root/'panels'/key
        receipt = read(folder/'checkpoint.json')
        require(receipt['identity_sha256'] == digest(identity) and receipt['key'] == key
                and receipt['stage'] == stage and receipt['payload_sha256'] == digest(receipt['payload']), 'Checkpoint binding differs')
        if stage == 'prepare':
            for model in prior.NAMES:
                for budget in (65536, 262144):
                    guard()
                    frozen_state(identity, key, model, budget, read(folder/f'{model}-{budget}.json'))
        else:
            source = Path(identity['b6d_synthetic_run'] if stage == 'synthetic' else identity['b6d_evaluated_run'])/'panels'/key
            trained = source if stage == 'synthetic' else Path(identity['b6d_prepared_run'])/'panels'/key
            originals = list(old.lines(source/'rows.jsonl'))
            rows = list(old.lines(folder/'rows.jsonl'))
            require(len(rows) == len(originals), 'Panel row domain differs')
            for j in range(0, len(rows), 4):
                guard()
                group = rows[j:j+4]
                r = group[0]
                state = read(folder/(r['primitive_tag']+'-bundle.json'))
                if stage == 'evaluate':
                    frozen = read(Path(identity['prepared_run'])/'panels'/key/f'{r["model"]}-{r["budget_bytes"]}.json')
                    require(state == frozen, 'Prepared serving state changed')
                    frozen_state(identity, key, r['model'], r['budget_bytes'], state)
                check_group(folder, source, trained, state, group, originals[j:j+4])
            all_rows.extend(rows)
        progress(i+1, len(keys))
    count = {'synthetic': 4096, 'prepare': 0, 'evaluate': 6144}[stage]
    summary = read(root/'summary.json')
    outcomes = dict(synthetic='synthetic-target-base-controls-replayed', prepare='target-base-diagnostic-states-frozen',
                    evaluate='descriptive-target-base-diagnostic-completed')
    require(summary['outcome'] == manifest['outcome'] == outcomes[stage] and manifest['stage'] == stage,
            'Completion outcome/stage differs')
    require(len(all_rows) == summary['rows'] == count and summary['tasks'] == len(keys), 'Full row count differs')
    require(summary['channels'] == list(CHANNELS) and summary['snapshot_reads'] == 0
            and summary['no_statistical_inference'] is True and summary['teacher_forcing'] is True
            and summary['unobserved_scale_forecast'] is False and summary['retrospective'] == (stage != 'synthetic'), 'Scope flags differ')
    if stage == 'prepare':
        require(summary['frozen_bundles'] == 256 and summary['target_payload_reads'] == 0, 'Preparation summary differs')
    else:
        require(list(old.lines(root/'rows.jsonl')) == all_rows, 'Merged primitive rows differ')
        verify_tables(root, all_rows)
    if stage == 'synthetic':
        checks = activity_checks()
        require(len(summary['activity_checks']) == len(checks), 'Witness domain differs')
        for a, b in zip(summary['activity_checks'], checks):
            require(all(a[k] == b[k] for k in ('name', 'threshold', 'passed'))
                    and math.isclose(a['value'], b['value'], abs_tol=1e-11, rel_tol=1e-12), 'Independent active/adverse witness differs')
        require(summary['activity_passed'] is True and all(c['passed'] for c in checks), 'Witness activity failed')
    else:
        require(summary['activity_checks'] == [] and summary['activity_passed'] is None, 'Source activity fields differ')
    return dict(status='verified', stage=stage, rows=count, tasks=len(keys), full_probability_replay=True,
        full_copy_replay=True, full_source_count_replay=True, full_paired_reductions=True,
        no_statistical_inference=True, manifest_sha256=sha(root/'manifest.json'))
