"""B6c workers: synthetic controls or saved B5/B6b artifacts, never snapshots."""
import json
from pathlib import Path

import numpy as np

from . import cross_scale as core
from . import dependency_grammar as grammar
from . import dependency_grammar_source as source
from .runtime import atomic, canonical, digest, read, sha


def jsonlines(path, rows):
    atomic(path, b''.join(canonical(row) for row in rows))


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def fit_bundle(folder, segments, scales, guard=lambda: None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base, pool, bases = core.segmented_counts(segments, guard=guard)
    for e, a in zip(scales, segments):
        source.save_array(folder/f'train-{e}.npy', np.asarray(a, np.uint8))
    atomic(folder/'segments.json', [dict(exponent=e, tokens=len(a),
        token_sha256=source.token_digest(a), unigram=b['unigram'], transitions=b['transitions'])
        for e, a, b in zip(scales, segments, bases)])
    records = []
    by_word = {tuple(c['word']): c for c in pool}
    for budget in grammar.BUDGETS:
        for name in core.memory.MODELS:
            guard()
            state, ledger = core.fit(base, pool, name, budget, guard)
            filename = f'{name}-{budget}.json'
            atomic(folder/filename, state)
            atomic(folder/f'{name}-{budget}-retention.json', ledger)
            contributions = [dict(word=c['word'], mass=sum(c['counts']),
                segment_mass=by_word[tuple(c['word'])]['segment_mass']) for c in state['contexts']]
            if any(sum(c['segment_mass']) != c['mass'] for c in contributions):
                raise AssertionError('Pooled context contribution mismatch')
            atomic(folder/f'{name}-{budget}-contributions.json', contributions)
            records.append(dict(model=name, budget_bytes=budget, retained_bytes=len(canonical(state)),
                state_sha256=sha(folder/filename), contexts=len(state['contexts']),
                candidates=len(ledger), accepted=sum(r['retained'] for r in ledger)))
    return dict(models=records, scales=list(scales), training_tokens=sum(map(len, segments)))


def model_path(root, key, name, budget):
    return Path(root)/'panels'/key/f'{name}-{budget}.json'


def frozen_array(root, key, name):
    return np.load(Path(root)/'panels'/key/name, mmap_mode='r', allow_pickle=False)


def synthetic_support(a):
    n = len(a)
    out = np.zeros((n, 9), np.int64)
    out[:, 0] = out[:, 2] = np.arange(n)
    out[:, 1] = out[:, 3] = np.arange(1, n+1)
    out[:, 4], out[:, 5], out[:, 6] = 1, a, 1
    return out


def score_configuration(state, compiled, local, target, target_events, ancestry,
                        training, common, guard=lambda: None, diagonal=None):
    if 'source_scale' in common:
        origin, f = common['source_scale'], common['target_scale']
        delta = f-origin if origin != 'shared' else None
        common = dict(common, delta_exponent=delta, dilation=2.**delta if delta is not None else None,
            from_max_fit_exponent=f-24 if origin == 'shared' else None,
            from_max_fit_dilation=2.**(f-24) if origin == 'shared' else None)
    losses, used = core.trace(compiled, target)
    local_compiled = core.compile_state(local)
    local_losses, _ = core.trace(local_compiled, target)
    if diagonal is not None and (not np.allclose(losses[:, 0], diagonal,
            rtol=1e-12, atol=1e-11)):
        raise AssertionError('Frozen B6b/MG diagonal replay differs')
    values = np.column_stack((losses, local_losses[:, 1:3], local_losses[:, 0]))
    copy = core.copy_diagnostics(training, target_events, target, ancestry, used)
    rows = []
    for q in grammar.QS:
        guard()
        row = core.reduce(values, used, target, state, local, target_events, copy, q)
        rows.append(dict(common, **row, state_sha256=digest(state), local_state_sha256=digest(local)))
    return rows


def synthetic_case(folder, family, seed, guard=lambda: None, n=32768):
    folder = Path(folder)
    scales = (20, 22, 24, 26)
    train = {e: core.synthetic(family, seed, e, 'training', n) for e in scales}
    target = {e: core.synthetic(family, seed, e, 'evaluation', n) for e in scales}
    fit_bundle(folder/'shared', [train[e] for e in core.FIT_SCALES], core.FIT_SCALES, guard)
    for e in scales:
        fit_bundle(folder/f'local-{e}', [train[e]], [e], guard)
        source.save_array(folder/f'target-{e}.npy', target[e])
    rows, activity = [], []
    # Full synthetic directions, not just the favourable lower-to-upper cell.
    for origin in (*scales, 'shared'):
        origin_root = folder/('shared' if origin == 'shared' else f'local-{origin}')
        training_scales = core.FIT_SCALES if origin == 'shared' else (origin,)
        training = [(synthetic_support(train[e]), train[e]) for e in training_scales]
        for budget in grammar.BUDGETS:
            for name in core.memory.MODELS:
                state = read(origin_root/f'{name}-{budget}.json')
                compiled = core.compile_state(state)
                for f in scales:
                    guard()
                    local = read(folder/f'local-{f}/{name}-{budget}.json')
                    supports = synthetic_support(target[f])
                    ancestry = np.full((n, 5), -1, np.int64)
                    ancestry[:, 0] = 0
                    if family == 'copy':
                        ancestry[:, 0], ancestry[:, 1:] = 1, supports[:, :4]
                    common = dict(instrument='shared' if origin == 'shared' else 'matrix',
                        source_scale=origin, target_scale=f, model=name, budget_bytes=budget,
                        horizon=0, phase_quarters=0, ownership='synthetic', family=family, seed=seed)
                    scored = score_configuration(state, compiled, local, target[f], supports,
                                                 ancestry, training, common, guard)
                    rows.extend(scored)
                    if origin == 'shared' and f == 26 and name == 'F4' and family in ('shared', 'specific'):
                        metric = scored[0]['G'] if family == 'shared' else scored[0]['E']
                        activity.append(dict(family=family, seed=seed, budget_bytes=budget,
                            metric='own_f1_gain' if family == 'shared' else 'penalty_vs_local',
                            value=metric, threshold=.05, passed=metric >= .05))
    jsonlines(folder/'rows.jsonl', rows)
    return dict(rows=len(rows), activity_checks=activity, family=family, seed=seed,
                snapshot_reads=0, synthetic_tokens=n)


def prepare_slot(folder, task, guard):
    ident, slot = task['inputs'], task['slot']
    bindings = {b['key']: b for b in ident['bindings']}
    segments, features, duplicates = [], [], {}
    for e in core.FIT_SCALES:
        key = core.panel(slot, e)
        a, meta, _ = source.load_events(ident['source_run'], bindings[key], 23, ident['parent_identity'])
        tokens = source.event_tokens(a, 1 << e)
        old = frozen_array(ident['b6b_prepared_run'], key, 'train.npy')
        if not np.array_equal(tokens, old):
            raise ValueError('B23 saved-event/training-token identity differs')
        segments.append(tokens)
        features.append(dict(key=key, **core.feature_inventory(a, tokens, e, meta)))
        # Same physical event viewed at different scales is a declared multiset.
        for r in a:
            footprint = tuple(int(v) for v in r[:6])
            duplicates[footprint] = duplicates.get(footprint, 0)+1
    payload = fit_bundle(folder, segments, core.FIT_SCALES, guard)
    atomic(Path(folder)/'features.json', features)
    atomic(Path(folder)/'overlap.json', dict(total_event_views=sum(map(len, segments)),
        distinct_footprints=len(duplicates), multiplicity_counts={str(k): sum(v == k for v in duplicates.values())
        for k in range(1, 4)}, independent_segments=False))
    payload.update(slot=slot, snapshot_reads=0, target_payload_reads=0)
    return payload


def evaluate_origin(folder, task, guard):
    ident, slot, origin = task['inputs'], task['slot'], task['origin']
    bindings = {b['key']: b for b in ident['bindings']}
    train_scales = core.FIT_SCALES if origin == 'shared' else (origin,)
    training, features = [], []
    for e in train_scales:
        key = core.panel(slot, e)
        a, meta, _ = source.load_events(ident['source_run'], bindings[key], 23, ident['parent_identity'])
        tokens = frozen_array(ident['b6b_prepared_run'], key, 'train.npy')
        if not np.array_equal(tokens, source.event_tokens(a, 1 << e)):
            raise ValueError('B23 copy-index token identity differs')
        training.append((a, tokens))
        features.append(dict(key=key, depth=23, **core.feature_inventory(a, tokens, e, meta)))
    states, compiled = {}, {}
    for budget in grammar.BUDGETS:
        for name in core.memory.MODELS if origin == 'shared' else core.STATES:
            path = (Path(ident['prepared_run'])/'panels'/core.slot_key(slot)/f'{name}-{budget}.json'
                    if origin == 'shared' else model_path(ident['b6b_prepared_run'], core.panel(slot, origin), name, budget))
            state = read(path)
            if len(canonical(state)) > budget:
                raise ValueError('Predictive state exceeds declared ceiling')
            states[name, budget], compiled[name, budget] = state, core.compile_state(state)
    rows = []
    for f in core.SCALES:
        guard()
        key = core.panel(slot, f)
        predecessor = read(Path(ident['b6_prepared_run'])/'panels'/key/'checkpoint.json')['payload']
        a, meta, ancestry = source.load_events(ident['source_run'], bindings[key], 24,
                                             ident['parent_identity'], True, predecessor)
        target = source.event_tokens(a, 1 << f)
        if not np.array_equal(target, frozen_array(ident['b6b_evaluated_run'], key, 'target.npy')):
            raise ValueError('B24 saved-event/evaluation-token identity differs')
        features.append(dict(key=key, depth=24, **core.feature_inventory(a, target, f, meta)))
        for (name, budget), state in states.items():
            local = read(model_path(ident['b6b_prepared_run'], key, name, budget))
            diagonal = None
            if origin == f:
                filename, col = (f'baselines-{budget}.npy', 2) if name == 'MG' else (
                    f'losses-{budget}.npy', core.memory.MODELS.index(name))
                diagonal = frozen_array(ident['b6b_evaluated_run'], key, filename)[:, col]
            common = dict(instrument='shared' if origin == 'shared' else 'matrix',
                source_scale=origin, target_scale=f, model=name, budget_bytes=budget, **slot)
            rows.extend(score_configuration(state, compiled[name, budget], local, target, a,
                                             ancestry, training, common, guard, diagonal))
    jsonlines(Path(folder)/'rows.jsonl', rows)
    atomic(Path(folder)/'features.json', features)
    return dict(rows=len(rows), slot=slot, origin=origin, snapshot_reads=0,
                retrospective=True, teacher_forcing=True, diagonal_checked=origin != 'shared')


def worker(task):
    from hsi_v2_b_cross_scale_prediction import RunBudget
    folder, key, stage = Path(task['folder']), task['key'], task['stage']
    if checkpoint(folder, task['identity'], key, stage) is not None:
        return key
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if stage == 'synthetic':
        payload = synthetic_case(folder, task['family'], task['seed'], clock.sample)
    elif stage == 'prepare':
        payload = prepare_slot(folder, task, clock.sample)
    elif stage == 'evaluate':
        payload = evaluate_origin(folder, task, clock.sample)
    else:
        raise ValueError('Unknown stage')
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    # Recursive synthetic state directories need a recursive receipt, unlike B6b.
    files = [p for p in sorted(folder.rglob('*')) if p.is_file() and p != folder/'checkpoint.json'
             and not p.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(identity_sha256=task['identity'], key=key, stage=stage,
        payload=payload, payload_sha256=digest(payload),
        artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files}))
    return key


def checkpoint(folder, identity, key, stage):
    folder = Path(folder)
    if not (folder/'checkpoint.json').exists():
        return None
    record = read(folder/'checkpoint.json')
    if (record['identity_sha256'] != identity or record['key'] != key or record['stage'] != stage
            or record['payload_sha256'] != digest(record['payload'])):
        raise ValueError('B6c checkpoint identity differs')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()
              and p != folder/'checkpoint.json' and not p.name.endswith('.partial')}
    if actual != set(record['artifacts']):
        raise ValueError('B6c checkpoint inventory differs')
    for name, expected in record['artifacts'].items():
        path = (folder/name).resolve()
        if folder.resolve() not in path.parents or sha(path) != expected:
            raise ValueError('B6c checkpoint member differs: '+name)
    return record
