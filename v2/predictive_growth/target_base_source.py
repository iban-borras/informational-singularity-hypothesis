"""B6e saved-state adapters; no fitting, new events or raw snapshots."""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np

from . import cross_scale as previous
from . import cross_scale_source as io
from . import dependency_grammar_source as events
from . import finite_memory as memory
from . import finite_memory_source as tables
from . import scale_transport_source as inherited
from . import target_base as core
from .runtime import atomic, canonical, digest, read, sha


TARGETS = tuple(range(26, 37, 2))


def prepare_slot(folder, inputs, key, guard):
    source = Path(inputs['b6d_prepared_run'])/'panels'/key
    slot = next(s for s in previous.slots() if previous.slot_key(s) == key)
    bases = {}
    for exponent in TARGETS:
        guard()
        panel = previous.panel(slot, exponent)
        state = read(io.model_path(inputs['b6b_prepared_run'], panel, 'F1', 65536))
        bases[exponent] = state
        for model in memory.MODELS:
            for budget in (65536, 262144):
                other = read(io.model_path(inputs['b6b_prepared_run'], panel, model, budget))
                if core.baseline(other) != core.baseline(state):
                    raise ValueError('Local family/ceiling first-order counts differ')
    for model in memory.MODELS:
        for budget in (65536, 262144):
            prior = read(source/f'{model}-{budget}.json')
            if prior['source_exponents'] != [22, 24] or prior['routing'] != slot:
                raise ValueError('B6d anchor binding differs')
            atomic(folder/f'{model}-{budget}.json', core.bundle(prior['anchor'], bases, routing=slot))
    return dict(frozen_bundles=16, target_bases=6, target_payload_reads=0, snapshot_reads=0)


def score(folder, source, trained, state, group, guard):
    row, source, trained = group[0], Path(source), Path(trained)
    f, tag = row['target_scale'], row['primitive_tag']
    if row['instrument'] == 'synthetic':
        target = inherited.array(source, f'target-{f}.npy')
        supports = io.synthetic_support(target)
        ancestry = np.zeros((len(target), 5), np.int64)
        pair = (20, 22) if f == 24 else (22, 24)
        training = [(io.synthetic_support(a), a) for a in
                    (inherited.array(source, f'train-{e}.npy') for e in pair)]
    else:
        target, supports, ancestry = [inherited.array(source, f'{s}-{f}.npy')
                                     for s in ('target', 'supports', 'ancestry')]
        training = [(inherited.array(trained, f'events-{e}.npy'), inherited.array(trained, f'train-{e}.npy'))
                    for e in (22, 24)]
    compiled = core.compile_state(state, f)
    extra, used = core.trace(compiled, target)
    if not np.array_equal(used, inherited.array(source, tag+'-used.npy')):
        raise ValueError('Frozen recognizer usage changed')
    original = inherited.array(source, tag+'-losses.npy')
    events.save_array(folder/(tag+'-losses.npy'), np.column_stack((original, extra)))
    events.save_array(folder/(tag+'-used.npy'), used)
    copy = previous.copy_diagnostics(training, supports, target, ancestry, used)
    first = previous.copy_diagnostics(training, supports, target, ancestry, np.zeros_like(used)) if np.any(used) else copy
    result = []
    for oldrow in group:
        guard()
        r = core.extend(oldrow, original, extra, used, target, supports, state, copy, first)
        r.update(runtime_table_bytes=sum(a.nbytes for a in compiled), source_row_sha256=digest(oldrow))
        result.append(r)
    return result


def measured_slot(folder, inputs, key, stage, guard):
    source = Path(inputs['b6d_synthetic_run'] if stage == 'synthetic' else inputs['b6d_evaluated_run'])/'panels'/key
    trained = source if stage == 'synthetic' else Path(inputs['b6d_prepared_run'])/'panels'/key
    groups = defaultdict(list)
    for row in io.lines(source/'rows.jsonl'):
        groups[row['primitive_tag']].append(row)
    rows = []
    for tag, group in groups.items():
        guard()
        r = group[0]
        if stage == 'synthetic':
            prior = read(source/(tag+'-bundle.json'))
            local = read(source/f'local-{r["target_scale"]}-F1-{r["budget_bytes"]}.json')
            state = core.bundle(prior['anchor'], {r['target_scale']: local},
                                prior['source_exponents'][-1], prior['routing'])
        else:
            state = read(Path(inputs['prepared_run'])/'panels'/key/f'{r["model"]}-{r["budget_bytes"]}.json')
        atomic(folder/(tag+'-bundle.json'), state)
        rows.extend(score(folder, source, trained, state, group, guard))
    io.jsonlines(folder/'rows.jsonl', rows)
    return dict(rows=len(rows), snapshot_reads=0)


def worker(task):
    from hsi_v2_b_cross_scale_prediction import RunBudget
    folder = Path(task['folder'])
    if io.checkpoint(folder, task['identity'], task['key'], task['stage']) is not None:
        return task['key']
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if task['stage'] == 'prepare':
        payload = prepare_slot(folder, task['inputs'], task['key'], clock.sample)
    else:
        payload = measured_slot(folder, task['inputs'], task['key'], task['stage'], clock.sample)
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    files = [p for p in sorted(folder.rglob('*')) if p.is_file() and p != folder/'checkpoint.json'
             and not p.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(identity_sha256=task['identity'], key=task['key'], stage=task['stage'],
        payload=payload, payload_sha256=digest(payload), artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files}))
    return task['key']


def merged(rows):
    flat, groups, portfolios = [], defaultdict(list), defaultdict(list)
    for r in rows:
        common = {k: r[k] for k in ('instrument', 'model', 'budget_bytes', 'target_scale', 'q')}
        common.update({k: r[k] for k in ('horizon', 'phase_quarters', 'ownership', 'family', 'seed') if k in r})
        flat.append(dict(common, n=r['n'], adequate_support=r['adequate_support'], **r['contrasts'],
            serving_bytes=r['serving_bytes'], target_serving_bytes=r['target_serving_bytes'],
            supplied_base_bytes=r['supplied_base_bytes'], context_answers=r['context_answers'],
            fallback_answers=r['fallback_answers'], qstar_known_symbols=r['qstar_known_symbols'],
            qstar_known_transitions=r['qstar_known_transitions']))
        groups[tuple(common.get(k, d) for k, d in (('instrument', ''), ('horizon', 0), ('family', ''),
            ('model', ''), ('budget_bytes', 0), ('target_scale', 0), ('q', 0)))].append(r)
        portfolios[tuple(common.get(k, d) for k, d in (('instrument', ''), ('horizon', 0), ('phase_quarters', 0),
            ('ownership', ''), ('family', ''), ('seed', 0), ('model', ''), ('budget_bytes', 0), ('q', 0)))].append(r)
    aggregates, costs = [], []
    for key, members in sorted(groups.items()):
        for adequate in (False, True):
            selected = [r for r in members if r['n'] and (not adequate or r['adequate_support'])]
            n = sum(r['n'] for r in selected)
            for metric, (a, b) in core.GAINS.items():
                values = [r['contrasts'][metric] for r in selected]
                aggregates.append(dict(zip(('instrument', 'horizon', 'family', 'model', 'budget_bytes', 'target_scale', 'q'), key),
                    adequate_only=adequate, metric=metric, evaluable_panels=len(selected), answer_visits=n,
                    answer_weighted=math.fsum(r['sums'][a]-r['sums'][b] for r in selected)/n if n else None,
                    equal_panel=math.fsum(values)/len(values) if values else None,
                    positive_rows=sum(v > 0 for v in values),
                    within_band_rows=sum(v <= .05 for v in values) if metric.startswith('E') else None))
    for key, members in sorted(portfolios.items()):
        selected = [r for r in members if r['n']]
        n = sum(r['n'] for r in selected)
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        costs.append(dict(zip(('instrument', 'horizon', 'phase_quarters', 'ownership', 'family', 'seed', 'model', 'budget_bytes', 'q'), key),
            declared_targets=len(members), evaluable_targets=len(selected), answer_visits=n,
            diagnostic_serving_bytes=sum(bundles.values()), local_serving_bytes=sum(r['local_bytes'] for r in members),
            weighted_excess=math.fsum(r['sums'][10]-r['sums'][6] for r in selected)/n if n else None,
            equal_target_excess=math.fsum(r['contrasts']['Estar'] for r in selected)/len(selected) if selected else None))
    return flat, aggregates, costs


def merge(run, identity, payloads):
    stage = identity['stage']
    rows = [] if stage == 'prepare' else [r for k in identity['keys'] for r in io.lines(run/'panels'/k/'rows.jsonl')]
    expected = dict(synthetic=4096, prepare=0, evaluate=6144)[stage]
    if len(rows) != expected:
        raise ValueError('Complete B6e row domain differs')
    if rows:
        io.jsonlines(run/'rows.jsonl', rows)
        for name, data in zip(('contrasts', 'aggregates', 'portfolios'), merged(rows)):
            tables.write_csv(run/(name+'.csv'), data)
    checks = core.witnesses() if stage == 'synthetic' else []
    summary = dict(outcome=dict(synthetic='synthetic-target-base-controls-replayed',
        prepare='target-base-diagnostic-states-frozen', evaluate='descriptive-target-base-diagnostic-completed')[stage],
        tasks=len(payloads), rows=len(rows), frozen_bundles=sum(p.get('frozen_bundles', 0) for p in payloads),
        activity_checks=checks, activity_passed=all(c['passed'] for c in checks) if checks else None,
        channels=list(core.CHANNELS), no_statistical_inference=True, teacher_forcing=True,
        retrospective=stage != 'synthetic', target_payload_reads=0 if stage == 'prepare' else None,
        unobserved_scale_forecast=False, snapshot_reads=0)
    atomic(run/'summary.json', summary)
    atomic(run/'report.md', ('# B6e '+stage+'\n\nSource-local target-base substitution with frozen residual.\n'
        'Complete paired losses, dual weightings, copy/support ledgers and full supplied-table costs.\n'
        'Not an unobserved-scale forecast, calibrated test, causal proof or autonomous closure.\n').encode())
    return summary
