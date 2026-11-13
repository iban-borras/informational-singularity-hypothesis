"""B6d adapters, resumable workers and complete descriptive reductions."""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np

from . import cross_scale as old
from . import cross_scale_source as io
from . import dependency_grammar as grammar
from . import dependency_grammar_source as events
from . import finite_memory as memory
from . import finite_memory_source as tables
from . import scale_transport as core
from .runtime import atomic, canonical, digest, read, sha


TARGETS = tuple(range(26, 37, 2))


def array(folder, name):
    return np.load(Path(folder)/name, mmap_mode='r', allow_pickle=False)


def score(folder, tag, state, target, supports, ancestry, training, references, common, guard):
    folder = Path(folder)
    compiled = core.compile_state(state, common['target_scale'])
    first, used = core.trace(compiled, target)
    local, mg, shared = (references[k] for k in ('local', 'mg', 'shared'))
    local_loss, _ = old.trace(old.compile_state(local), target)
    mg_loss, _ = memory.trace(mg, target)
    shared_loss, _ = memory.trace(shared, target)
    values = np.column_stack((first, local_loss[:, 2], local_loss[:, 0], mg_loss, shared_loss))
    events.save_array(folder/(tag+'-losses.npy'), values)
    events.save_array(folder/(tag+'-used.npy'), used)
    atomic(folder/(tag+'-references.json'), references)
    rows = []
    copy = old.copy_diagnostics(training, supports, target, ancestry, used)
    first_copy = old.copy_diagnostics(training, supports, target, ancestry, np.zeros_like(used)) if np.any(used) else copy
    for q in grammar.QS:
        guard()
        row = core.reduce(values, used, target, supports, ancestry, training, state, local, shared, q, copy, first_copy)
        row.update(common, bundle_sha256=digest(state), references_sha256=digest(references),
            primitive_tag=tag, runtime_table_bytes=sum(x.nbytes for x in compiled),
            delta_exponent=common['target_scale']-state['source_exponents'][1])
        rows.append(row)
    return rows


def predecessor_state(identity, slot, exponent, model, budget):
    return read(io.model_path(identity['b6b_prepared_run'], old.panel(slot, exponent), model, budget))


def prepare_slot(folder, task, guard):
    ident, slot = task['inputs'], task['slot']
    bindings = {b['key']: b for b in ident['bindings']}
    training = {}
    for exponent in (20, 22, 24):
        key = old.panel(slot, exponent)
        saved, _, _ = events.load_events(ident['source_run'], bindings[key], 23, ident['parent_identity'])
        tokens = io.frozen_array(ident['b6b_prepared_run'], key, 'train.npy')
        if not np.array_equal(tokens, events.event_tokens(saved, 1 << exponent)):
            raise ValueError('B23 saved-event/token identity differs')
        events.save_array(folder/f'train-{exponent}.npy', tokens)
        events.save_array(folder/f'events-{exponent}.npy', saved)
        training[exponent] = (saved, tokens)
    rows = []
    for budget in grammar.BUDGETS:
        source20 = predecessor_state(ident, slot, 20, 'F1', budget)
        source22 = predecessor_state(ident, slot, 22, 'F1', budget)
        for model in memory.MODELS:
            guard()
            anchor = predecessor_state(ident, slot, 24, model, budget)
            production = core.bundle(anchor, source22, routing=slot)
            atomic(folder/f'{model}-{budget}.json', production)
            diagnostic = core.bundle(predecessor_state(ident, slot, 22, model, budget), source20, (20, 22), (24,), slot)
            atomic(folder/f'diagnostic-{model}-{budget}.json', diagnostic)
            references = dict(local=anchor, mg=predecessor_state(ident, slot, 24, 'MG', budget),
                shared=read(Path(ident['b6c_prepared_run'])/'panels'/old.slot_key(slot)/f'{model}-{budget}.json'))
            saved, target = training[24]
            ancestry = np.zeros((len(target), 5), np.int64)
            rows.extend(score(folder, f'diagnostic-{model}-{budget}', diagnostic, target, saved,
                ancestry, [training[20], training[22]], references,
                dict(model=model, budget_bytes=budget, target_scale=24,
                     instrument='source-only-diagnostic', **slot), guard))
    io.jsonlines(folder/'rows.jsonl', rows)
    return dict(rows=len(rows), slot=slot, frozen_bundles=16, target_payload_reads=0,
        snapshot_reads=0, teacher_forcing=True, source_diagnostic_selects_nothing=True)


def evaluate_slot(folder, task, guard):
    ident, slot = task['inputs'], task['slot']
    prepared = Path(ident['prepared_run'])/'panels'/old.slot_key(slot)
    bindings = {b['key']: b for b in ident['bindings']}
    training = [(array(prepared, f'events-{e}.npy'), array(prepared, f'train-{e}.npy')) for e in (22, 24)]
    rows = []
    for exponent in TARGETS:
        guard()
        key = old.panel(slot, exponent)
        predecessor = read(Path(ident['b6_prepared_run'])/'panels'/key/'checkpoint.json')['payload']
        supports, _, ancestry = events.load_events(ident['source_run'], bindings[key], 24,
            ident['parent_identity'], True, predecessor)
        target = events.event_tokens(supports, 1 << exponent).astype(np.uint8)
        if not np.array_equal(target, io.frozen_array(ident['b6b_evaluated_run'], key, 'target.npy')):
            raise ValueError('B24 saved-event/token identity differs')
        for name, value in (('target', target), ('supports', supports), ('ancestry', ancestry)):
            events.save_array(folder/f'{name}-{exponent}.npy', value)
        for budget in grammar.BUDGETS:
            for model in memory.MODELS:
                state = read(prepared/f'{model}-{budget}.json')
                references = dict(local=predecessor_state(ident, slot, exponent, model, budget),
                    mg=predecessor_state(ident, slot, exponent, 'MG', budget),
                    shared=read(Path(ident['b6c_prepared_run'])/'panels'/old.slot_key(slot)/f'{model}-{budget}.json'))
                rows.extend(score(folder, f'f{exponent}-{model}-{budget}', state, target, supports,
                    ancestry, training, references, dict(model=model, budget_bytes=budget,
                        target_scale=exponent, instrument='retrospective-B24', **slot), guard))
    io.jsonlines(folder/'rows.jsonl', rows)
    return dict(rows=len(rows), slot=slot, snapshot_reads=0, retrospective=True, teacher_forcing=True)


def synthetic_case(folder, family, seed, guard, n=32768):
    training, states = {}, {}
    for exponent in (20, 22, 24, 26):
        guard()
        tokens = core.synthetic(family, seed, exponent, 'training', n)
        events.save_array(folder/f'train-{exponent}.npy', tokens)
        training[exponent] = (io.synthetic_support(tokens), tokens)
        pool = memory.candidates(tokens, guard=guard)
        for budget in grammar.BUDGETS:
            for model in memory.MODELS:
                state, _ = memory.fit(tokens, pool, model, budget, guard)
                states[exponent, model, budget] = state
                atomic(folder/f'local-{exponent}-{model}-{budget}.json', state)
            mg = memory.export_grammar(grammar.fit(tokens, budget, guard))
            states[exponent, 'MG', budget] = mg
            atomic(folder/f'local-{exponent}-MG-{budget}.json', mg)
    base, pool, _ = old.segmented_counts([training[e][1] for e in (20, 22, 24)], guard=guard)
    for budget in grammar.BUDGETS:
        for model in memory.MODELS:
            shared, _ = old.fit(base, pool, model, budget, guard)
            atomic(folder/f'shared-{model}-{budget}.json', shared)
    rows = []
    for exponent, pair in ((24, (20, 22)), (26, (22, 24))):
        target = training[24][1] if exponent == 24 else core.synthetic(family, seed, exponent, 'evaluation', n)
        supports = io.synthetic_support(target)
        ancestry = np.zeros((len(target), 5), np.int64)
        events.save_array(folder/f'target-{exponent}.npy', target)
        for budget in grammar.BUDGETS:
            for model in memory.MODELS:
                state = core.bundle(states[pair[1], model, budget], states[pair[0], 'F1', budget], pair, (exponent,),
                    dict(family=family, seed=seed))
                tag = f'f{exponent}-{model}-{budget}'
                atomic(folder/(tag+'-bundle.json'), state)
                references = dict(local=states[exponent, model, budget], mg=states[exponent, 'MG', budget],
                                  shared=read(folder/f'shared-{model}-{budget}.json'))
                rows.extend(score(folder, tag, state, target, supports, ancestry,
                    [training[e] for e in pair], references,
                    dict(model=model, budget_bytes=budget, target_scale=exponent,
                         family=family, seed=seed, instrument='synthetic'), guard))
    io.jsonlines(folder/'rows.jsonl', rows)
    return dict(rows=len(rows), family=family, seed=seed, snapshot_reads=0,
                activity_checks=core.activity(family, seed, rows), synthetic_tokens=n)


def worker(task):
    from hsi_v2_b_cross_scale_prediction import RunBudget
    folder, stage = Path(task['folder']), task['stage']
    if io.checkpoint(folder, task['identity'], task['key'], stage) is not None:
        return task['key']
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if stage == 'synthetic':
        payload = synthetic_case(folder, task['family'], task['seed'], clock.sample)
    elif stage == 'prepare':
        payload = prepare_slot(folder, task, clock.sample)
    elif stage == 'evaluate':
        payload = evaluate_slot(folder, task, clock.sample)
    else:
        raise ValueError('Unknown B6d stage')
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    files = [p for p in sorted(folder.rglob('*')) if p.is_file() and p != folder/'checkpoint.json'
             and not p.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(identity_sha256=task['identity'], key=task['key'], stage=stage,
        payload=payload, payload_sha256=digest(payload), artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files}))
    return task['key']


def merged(rows):
    flat, groups, portfolios = [], defaultdict(list), defaultdict(list)
    for r in rows:
        common = {k: r[k] for k in ('instrument', 'model', 'budget_bytes', 'target_scale', 'q')}
        common.update({k: r[k] for k in ('horizon', 'phase_quarters', 'ownership', 'family', 'seed') if k in r})
        flat.append(dict(common, n=r['n'], adequate_support=r['adequate_support'],
            **r['contrasts'], serving_bytes=r['serving_bytes'], anchor_bytes=r['anchor_bytes'],
            context_answers=r['context_answers'], known_symbols=r['known_symbols'],
            common_copy_matches=r['common_copy_matches'], first_order_copy_matches=r['first_order_copy_matches']))
        group = (r['instrument'], r.get('horizon', 0), r.get('family', ''), r['model'], r['budget_bytes'], r['target_scale'], r['q'])
        groups[group].append(r)
        portfolio = (r['instrument'], r.get('horizon', 0), r.get('phase_quarters', 0), r.get('ownership', ''),
                     r.get('family', ''), r.get('seed', 0), r['model'], r['budget_bytes'], r['q'])
        portfolios[portfolio].append(r)
    aggregates = []
    for key, members in sorted(groups.items()):
        for adequate_only in (False, True):
            selected = [r for r in members if r['n'] and (not adequate_only or r['adequate_support'])]
            count = sum(r['n'] for r in selected)
            for metric, (a, b) in core.GAINS.items():
                numerator = math.fsum(r['sums'][a]-r['sums'][b] for r in selected)
                averages = [r['contrasts'][metric] for r in selected]
                aggregates.append(dict(instrument=key[0], horizon=key[1], family=key[2], model=key[3],
                    budget_bytes=key[4], target_scale=key[5], q=key[6], adequate_only=adequate_only,
                    metric=metric, evaluable_panels=len(selected), answer_visits=count,
                    answer_weighted=numerator/count if count else None,
                    equal_panel=math.fsum(averages)/len(averages) if averages else None,
                    positive_rows=sum(v > 0 for v in averages),
                    within_band_rows=sum(v <= .05 for v in averages) if metric.startswith('E_') else None))
    costs = []
    for key, members in sorted(portfolios.items()):
        selected = [r for r in members if r['n']]
        count = sum(r['n'] for r in selected)
        sums = [math.fsum(r['sums'][j] for r in selected) for j in range(len(core.CHANNELS))]
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        costs.append(dict(instrument=key[0], horizon=key[1], phase_quarters=key[2], ownership=key[3],
            family=key[4], seed=key[5], model=key[6], budget_bytes=key[7], q=key[8],
            declared_targets=len(members), evaluable_targets=len(selected), answer_visits=count,
            transport_serving_bytes=sum(bundles.values()), local_serving_bytes=sum(r['local_bytes'] for r in members),
            shared_serving_bytes=max(r['shared_bytes'] for r in members),
            weighted_transport_excess=(sums[3]-sums[6])/count if count else None,
            equal_target_transport_excess=math.fsum(r['contrasts']['E_T2'] for r in selected)/len(selected) if selected else None))
    return flat, aggregates, costs


def merge(run, identity, payloads):
    rows = [r for key in identity['keys'] for r in io.lines(run/'panels'/key/'rows.jsonl')]
    flat, aggregates, costs = merged(rows)
    io.jsonlines(run/'rows.jsonl', rows)
    tables.write_csv(run/'contrasts.csv', flat)
    tables.write_csv(run/'aggregates.csv', aggregates)
    tables.write_csv(run/'portfolios.csv', costs)
    checks = [c for p in payloads for c in p.get('activity_checks', [])]
    expected = {'synthetic': 4096, 'prepare': 1024, 'evaluate': 6144}[identity['stage']]
    if len(rows) != expected:
        raise ValueError('Complete B6d row domain differs')
    if identity['stage'] == 'synthetic' and len(checks) != 24:
        raise ValueError('Synthetic activity domain differs')
    outcome = dict(synthetic='synthetic-scale-transport-capabilities-measured',
        prepare='scale-transport-states-frozen', evaluate='descriptive-scale-probability-transport-completed')[identity['stage']]
    summary = dict(outcome=outcome, rows=len(rows), tasks=len(identity['keys']),
        activity_checks=checks, activity_passed=all(c['passed'] for c in checks) if checks else None,
        snapshot_reads=0, no_statistical_inference=True, retrospective=identity['stage'] != 'synthetic',
        teacher_forcing=True, channels=list(core.CHANNELS))
    atomic(run/'summary.json', summary)
    atomic(run/'report.md', ('# B6d '+identity['stage']+'\n\n'+
        'Complete signed results: contrasts.csv; both weightings: aggregates.csv;\n'
        'full declared serving costs: portfolios.csv; paired copy/support ledgers: rows.jsonl.\n\n'
        'No winner selection, significance, copy independence, physical law or autonomous closure.\n').encode())
    return summary
