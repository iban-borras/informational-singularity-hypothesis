"""Complete B6c tables, fixed dual weightings and cost portfolios; no winners."""
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from . import cross_scale as core
from . import cross_scale_source as adapter
from .finite_memory_source import write_csv
from .runtime import atomic, canonical, digest, read


METRICS = ('loss_mean', 'A', 'G', 'K', 'E', 'D')


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for population in ('all', 'adequate'):
            if population == 'adequate' and (row['sparse_support'] or row['sparse_training']):
                continue
            # Panel reduction over phase/ownership; h/family/budget/q never pooled.
            key = (population, row['instrument'], str(row['source_scale']), row['target_scale'],
                   row['model'], row['budget_bytes'], row['horizon'], row['q'])
            groups[key].append(row)
    out = []
    names = ('population', 'instrument', 'source_scale', 'target_scale', 'model', 'budget_bytes', 'horizon', 'q')
    for key, group in sorted(groups.items()):
        scored = [r for r in group if r['n']]
        n = sum(r['n'] for r in scored)
        record = dict(zip(names, key), panels=len(group), scored_panels=len(scored),
                      empty_panels=len(group)-len(scored), n=n)
        for metric in METRICS:
            record[metric+'_answer_weighted'] = math.fsum(r[metric]*r['n'] for r in scored)/n if n else None
            record[metric+'_equal_panel'] = math.fsum(r[metric] for r in scored)/len(scored) if scored else None
            record[metric+'_positive'] = sum(r[metric] > r[metric+'_tolerance'] for r in scored)
            record[metric+'_negative'] = sum(r[metric] < -r[metric+'_tolerance'] for r in scored)
        record['context_coverage'] = sum(r['context_answers'] for r in scored)/n if n else None
        for epsilon in (0, .01, .05):
            record['E_le_'+str(epsilon)] = sum(r['E'] <= (r['E_tolerance'] if epsilon == 0 else epsilon) for r in scored)
        out.append(record)
    # Scale macro averages keep the complete instrument slot fixed.
    macro = defaultdict(list)
    for row in rows:
        for population in ('all', 'adequate'):
            if not row['n'] or population == 'adequate' and (row['sparse_support'] or row['sparse_training']):
                continue
            key = (population, row['instrument'], str(row['source_scale']), row['model'],
                   row['budget_bytes'], row['horizon'], row['phase_quarters'], row['ownership'], row['q'])
            macro[key].append(row)
    macros = []
    names = ('population', 'instrument', 'source_scale', 'model', 'budget_bytes', 'horizon',
             'phase_quarters', 'ownership', 'q')
    for key, group in sorted(macro.items()):
        n = sum(r['n'] for r in group)
        record = dict(zip(names, key), target_scales=len(group), n=n)
        for metric in METRICS:
            record[metric+'_scale_macro'] = math.fsum(r[metric] for r in group)/len(group)
            record[metric+'_answer_weighted'] = math.fsum(r[metric]*r['n'] for r in group)/n
        macros.append(record)
    return out, macros


def portfolios(identity):
    rows = []
    for slot in core.slots():
        for budget in (65536, 262144):
            for name in core.memory.MODELS:
                shared_path = Path(identity['prepared_run'])/'panels'/core.slot_key(slot)/f'{name}-{budget}.json'
                shared = read(shared_path)
                for domain, scales in (('all-nine', core.SCALES), ('forward-six', core.SCALES[3:])):
                    states = [read(adapter.model_path(identity['b6b_prepared_run'], core.panel(slot, e), name, budget)) for e in scales]
                    routes = dict(scales=list(scales), shared_state=digest(shared),
                                  independent_states=[digest(s) for s in states])
                    shared_routes = dict(target_scales=list(scales), state=digest(shared))
                    local_routes = dict(target_scales=list(scales), states=routes['independent_states'])
                    rows.append(dict(**slot, model=name, budget_bytes=budget, domain=domain,
                        shared_predictive_bytes=len(canonical(shared)), independent_predictive_bytes=sum(len(canonical(s)) for s in states),
                        independent_state_count=len(states), unique_independent_identities=len(set(routes['independent_states'])),
                        shared_routing_bytes=len(canonical(shared_routes)),
                        independent_routing_bytes=len(canonical(local_routes)), routing=routes))
    return rows


def plots(run, aggregates, portfolio, rows, guard=lambda: None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(run)/'figures'
    root.mkdir(exist_ok=True)
    indexed = {(r['population'], r['horizon'], r['budget_bytes'], r['model'], r['source_scale'],
                r['target_scale']): r for r in aggregates if r['q'] == 1}
    for h in (16, 32):
        for budget in (65536, 262144):
            for name in core.STATES:
                guard()
                for population in ('all', 'adequate'):
                    fig, axes = plt.subplots(1, 4, figsize=(16, 5), constrained_layout=True)
                    sources = [*map(str, core.SCALES), 'shared']
                    for ax, metric in zip(axes, ('G', 'K', 'E', 'context_coverage')):
                        grid = np.full((10, 9), np.nan)
                        for i, e in enumerate(sources):
                            for j, f in enumerate(core.SCALES):
                                row = indexed.get((population, h, budget, name, e, f))
                                if row:
                                    value = row[metric] if metric == 'context_coverage' else row[metric+'_answer_weighted']
                                    grid[i, j] = np.nan if value is None else value
                        view = ax.imshow(np.ma.masked_invalid(grid), aspect='auto', cmap='cividis' if metric == 'context_coverage' else 'coolwarm')
                        ax.set(xticks=range(9), xticklabels=core.SCALES, yticks=range(10), yticklabels=sources,
                               xlabel='B24 target exponent', ylabel='B23 source exponent', title=metric)
                        fig.colorbar(view, ax=ax, shrink=.7)
                    fig.suptitle(f'{name}, h{h}, {budget//1024} KiB; q1; {population}; answer weighted. Grey/blank = unsupported or empty.')
                    fig.savefig(root/f'{name}-h{h}-b{budget}-{population}.png', dpi=120)
                    plt.close(fig)
    # No equal-cost claim: each point uses its actual state/portfolio bytes.
    serving = defaultdict(list)
    for r in rows:
        if r['q'] == 1 and r['n'] and (r['instrument'] == 'shared' or r['source_scale'] == r['target_scale']):
            serving[r['instrument'], r['model'], r['budget_bytes'], r['horizon'], r['phase_quarters'], r['ownership']].append(r)
    for h in (16, 32):
        for name in core.memory.MODELS:
            guard()
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
            for p in portfolio:
                if p['horizon'] != h or p['model'] != name:
                    continue
                for instrument, color in (('matrix', '#34678a'), ('shared', '#b95b32')):
                    group = serving[instrument, name, p['budget_bytes'], h, p['phase_quarters'], p['ownership']]
                    selected = [r for r in group if r['target_scale'] in p['routing']['scales']]
                    n = sum(r['n'] for r in selected)
                    if n:
                        loss = math.fsum(r['prediction_sum'] for r in selected)/n
                        port_bytes = p['shared_predictive_bytes' if instrument == 'shared' else 'independent_predictive_bytes']
                        axes[1].scatter(port_bytes, loss, s=16, alpha=.5, color=color)
            for instrument, color in (('matrix', '#34678a'), ('shared', '#b95b32')):
                chosen = [r for r in rows if r['q'] == 1 and r['horizon'] == h and r['model'] == name and r['n']
                          and r['instrument'] == instrument]
                axes[0].scatter([r['retained_bytes'] for r in chosen], [r['loss_mean'] for r in chosen],
                                s=12, alpha=.5, color=color, label=instrument)
            axes[0].set(xlabel='Actual individual state bytes', ylabel='Bits/event', title='All q1 slot/scale rows; no winner selection')
            axes[0].legend()
            axes[1].set(xlabel='Actual predictive portfolio bytes', ylabel='Answer-weighted bits/event',
                        title=f'{name}, h{h}; all-nine / forward-six portfolios (not equal-cost)')
            fig.savefig(root/f'cost-{name}-h{h}.png', dpi=120)
            plt.close(fig)


def merge(run, identity, payloads, figures=True, guard=lambda: None):
    run = Path(run)
    rows = []
    if identity['stage'] != 'prepare':
        # Nested sparse diagnostics remain in immutable per-task JSONL files.
        for key in identity['keys']:
            guard()
            for row in adapter.lines(run/'panels'/key/'rows.jsonl'):
                rows.append({k: v for k, v in row.items() if k != 'diagnostics'})
        flat = [dict(r, span_bits_quantiles=' '.join(map(str, r['span_bits_quantiles']))) for r in rows]
        write_csv(run/'scores.csv', flat)
    activity = [c for p in payloads for c in p.get('activity_checks', [])]
    outcome = dict(synthetic='synthetic-cross-scale-capabilities-measured',
                   prepare='cross-scale-prediction-states-frozen',
                   evaluate='descriptive-cross-scale-predictive-transfer-completed')[identity['stage']]
    summary = dict(outcome=outcome, rows=len(rows), tasks=len(identity['keys']),
        activity_checks=activity, activity_passed=all(c['passed'] for c in activity) if activity else None,
        retrospective=identity['stage'] == 'evaluate', teacher_forcing=True,
        no_statistical_inference=True, model_selection_on_target=False, snapshot_reads=0)
    if identity['stage'] == 'evaluate':
        if len(rows) != 102528:
            raise AssertionError('Full transfer domain is incomplete')
        print('[readout] 102,528 rows; complete matrices, dual weightings, cost portfolios and figures; no winner selection', flush=True)
        aggregated, macros = aggregate(rows)
        write_csv(run/'aggregates.csv', aggregated)
        write_csv(run/'scale_macro.csv', macros)
        costs = portfolios(identity)
        atomic(run/'portfolios.json', costs)
        summary.update(primary_target=26, support_floors=[128, 1024, 4096],
                       decomposition='E=-G+D+(local_f1-local_family)',
                       copy_partition='bounded-index-only; unmatched does not mean copy-free')
        if figures:
            plots(run, aggregated, costs, rows, guard)
    atomic(run/'summary.json', summary)
    return summary
