"""Authorized synthetic bank; science in r0, verification in oracle."""
import csv
from fractions import Fraction
from pathlib import Path
import time

from . import fixtures, r0
from .runtime import atomic, canonical, digest, read, replace, sha


FIELDS = ['case_id', 'recipe_id', 'partition_id', 'word_id', 'target_id', 'start', 'stop', 'ones_observed',
          'pred_num', 'pred_den', 'lower_ones', 'upper_ones', 'loss_num', 'loss_den',
          'domain_status', 'identification_status', 'prediction_status', 'target_status']


def checkpoint(folder, binding):
    folder = Path(folder)
    marker = folder/'complete.json'
    if not marker.exists():
        return None
    data = read(marker)
    if data['binding'] != binding:
        raise ValueError('Checkpoint code or input changed; use a new run directory')
    for name, expected in data['artifacts'].items():
        if sha(folder/name) != expected:
            raise ValueError(f'Checkpoint changed: {folder/name}')
    return read(folder/'summary.json')


def execute_job(task):
    case, folder, binding = task['case'], Path(task['folder']), task['binding']
    cached = checkpoint(folder, binding)
    if cached is not None:
        return cached
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder/'case.json', case)
    started = time.perf_counter()
    summary = dict(case_id=case['case_id'], mode=case['mode'], rows=0,
                   duplicate_of=case.get('duplicate_of'), evaluation_role=case.get('evaluation_role'))
    summary['recipe_bytes'] = len(canonical(case['recipe']))
    summary['prediction_status'] = 'not-evaluated'
    source_summaries, source_seconds, prediction_seconds = [], 0., 0.
    recipe_id, partition_id = digest(case['recipe']), digest(case['boundaries'])
    try:
        engine = r0.Recipe(case['recipe'], case['source_length'])
        engine.plan(case['boundaries'], 0, 1)
    except r0.DomainError as exc:
        if case['mode'] != 'reject':
            raise
        summary.update(domain_status='recipe-domain-not-derivable', rejection=str(exc))
        query_list, plans = [], []
    else:
        if case['mode'] == 'reject':
            raise AssertionError('Invalid fixture accepted')
        if engine.length != case['output_length']:
            raise AssertionError('Synthetic recipe length mismatch')
        query_list = fixtures.queries(case)
        plans = [engine.plan(case['boundaries'], a, b) for a, b in query_list]
        summary['domain_status'] = 'derivable' if plans else 'target-support-not-derivable'
    summary['recipe_validation_and_planning_seconds'] = time.perf_counter()-started
    temporary = folder/'predictions.csv.partial'
    with temporary.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        words = [(i, f'{i:08b}') for i in range(256)] if case['kind'] == 'exhaustive' else [(0, case['bits'])]
        for word_id, bits in words if plans else []:
            clock = time.perf_counter()
            counts = [bits[a:b].count('1') for a, b in zip(case['boundaries'], case['boundaries'][1:])]
            source_seconds += time.perf_counter()-clock
            source_summaries.append(dict(word_id=word_id, counts=counts))
            truth = fixtures.materialize_truth(bits, case['recipe'])
            prefix, total = [0], 0
            for bit in truth:
                total += bit == '1'
                prefix.append(total)
            records, numeric = [], []
            for target_id, ((a, b), plan) in enumerate(zip(query_list, plans)):
                clock = time.perf_counter()
                point, lower, upper = plan.predict(counts)
                prediction_seconds += time.perf_counter()-clock
                observed = prefix[b]-prefix[a]
                if not lower <= observed <= upper or not lower <= point <= upper:
                    raise ArithmeticError('Identification bounds violated')
                loss = abs(observed-point)
                radius = max(point-lower, upper-point)/(b-a)
                numeric.append((b-a, observed, point, lower, upper))
                records.append(dict(case_id=case['case_id'], recipe_id=recipe_id,
                                    partition_id=partition_id, word_id=word_id, target_id=target_id,
                                    start=a, stop=b, ones_observed=observed,
                                    pred_num=point.numerator, pred_den=point.denominator,
                                    lower_ones=lower, upper_ones=upper,
                                    loss_num=loss.numerator, loss_den=loss.denominator,
                                    domain_status='derivable',
                                    identification_status='exact' if lower == upper else 'bounded-within-budget'
                                    if radius <= Fraction(1, 64) else 'insufficient-at-budget',
                                    prediction_status='within-budget' if loss/(b-a) <= Fraction(1, 64) else 'outside-budget',
                                    target_status='not-a-profile'))
            if case['mode'] == 'profile':
                summary['profile'] = r0.score(numeric, Fraction(sum(counts), len(bits)))
                for row in records:
                    row['target_status'] = summary['profile']['target_status']
                # Persistence is available only when the parent grid is determined by complete source cells.
                k, n = len(numeric), len(bits)
                grid = [j*n//k for j in range(k+1)]
                if all(p in case['boundaries'] for p in grid):
                    locations = {b: i for i, b in enumerate(case['boundaries'])}
                    parent = [Fraction(sum(counts[locations[a]:locations[b]]), b-a)
                              for a, b in zip(grid, grid[1:])]
                    loss = sum(abs(o-width*p) for (width, o, *_), p in zip(numeric, parent))/sum(r[0] for r in numeric)
                    summary['persistence_baseline'] = [loss.numerator, loss.denominator]
                else:
                    summary['persistence_baseline'] = 'not-available-at-source-resolution'
            writer.writerows(records)
            summary['rows'] += len(records)
    if summary['rows']:
        summary.pop('prediction_status')
    replace(temporary, folder/'predictions.csv')
    probes = []
    if summary['domain_status'] == 'target-support-not-derivable':
        bits = case['bits']
        counts = [bits[a:b].count('1') for a, b in zip(case['boundaries'], case['boundaries'][1:])]
        truth = fixtures.materialize_truth(bits, case['recipe'])
        for a in range(len(truth)):
            for b in range(a+1, len(truth)+1):
                p, lo, hi = engine.plan(case['boundaries'], a, b).predict(counts)
                probes.append([a, b, truth[a:b].count('1'), p.numerator, p.denominator, lo, hi])
    atomic(folder/'short_algebraic_probes.json', probes)
    atomic(folder/'source_summaries.json', source_summaries)
    summary.update(source_summary_seconds=source_seconds, prediction_seconds=prediction_seconds,
                   source_summary_bytes=len(canonical(source_summaries)))
    summary['elapsed_seconds'] = time.perf_counter()-started
    atomic(folder/'summary.json', summary)
    atomic(folder/'complete.json', dict(binding=binding, artifacts={
        name: sha(folder/name) for name in ('case.json', 'source_summaries.json', 'predictions.csv',
                                          'short_algebraic_probes.json', 'summary.json')}))
    return summary


def tasks(run, cases, identity):
    return [dict(case=c, folder=str(Path(run)/c['case_id']),
                 binding=digest(dict(identity=identity, case=c))) for c in cases]
