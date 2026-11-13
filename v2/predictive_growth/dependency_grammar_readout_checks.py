"""Read-only B6 result accounting; standard library, no executor imports."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check(run, expected):
    run = Path(run).resolve()
    assert sha(run/'manifest.json') == expected, 'Manifest differs'
    manifest = json.loads((run/'manifest.json').read_text())
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file()}
    assert actual == set(manifest['artifacts']) | {'manifest.json'}, 'Inventory differs'
    for name, digest in manifest['artifacts'].items():
        path = (run/name).resolve()
        assert run in path.parents and sha(path) == digest, f'Artifact differs: {name}'
    identity = json.loads((run/'identity.json').read_text())
    ablation = identity.get('predictors') == ['M0', 'M1', 'MG', 'QA']
    assert sha(run/'identity.json') == manifest['identity_sha256']
    cases = [dict(family=f, seed=s, length=8192, resources=False)
             for f in ('independent', 'markov1', 'long-context', 'rare-shared', 'copied-blocks')
             for s in range(1, 5)]
    cases += [dict(family=f, seed=1, length=n, resources=False)
              for f, n in (('empty', 0), ('singleton', 1), ('constant', 8192))]
    cases += [dict(family='long-context', seed=1, length=1 << k, resources=True) for k in (14, 16, 18)]
    assert identity['cases'] == cases
    with (run/'matrix.csv').open(newline='') as stream:
        matrix = list(csv.DictReader(stream))
    indexed = {(r['family'], int(r['seed']), int(r['length']), r['resources'] == 'True',
                int(r['budget_bytes']), int(r['q'])): r for r in matrix}
    assert len(indexed) == len(matrix) == 190
    grouped, resources, rules = defaultdict(list), [], []
    max_loss_error, literal_error, gap_error, models, rows, arrangements = 0., 0., 0., 0, 0, 0
    for i, case in enumerate(cases):
        job = json.loads((run/'jobs'/f'{i:03}.json').read_text())
        payload = job['payload']
        assert job['case'] == payload['case'] == case
        assert job['identity_sha256'] == manifest['identity_sha256']
        assert hashlib.sha256(canonical(payload)).hexdigest().upper() == job['payload_sha256']
        assert payload['hsi_payload_reads'] == 0
        assert len(payload['models']) == 2
        for model in payload['models']:
            assert len(canonical(model)) <= model['budget_bytes']
            assert sum(model['unigram']) == case['length']
            models += 1
        for row in payload['rows']:
            rows += 1
            key = (case['family'], case['seed'], case['length'], case['resources'], row['budget_bytes'], row['q'])
            csv_row = indexed[key]
            model, = [m for m in payload['models'] if m['budget_bytes'] == row['budget_bytes']]
            assert len(canonical(model)) == row['retained_bytes'] == int(csv_row['retained_bytes'])
            assert len(model['contexts']) == row['contexts'] == int(csv_row['contexts'])
            assert len(model['rules']) == row['rules'] == int(csv_row['rules'])
            n = len([j for j in range(row['q'], case['length']//row['q']*row['q'], row['q']) if j >= 128])
            assert row['original']['n'] == n == int(csv_row['n'])
            assert row['original']['tail_tokens'] == case['length'] % row['q']
            assert [r['seed'] for r in row['arrangements']] == list(range(1, 2 if case['resources'] else 32))
            literal_error = max(literal_error, row['literal_max_error'])
            for r in [row['original'], *row['arrangements']]:
                if not n:
                    assert r['losses'] is None and r['gain'] is None
                    if ablation:
                        assert r['context_gain'] is None and r['smoothing_gain'] is None
                    continue
                assert r['n'] == n
                assert len(r['losses']) == len(r['loss_sums']) == (4 if ablation else 3)
                error = max(abs(x-y/n) for x, y in zip(r['losses'], r['loss_sums']))
                max_loss_error = max(max_loss_error, error)
                assert error < 1e-11
                assert isclose(r['gain'], r['losses'][1]-r['losses'][2], abs_tol=1e-12)
                if ablation:
                    error = max(abs(r['gain']-r['smoothing_gain']-r['context_gain']),
                                abs(r['smoothing_gain']-r['losses'][1]+r['losses'][3]),
                                abs(r['context_gain']-r['losses'][3]+r['losses'][2]))
                    gap_error = max(gap_error, error)
                    assert error < 1e-11
            arrangements += len(row['arrangements'])
            if n:
                for name, loss in zip(('loss_M0', 'loss_M1', 'loss_MG', 'loss_QA'), row['original']['losses']):
                    assert isclose(float(csv_row[name]), loss, abs_tol=1e-12)
                assert isclose(float(csv_row['gain']), row['original']['gain'], abs_tol=1e-12)
                gains = [r['gain'] for r in row['arrangements']]
                assert (min(gains), median(gains), max(gains)) == (
                    row['reference_gain_min'], row['reference_gain_median'], row['reference_gain_max'])
                if ablation:
                    for name in ('smoothing_gain', 'context_gain'):
                        assert isclose(float(csv_row[name]), row['original'][name], abs_tol=1e-12)
                        values = [r[name] for r in row['arrangements']]
                        for suffix, fn in (('min', min), ('median', median), ('max', max)):
                            key = f'reference_{name}_{suffix}'
                            assert isclose(row[key], fn(values), abs_tol=1e-12)
                            assert isclose(float(csv_row[key]), row[key], abs_tol=1e-12)
            if case['resources']:
                resources.append(dict(length=case['length'], budget=row['budget_bytes'],
                    retained_bytes=row['retained_bytes'], contexts=row['contexts'],
                    runtime_table_bytes=row['runtime_table_bytes'], job_active_seconds=job['active_seconds']))
            else:
                grouped[case['family'], row['budget_bytes'], row['q']].append(row)
    summary = json.loads((run/'summary.json').read_text())
    for budget in (65536, 262144):
        for family, q, direction, threshold in (
            ('independent', 1, 'upper', .03), ('markov1', 1, 'upper', .03),
            ('long-context', 1, 'lower', .04), ('long-context', 4, 'lower', .02),
            ('rare-shared', 1, 'lower', .02), ('copied-blocks', 64, 'gap-upper', .08)):
            group = grouped[family, budget, q]
            assert len(group) == 4
            values = [r['original']['gain'] for r in group]
            if direction == 'gap-upper':
                values = [abs(r['original']['gain']-r['reference_gain_median']) for r in group]
            value = mean(values)
            passed = value >= threshold if direction == 'lower' else value <= threshold
            recorded, = [c for c in summary['checks'] if (c['family'], c['budget_bytes'], c['q']) == (family, budget, q)]
            assert isclose(recorded['value'], value, abs_tol=1e-12) and recorded['passed'] == passed
            rules.append(dict(family=family, budget=budget, q=q, value=value, passed=passed))
    assert all(r['passed'] for r in rules) == summary['passed']
    panels = []
    for (family, budget, q), group in sorted(grouped.items()):
        gains = [r['original']['gain'] for r in group if r['original']['gain'] is not None]
        panels.append(dict(family=family, budget=budget, q=q, cases=len(group),
            gain_min=min(gains) if gains else None, gain_mean=mean(gains) if gains else None,
            gain_max=max(gains) if gains else None,
            movable_cases=sum(r['movable'] for r in group),
            original_above_reference=sum(r['original']['gain'] > r['reference_gain_max'] for r in group if r['original']['gain'] is not None),
            reference_median_mean=mean(r['reference_gain_median'] for r in group if r['reference_gain_median'] is not None) if gains else None))
        if ablation:
            for name in ('smoothing_gain', 'context_gain'):
                values = [r['original'][name] for r in group if r['original'][name] is not None]
                panels[-1][name+'_mean'] = mean(values) if values else None
                panels[-1]['reference_'+name+'_median_mean'] = mean(
                    r['reference_'+name+'_median'] for r in group
                    if r['reference_'+name+'_median'] is not None) if values else None
    return dict(manifest_sha256=expected, artifacts=len(manifest['artifacts']), cases=len(cases),
                models=models, rows=rows, reference_scores=arrangements, checks=rules, panels=panels,
                resource_profiles=resources, maximum_loss_sum_mean_error=max_loss_error,
                qa_included=ablation, maximum_qa_decomposition_error=gap_error if ablation else None,
                recorded_literal_max_error=literal_error, recomputation_scope='stored losses and accounting; no prediction replay',
                not_an_independent_review=True, hsi_reads=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or run in output.parents or output.exists():
        raise ValueError('Write to a new file outside the completed run')
    result = check(run, args.manifest_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as out:
        out.write(canonical(result))
    print(f'Checked {result["artifacts"]} artifacts, {result["rows"]} rows and {len(result["checks"])} capability rules')
    if args.verbose:
        print(json.dumps(result, indent=2))
    else:
        print(f'Structured checks: {output}; no prediction replay or independent-audit claim')


if __name__ == '__main__':
    main()
