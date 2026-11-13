"""Read-only recomputation from archived counts/predictions; no source scan."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def profile(result, name, k):
    p = result['profiles'][name]
    stride = len(p['counts'])//k
    counts = [sum(p['counts'][j*stride:(j+1)*stride]) for j in range(k)]
    edges = [p['start']+j*(p['stop']-p['start'])//k for j in range(k+1)]
    widths = [b-a for a, b in zip(edges, edges[1:])]
    return [c/w for c, w in zip(counts, widths)], widths


def weighted(values, weights):
    return math.fsum(v*w for v, w in zip(values, weights))/sum(weights)


def metrics(y, predicted, widths):
    total, used = sum(widths), 0
    for median, width in sorted(zip(y, widths)):
        used += width
        if 2*used >= total:
            break
    activity = weighted([abs(v-median) for v in y], widths)
    error = weighted([abs(v-p) for v, p in zip(y, predicted)], widths)
    return dict(error=error, activity=activity, max_error=max(abs(v-p) for v, p in zip(y, predicted)),
                signed_error=weighted([p-v for v, p in zip(y, predicted)], widths),
                observed_tv=math.fsum(abs(b-a) for a, b in zip(y, y[1:])),
                predicted_tv=math.fsum(abs(b-a) for a, b in zip(predicted, predicted[1:])),
                active=activity >= 1/1024,
                informative=bool(len(y) >= 16 and total >= 256 and min(widths) > 0
                                 and activity >= 1/1024 and error <= min(1/64, activity/2)))


def check(run, expected_manifest):
    if sha(run/'manifest.json') != expected_manifest.upper():
        raise ValueError('Manifest identity mismatch')
    manifest = read(run/'manifest.json')
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*')
              if p.is_file() and p.name != 'manifest.json' and not p.name.endswith('.partial')}
    if actual != set(manifest['artifacts']):
        raise ValueError('Inventory mismatch')
    for name, expected in manifest['artifacts'].items():
        path = (run/name).resolve()
        if run not in path.parents or sha(path) != expected:
            raise ValueError(f'Artifact mismatch: {name}')
    sources = {d: read(run/f'B{d}'/'result.json') for d in range(19, 25)}
    forecast = read(run/'forecast_before_readout.json')
    with (run/'errors_by_support_scale_horizon.csv').open(newline='', encoding='utf-8') as f:
        original = {(int(r['depth']), int(r['k']), r['support'], r['model']): r for r in csv.DictReader(f)}
    rows, largest_delta = {}, 0.
    for row in forecast['rows']:
        depth, k = 20+row['horizon'], row['k']
        for name, predicted in row['profiles'].items():
            y, widths = profile(sources[depth], name, k)
            values = metrics(y, predicted, widths)
            key = (depth, k, name, row['model'])
            old = original[key]
            for field, value in values.items():
                if isinstance(value, bool):
                    if value != (old[field] == 'True'):
                        raise AssertionError(f'Boolean mismatch {key} {field}')
                else:
                    delta = abs(value-float(old[field]))
                    largest_delta = max(delta, largest_delta)
                    if delta > 2e-10:
                        raise AssertionError(f'Arithmetic mismatch {key} {field}')
            rows[key] = dict(depth=depth, k=k, support=name, model=row['model'], **values)
    if set(rows) != set(original):
        raise AssertionError('Row coverage mismatch')
    for key, row in rows.items():
        reference = min(rows[key[:3]+(m,)]['error'] for m in ('global', 'copy', 'drift'))
        advantage = reference-row['error'] >= 1/1024 and row['error'] <= .9*reference
        if advantage != (original[key]['material_advantage'] == 'True'):
            raise AssertionError('Advantage mismatch')
        row.update(reference=reference, advantage=advantage,
                   error_reduction_fraction=1-row['error']/reference if reference else None,
                   required_error=min(1/64, row['activity']/2))
    required = [(d, 256) for d in range(21, 25)]+[(24, 64), (24, 1024)]
    candidate = all(rows[(d, k, 'T', 'scale2')]['informative']
                    and rows[(d, k, 'T', 'scale2')]['advantage'] for d, k in required)
    if candidate != read(run/'summary.json')['finite_effective_closure_candidate']:
        raise AssertionError('Conjunction mismatch')
    x, _ = profile(sources[19], 'full', 256)
    y, w = profile(sources[20], 'T', 256)
    mx, my = weighted(x, w), weighted(y, w)
    var = weighted([(a-mx)**2 for a in x], w)
    cov = weighted([(a-mx)*(b-my) for a, b in zip(x, y)], w)
    slope = max(-2., min(2., cov/var)) if var else 0.
    intercept = my-slope*mx
    for key, value in dict(a=intercept, b=slope, variance=var, covariance=cov).items():
        if abs(value-forecast['coefficients'][key]) > 2e-10:
            raise AssertionError('Fit mismatch')
    content_checks = []
    for d in range(20, 25):
        parent, child = sources[d-1], sources[d]
        n = parent['spec']['observable']
        okay = (parent['content_sha256']['full'] == child['content_sha256']['prefix']
                == child['content_sha256']['copy']
                and child['literals'] == {str(n): 0, str(2*n+1): 0, str(2*n+2): 1})
        if not okay:
            raise AssertionError('Content certificate mismatch')
        content_checks.append(dict(parent=d-1, child=d, compatible=okay))
    primary = [rows[(d, 256, 'T', 'scale2')] for d in range(21, 25)]
    tail = [r for r in rows.values() if r['support'] == 'T']
    return dict(manifest_sha256=expected_manifest, artifacts_verified=len(actual),
                scores_recomputed=len(rows), max_arithmetic_delta=largest_delta,
                candidate=candidate, coefficients=forecast['coefficients'],
                tail_informative=sum(r['informative'] for r in tail), tail_total=len(tail),
                scale2_tail_advantage=sum(r['advantage'] for r in tail if r['model'] == 'scale2'),
                scale2_tail_total=sum(r['model'] == 'scale2' for r in tail),
                primary=primary, content_checks=content_checks,
                source_payloads_reread=0,
                scope='different readout arithmetic, same author; not an independent human audit')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run, output = args.run_dir.resolve(), args.output.resolve()
    if run == output or run in output.parents or output.exists():
        p.error('Output must be new and outside the immutable production run')
    result = check(run, args.manifest_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, sort_keys=True, indent=2))
    print('Verification SHA-256:', sha(output))


if __name__ == '__main__':
    main()
