"""B6g synthetic capability bank and separate independent verification."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sys
import time

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

from v2.predictive_growth import transformed_order_cases as cases
from v2.predictive_growth import transformed_order_verify as oracle
from v2.predictive_growth.runtime import Budget, atomic, canonical, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
AUTH = ROOT.parent/'msgs/20261017T2103_iban_to-ariadna_b6g-implementation-go.md'
PLAN = ROOT.parent/'docs/HSI_v2_B6g_Transformed_Order_Implementation_Plan_v0.1.md'
CODE = ('hsi_v2_b_transformed_order.py', 'tests/test_transformed_order.py', *(
    'v2/predictive_growth/'+name+'.py' for name in ('transformed_order', 'transformed_order_cases',
    'transformed_order_verify', 'interval_provenance', 'ordered_provenance', 'operation_state_graph',
    'operation_state', 'finite_memory', 'dependency_grammar', 'lineage_reorganisation',
    'interval_provenance_oracle', 'ordered_provenance_oracle', 'runtime')))


def identity():
    return dict(schema='hsi-b6g-synthetic-execution-v1', diagnostics_revision=2, synthetic_only=True,
        tasks=[dict(kind=k, seed=s, key=k+'-s'+str(s)) for k in cases.KINDS for s in (1, 2)],
        code={name: sha(ROOT/name) for name in CODE}, authorization_sha256=sha(AUTH), plan_sha256=sha(PLAN),
        python=sys.version, platform=platform.platform(), snapshot_payload_reads=0,
        limits=dict(active_seconds=3600, sampled_rss_bytes=2 << 30, workers=1, query_states=1_000_000),
        hsi_source_adapter_implemented=False, hsi_source_execution_authorized=False)


def checked(run, name, expected, limit=64 << 20):
    path = (run/name).resolve()
    if run.resolve() not in path.parents or not path.is_file() or path.stat().st_size > limit or sha(path) != expected:
        raise ValueError('B6g member path/size/identity differs: '+name)
    return path


def capability(case):
    groups = {}
    original = {}
    for name, rows in case['scores'].items():
        for r in rows:
            if r['replica'] == 0 and r['domain'] == 'all':
                for channel in ('C', 'K'):
                    original[name, r['scale'], channel, r['track']] = r[channel]
            if r['replica']:
                for channel in ('C', 'K'):
                    if r[channel] is not None:
                        groups.setdefault((name, r['scale'], r['track'], r['domain'], channel), []).append(r[channel])
    deltas = [abs(value-original.get((model, scale, channel, 1), value))
              for (model, scale, channel, track), value in original.items() if track == 0 and value is not None
              and original.get((model, scale, channel, 1)) is not None]
    diagnostic_rows = [r for d in case['diagnostics'].values() for r in d['rows']]
    unknown_rows = [r for r in diagnostic_rows if r['track'] == 1 and r['domain'] == 'U' and r['observed'] is not None]
    contaminated = [r for r in diagnostic_rows if r['unknown_edges']]
    return dict(kind=case['kind'], seed=case['seed'], pieces=len(case['pieces']),
        components=len(case['bundle']['components']), distinct_maps=case['bundle']['distinct_maps'],
        mobile_pieces=case['bundle']['mobile_pieces'],
        max_distinct_scores=max((len({round(v, 11) for v in values}) for values in groups.values()), default=0),
        max_identity_track_difference=max(deltas, default=0.),
        unknown_scored_rows=len(unknown_rows),
        unknown_rows_all_limited=bool(unknown_rows) and all(r['limited'] and r['status'] == 'unresolved-provenance'
                                                         for r in contaminated),
        immobile=case['bundle']['distinct_maps'] == 1,
        flat=all(max(values)-min(values) <= 1e-12 for values in groups.values()),
        descriptive_only=True, source_adapter_ready=False)


def activity(rows):
    changed = [r for r in rows if r['kind'] == 'changed-order']
    immobile = [r for r in rows if r['kind'] in ('immobile', 'literal-alias', 'overlapping-parents')]
    flat = [r for r in rows if r['kind'] == 'flat']
    unknown = [r for r in rows if r['kind'] == 'unknown']
    return bool(changed and immobile and flat and unknown
                and all(r['distinct_maps'] >= 16 and r['max_distinct_scores'] >= 2
                        and r['max_identity_track_difference'] > 1e-6 for r in changed)
                and all(r['immobile'] for r in immobile) and all(r['flat'] for r in flat)
                and all(r['unknown_scored_rows'] > 0 and r['unknown_rows_all_limited'] for r in unknown))


def show(clock, done, total, key, started):
    rss = clock.sample()
    seconds = time.monotonic()-started
    eta = f'~{seconds*(total-done)/done:.0f}s tentative' if done else 'unavailable: first case pending'
    event = dict(phase='synthetic ancestry / coupled order', completed=done, total=total,
        key=key, active_seconds=clock.elapsed, sampled_rss_bytes=rss,
        sampled_peak_rss_bytes=clock.peak, workers_active=int(done < total), eta=eta)
    print(f'[synthetic ancestry / coupled order] {done}/{total} | {key} | '
          f'{clock.elapsed/60:.1f} active min | ETA {eta} | '
          f'RAM {rss/2**20:.0f} MiB (peak {clock.peak/2**20:.0f}) | workers {int(done < total)}', flush=True)
    atomic(clock.run/'runtime/progress.json', event)
    with (clock.run/'runtime/events.jsonl').open('ab') as stream:
        stream.write(canonical(event))


def synthetic(args):
    run, current = args.run_dir.resolve(), identity()
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').is_file():
        raise ValueError('Use a clean directory or an identified B6g run; preserve existing files')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != current:
            raise ValueError('B6g code/plan identity changed; preserve this run and use a new directory')
        if not (run/'identity.json').exists():
            atomic(run/'identity.json', current)
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'))
            print('[complete] All canonical members unchanged; run verify separately.', flush=True)
            return
        old = read(run/'runtime/clock.json')['active_seconds'] if (run/'runtime/clock.json').exists() else 0.
        clock = Budget(run, previous=old, seconds=3600, rss_limit=2 << 30)
        started = time.monotonic()
        print(f'[start] B6g synthetic ONLY; {len(current["tasks"])} cases; one worker; 2 GiB sampled RSS\n'
              f'Output: {run}\nResume: {command("synthetic", run)}\n'
              'Completed case checkpoints resume; interrupted case restarts. No HSI reads.', flush=True)
        records, matrix = {}, []
        try:
            for number, task in enumerate(current['tasks']):
                show(clock, number, len(current['tasks']), task['key'], started)
                folder = run/task['key']
                cp = folder/'checkpoint.json'
                if cp.exists():
                    checkpoint = read(cp)
                    if checkpoint['identity_sha256'] != digest(current) or checkpoint['task'] != task:
                        raise ValueError('B6g case checkpoint identity differs')
                    for name, expected in checkpoint['artifacts'].items():
                        checked(folder, name, expected)
                    print(f'[resume] {task["key"]}: verified checkpoint, no recomputation', flush=True)
                else:
                    payload, result = cases.build(task['kind'], task['seed'])
                    atomic(folder/'arena.json', payload)
                    atomic(folder/'result.json', result)
                    checkpoint = dict(identity_sha256=digest(current), task=task,
                        artifacts={name: sha(folder/name) for name in ('arena.json', 'result.json')})
                    atomic(cp, checkpoint)
                result = read(folder/'result.json')
                matrix.append(capability(result))
                for name in ('arena.json', 'result.json', 'checkpoint.json'):
                    records[f'{task["key"]}/{name}'] = sha(folder/name)
                atomic(run/'runtime/clock.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
            outcome = 'synthetic-transformed-order-capabilities-measured'
            atomic(run/'capability_matrix.json', dict(rows=matrix, activity_passed=activity(matrix),
                source_adapter_ready=False, blocker='source-specific event binding, family weights and paired counterpart ledger pending'))
            records['capability_matrix.json'] = sha(run/'capability_matrix.json')
            records['identity.json'] = sha(run/'identity.json')
            show(clock, len(matrix), len(matrix), 'complete', started)
            atomic(run/'runtime/progress.json', dict(status='completed', completed=len(matrix), total=len(matrix),
                   active_seconds=clock.elapsed, workers_active=0, sampled_peak_rss_bytes=clock.peak))
            atomic(run/'manifest.json', dict(schema='hsi-b6g-synthetic-manifest-v1', outcome=outcome,
                identity_sha256=sha(run/'identity.json'), artifacts=records,
                active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
                completed_utc=datetime.now(timezone.utc).isoformat(), command_argv=[sys.executable, *sys.argv],
                activity_passed=activity(matrix), inventory_scope='canonical files; runtime telemetry excluded'))
            print(f'Outcome: {outcome}\nManifest SHA-256: {sha(run/"manifest.json")}\n'
                  f'Activity passed: {activity(matrix)}. Verify separately. No HSI source stage is implemented.', flush=True)
            print('Next PowerShell command: '+command('verify', run, sha(run/'manifest.json')), flush=True)
        finally:
            atomic(run/'runtime/clock.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))


def inventory(run, expected):
    if not expected or sha(run/'manifest.json') != expected.upper():
        raise ValueError('B6g manifest identity differs')
    value = read(run/'manifest.json')
    if value['schema'] != 'hsi-b6g-synthetic-manifest-v1':
        raise ValueError('Not a B6g synthetic run')
    for name, digest_ in value['artifacts'].items():
        checked(run, name, digest_)
    if value['identity_sha256'] != sha(run/'identity.json'):
        raise ValueError('B6g identity file differs')
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*')
              if p.is_file() and p.relative_to(run).parts[0] != 'runtime' and p != run/'manifest.json'}
    if actual != set(value['artifacts']):
        raise ValueError('B6g canonical inventory differs')
    return value


def verify(args):
    run = args.run_dir.resolve()
    report = (args.report or run.with_name(run.name+'_review.json')).resolve()
    if report == run or run in report.parents:
        raise ValueError('Write the independent report outside the immutable run')
    manifest = inventory(run, args.manifest_sha256)
    current = read(run/'identity.json')
    if current != identity():
        raise ValueError('B6g current code/plan differs from the synthetic execution identity')
    results, matrix = [], []
    started = time.monotonic()
    clock = Budget(run, seconds=3600, rss_limit=2 << 30)
    for i, task in enumerate(current['tasks'], 1):
        clock.sample()
        folder = run/task['key']
        result = read(folder/'result.json')
        results.append(oracle.verify((folder/'arena.json').read_bytes(), result))
        matrix.append(capability(result))
        rss = clock.sample()
        elapsed = time.monotonic()-started
        eta = elapsed*(len(current['tasks'])-i)/i
        print(f'[independent literal ancestry / probabilities] {i}/{len(current["tasks"])} | '
              f'{task["key"]} | {elapsed/60:.1f} active min | ETA ~{eta:.0f}s tentative | '
              f'RAM {rss/2**20:.0f} MiB (peak {clock.peak/2**20:.0f}) | workers 1', flush=True)
    expected_matrix = dict(rows=matrix, activity_passed=activity(matrix), source_adapter_ready=False,
        blocker='source-specific event binding, family weights and paired counterpart ledger pending')
    oracle.equal(expected_matrix, read(run/'capability_matrix.json'))
    if activity(matrix) != manifest['activity_passed']:
        raise ValueError('B6g activity summary differs')
    atomic(report, dict(status='verified', manifest_sha256=sha(run/'manifest.json'), cases=results,
        score_rows=sum(r['score_rows'] for r in results), activity_passed=activity(matrix),
        verifier_code={name: sha(ROOT/name) for name in CODE if 'verify' in name or 'oracle' in name},
        completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
        hsi_source_stage_implemented=False, next_stage_automatic=False))
    print(f'Independent review: verified; {len(results)} cases; {sum(r["score_rows"] for r in results)} score rows\n'
          f'Report: {report}\nSTOP: read the capability matrix; no HSI stage follows.', flush=True)


def command(stage, run, manifest=None):
    values = [sys.executable, Path(__file__).resolve(), '--stage', stage, '--run-dir', run]
    if manifest:
        values.extend(('--manifest-sha256', manifest))
    values.append('--execute')
    return '& '+' '.join('"'+str(v).replace('`', '``').replace('"', '`"').replace('$', '`$')+'"' for v in values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('synthetic', 'verify'), required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--manifest-sha256')
    p.add_argument('--report', type=Path)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not args.execute:
        p.error('--execute is required; no implicit execution')
    if args.stage == 'verify' and not args.manifest_sha256:
        p.error('verification requires --manifest-sha256')
    try:
        return verify(args) if args.stage == 'verify' else synthetic(args)
    except Exception as exc:
        print(f'[stopped] {type(exc).__name__}: {exc}\nKeep {args.run_dir}; do not erase checkpoints or expand limits.', flush=True)
        raise


if __name__ == '__main__':
    main()
