"""B6 synthetic ONLY: bounded grammar, causal prediction and movable references."""
import argparse
import csv
from datetime import datetime, timezone
import io
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

from v2.predictive_growth import dependency_grammar_bench as bench
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B6_QA_Synthetic_Adaptation_v0.2.md'
AUTH = REPO.parent/'msgs/20261008T1457_iban_to-ariadna-grace-sofia_b6-qa-synthetic-authorized.md'
CODE = [Path(__file__), *[REPO/'v2/predictive_growth'/name for name in (
    'dependency_grammar.py', 'dependency_grammar_oracle.py', 'dependency_grammar_bench.py', 'runtime.py')],
    REPO/'tests/test_dependency_grammar.py']
RSS_LIMIT, SECONDS, OUTPUT_LIMIT = 20*2**30, 24*3600, 1 << 30


def active_seconds():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


class SyntheticBudget(Budget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = active_seconds()

    @property
    def elapsed(self):
        return self.previous+active_seconds()-self.started

    def show(self, phase, done, total, active, phase_start, force=False):
        rss, now = self.sample(), time.monotonic()
        if not force and now-self.last < 15:
            return
        self.last = now
        seconds = max(0., now-phase_start)
        rate = done/seconds if seconds else 0.
        eta = 0. if done == total else None
        reason = 'heterogeneous token lengths and grammar sizes'
        print(f'[{phase}] {done}/{total} cases | {self.elapsed/60:.1f} active min | '
              f'{rate:.3f} cases/s | ETA {"0s" if eta == 0 else "unavailable: "+reason} | '
              f'RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(status='running', phase=phase, completed=done, total=total,
                     active_seconds=self.elapsed, phase_seconds=seconds, eta_seconds=eta,
                     eta_reason=None if eta == 0 else reason, cases_per_second=rate,
                     rss_bytes=rss, sampled_peak_rss_bytes=self.peak, workers_active=active)
        with (self.run/'events.jsonl').open('ab') as out:
            out.write(canonical(event))
        atomic(self.run/'progress.json', event)


def checkpoint(path, identity, case):
    if not path.exists():
        return None
    row = read(path)
    if (row.get('identity_sha256') != identity or row.get('case') != case
            or row.get('payload_sha256') != digest(row.get('payload'))):
        raise ValueError(f'Changed/corrupt checkpoint: {path}; keep it and inspect')
    return row


def worker(task):
    path = Path(task['path'])
    old = checkpoint(path, task['identity'], task['case'])
    if old is not None:
        return old
    clock = SyntheticBudget(path.parent, seconds=task['seconds'], rss_limit=RSS_LIMIT)
    payload = bench.execute_case(task['case'], clock.sample, ablation=True)
    comparison = None
    if task.get('baseline'):
        baseline = Path(task['baseline']['path'])
        if sha(baseline) != task['baseline']['sha256']:
            raise ValueError('Legacy checkpoint changed during reconciliation')
        comparison = bench.compare_legacy(payload, read(baseline)['payload'])
    clock.sample()
    row = dict(case=task['case'], identity_sha256=task['identity'], payload=payload,
               payload_sha256=digest(payload), active_seconds=clock.elapsed,
               sampled_peak_rss_bytes=clock.peak, legacy_comparison=comparison)
    atomic(path, row)
    return row


def identity(baseline_sha256=None):
    return dict(schema_version=2, stage='synthetic', design_sha256=sha(SPEC),
                authorization_sha256=sha(AUTH),
                code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
                cases=bench.registry(), python=sys.version, numpy=np.__version__, numba=numba.__version__,
                active_seconds_ceiling=SECONDS, aggregate_rss_ceiling_bytes=RSS_LIMIT,
                output_ceiling_bytes=OUTPUT_LIMIT, hsi_input_interface=False,
                predictors=['M0', 'M1', 'MG', 'QA'], legacy_manifest_sha256=baseline_sha256)


def matrix_csv(payloads):
    stream = io.StringIO(newline='')
    fields = ['family', 'seed', 'length', 'resources', 'budget_bytes', 'q', 'retained_bytes',
              'contexts', 'rules', 'runtime_table_bytes', 'n', 'loss_M0', 'loss_M1', 'loss_MG',
              'gain', 'movable', 'distinct_arrangements', 'reference_gain_min',
              'reference_gain_median', 'reference_gain_max', 'literal_max_error']
    fields += ['loss_QA', 'smoothing_gain', 'context_gain']
    fields += [f'reference_{name}_{suffix}' for name in ('smoothing_gain', 'context_gain')
               for suffix in ('min', 'median', 'max')]
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    for payload in payloads:
        for row in payload['rows']:
            values = dict(payload['case'], **{k: row[k] for k in fields if k in row})
            original = row['original']
            values.update(n=original['n'], gain=original['gain'])
            values.update(zip(('loss_M0', 'loss_M1', 'loss_MG'), original['losses'] or [None]*3))
            values.update(loss_QA=original['losses'][3] if original['losses'] else None,
                          smoothing_gain=original['smoothing_gain'], context_gain=original['context_gain'])
            writer.writerow(values)
    return stream.getvalue().encode('utf-8')


def execute(run, workers, baseline=None, baseline_sha256=None):
    if baseline is not None:
        baseline = Path(baseline).resolve()
        if baseline == run or baseline in run.parents or run in baseline.parents:
            raise ValueError('Use separate, non-nested baseline and new run directories')
        if not baseline_sha256 or sha(baseline/'manifest.json') != baseline_sha256:
            raise ValueError('Legacy baseline manifest differs')
        manifest = check_manifest(baseline)
        source = read(baseline/'identity.json')
        if manifest.get('stage') != 'synthetic' or source.get('stage') != 'synthetic':
            raise ValueError('Legacy baseline must be a synthetic run')
        if source['cases'] != bench.registry():
            raise ValueError('Legacy baseline case registry differs')
        if source.get('predictors', ['M0', 'M1', 'MG']) != ['M0', 'M1', 'MG']:
            raise ValueError('Legacy baseline must contain the original three predictors')
    elif baseline_sha256 is not None:
        raise ValueError('A legacy digest requires its baseline run')
    frozen = identity(baseline_sha256)
    token = digest(frozen)
    if (run/'manifest.json').exists():
        check_manifest(run)
        if read(run/'identity.json') != frozen:
            raise ValueError('Completed identity changed; use a new directory')
        print(f'[verified complete] No cases repeated\nManifest SHA-256: {sha(run/"manifest.json")}')
        return
    if (run/'identity.json').exists() and read(run/'identity.json') != frozen:
        raise ValueError('Identity changed; preserve old run and use a new directory')
    atomic(run/'identity.json', frozen)
    progress = read(run/'progress.json') if (run/'progress.json').exists() else {}
    previous = progress.get('active_seconds', 0.)
    if not isinstance(previous, (int, float)) or not 0 <= previous < SECONDS:
        raise ValueError('Cumulative active-time ceiling reached or record malformed')
    clock = SyntheticBudget(run, previous=previous, seconds=SECONDS, rss_limit=RSS_LIMIT)
    tasks = []
    cases = bench.registry()
    for i, case in enumerate(cases):
        path = run/'jobs'/f'{i:03}.json'
        if checkpoint(path, token, case) is None:
            task = dict(path=str(path), case=case, identity=token,
                        seconds=max(1., SECONDS-clock.elapsed))
            if baseline is not None:
                old = baseline/'jobs'/f'{i:03}.json'
                task['baseline'] = dict(path=str(old), sha256=sha(old))
            tasks.append(task)
    print(f'[start] B6 QA synthetic ONLY; {len(cases)} cases / {2*len(cases)} models / 4 predictors; '
          f'workers {workers}; sampled aggregate RAM ceiling 20 GiB', flush=True)
    print(f'Output: {run}\nStructured log: {run/"events.jsonl"}', flush=True)
    print(f'[resume] {len(cases)-len(tasks)}/{len(cases)} verified cases; '
          'interrupted case restarts; completed cases do not repeat.', flush=True)
    arguments = [
        sys.executable, Path(__file__), '--stage', 'synthetic', '--run-dir', run,
        '--workers', workers, '--execute']
    if baseline is not None:
        print('[reconcile] Each completed case will be compared with the frozen synthetic models and original scores.', flush=True)
        arguments += ['--baseline-run', baseline, '--baseline-manifest-sha256', baseline_sha256]
    command = ' '.join("'"+str(x).replace("'", "''")+"'" for x in arguments)
    print('Resume: & '+command, flush=True)
    try:
        schedule(worker, tasks, workers, clock, 'grammar / causal predictions / package references')
        results = [checkpoint(run/'jobs'/f'{i:03}.json', token, case) for i, case in enumerate(cases)]
        payloads = [r['payload'] for r in results]
        summary = bench.capability_matrix(payloads)
        outcome = ('synthetic-dependency-grammar-capabilities-measured' if summary['passed'] else
                   'synthetic-dependency-grammar-capability-not-established')
        summary.update(outcome=outcome, cases=len(cases), models=2*len(cases), hsi_payload_reads=0)
        summary.update(predictors=frozen['predictors'], qa_gaps_are_descriptive=True,
                       legacy_reconciled=baseline is not None)
        if baseline is not None:
            summary['legacy_maximum_per_token_error'] = max(
                r['legacy_comparison']['maximum_per_token_error'] for r in results)
        atomic(run/'summary.json', summary)
        atomic(run/'matrix.csv', matrix_csv(payloads))
        lines = ['# B6 synthetic capability report', '', f'Outcome: {outcome}', '',
                 'All scores are descriptive bits per scored package-boundary token.',
                 'Predictor order: M0, M1, MG, QA; gain = smoothing_gain + context_gain.',
                 'QA gaps have no added acceptance threshold or significance interpretation.',
                 'These fixtures do not calibrate a test for HSI or authorize HSI reads.', '',
                 '| Family | Bytes | q | Value | Rule | Passed |', '| --- | --- | --- | --- | --- | --- |']
        for row in summary['checks']:
            lines.append(f'| {row["family"]} | {row["budget_bytes"]} | {row["q"]} | '
                         f'{row["value"]} | {row["direction"]} {row["threshold"]} | {row["passed"]} |')
        atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
        atomic(run/'environment.json', dict(python=sys.version, platform=platform.platform(),
            numpy=np.__version__, numba=numba.__version__, processor=platform.processor(),
            workers=workers, command=sys.argv))
        atomic(run/'progress.json', dict(status='completed', completed=len(cases), total=len(cases),
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        paths = [p for p in sorted(run.rglob('*')) if p.is_file() and p.name != 'manifest.json']
        if sum(p.stat().st_size for p in paths) > OUTPUT_LIMIT:
            raise RuntimeError('Output ceiling exceeded; do not silently enlarge it')
        atomic(run/'manifest.json', dict(schema_version=1, stage='synthetic', outcome=outcome,
            identity_sha256=token, artifacts={p.relative_to(run).as_posix(): sha(p) for p in paths},
            completed_utc=datetime.now(timezone.utc).isoformat()))
        check_manifest(run)
        print(f'[completed] {len(cases)}/{len(cases)} cases | {clock.elapsed/60:.1f} active min | '
              f'peak sampled RAM {clock.peak/2**20:.0f} MiB', flush=True)
        print(f'Outcome: {outcome}\nManifest SHA-256: {sha(run/"manifest.json")}')
        print('STOP: review the capability matrix; no HSI execution follows automatically.')
    except BaseException as exc:
        atomic(run/'progress.json', dict(status='stopped', reason=repr(exc),
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic',), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--baseline-run', type=Path)
    parser.add_argument('--baseline-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; no HSI input or production stage exists here')
    if (args.baseline_run is None) != (args.baseline_manifest_sha256 is None):
        parser.error('Supply both --baseline-run and --baseline-manifest-sha256, or neither')
    run = args.run_dir.resolve()
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        execute(run, args.workers, args.baseline_run, args.baseline_manifest_sha256)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
