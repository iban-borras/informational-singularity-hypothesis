"""B6h small synthetic bank: run, then separate independent verification. No HSI stage."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

from v2.predictive_growth.ancestral_module_cases import registry
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/ancestral_module_action'
AUTH = ROOT.parent/'msgs/20261018T2144_iban_to-ariadna_b6h-synthetic-go.md'
PLAN = ROOT.parent/'docs/HSI_v2_B6h_Ancestral_Module_Action_Analytical_Note_v0.1.md'
CODE = ('hsi_v2_b_ancestral_module_action.py', 'tests/test_ancestral_module_action.py',
        *('v2/predictive_growth/'+name+'.py' for name in ('ancestral_module_action', 'ancestral_module_oracle',
        'ancestral_module_cases', 'interval_provenance', 'ordered_provenance', 'operation_state_graph',
        'operation_state', 'interval_provenance_oracle', 'ordered_provenance_oracle', 'runtime')))
LIMITS = dict(sampled_rss_bytes=512 << 20, active_seconds=180, literal_chars=32768, workers=1)


def active_time():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


class Clock(Budget):
    def __init__(self, folder, previous):
        super().__init__(folder, previous=previous, seconds=180, rss_limit=512 << 20)
        self.active_start, self.next_sample = active_time(), 0.
    @property
    def elapsed(self):
        return self.previous+active_time()-self.active_start
    def guard(self):
        now = time.monotonic()
        if now >= self.next_sample:
            self.sample()
            atomic(self.run/'clock.json', dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
            self.next_sample = now+.25


def identity():
    return dict(schema='hsi-b6h-synthetic-v1', cases=registry(), limits=LIMITS,
                code={name: sha(ROOT/name) for name in CODE}, authorization_sha256=sha(AUTH),
                analytical_note_sha256=sha(PLAN), python=sys.version, platform=platform.platform(),
                HSI_source_state_reads=0, snapshot_payload_reads=0, synthetic_only=True)


def progress(clock, label, done, total, force=False):
    clock.guard()
    clock.show(label, done, total, 1 if done < total else 0, clock.started, force)


def run_bank(run):
    from v2.predictive_growth import ancestral_module_action as core
    value = identity()
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').is_file():
        raise ValueError('B6h nonempty directory has no identified checkpoint; preserve and choose a new directory')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'manifest.json').exists():
            check_manifest(run)
            if read(run/'identity.json') != value:
                raise ValueError('B6h completed code/input identity differs; preserve and use a new run')
            print(f'Already completed: {run}\nManifest SHA-256: {sha(run/"manifest.json")}')
            return 0
        if (run/'identity.json').exists() and read(run/'identity.json') != value:
            raise ValueError('B6h checkpoint identity changed; preserve and use a fresh directory')
        atomic(run/'identity.json', value)
        runtime = run/'runtime'
        runtime.mkdir(exist_ok=True)
        previous = read(runtime/'clock.json')['active_seconds'] if (runtime/'clock.json').exists() else 0.
        clock = Clock(runtime, previous)
        print(f'[start] B6h / synthetic ONLY; {len(value["cases"])} cases; one worker\nOutput: {run}\n'
              'Limits: 512 MiB sampled RAM; 3 active minutes shared by run + verification.\n'
              'Completed cases resume; interrupted case restarts. No HSI input options.', flush=True)
        summaries, completed = [], 0
        for case in value['cases']:
            folder = run/case['name']
            checkpoint = folder/'checkpoint.json'
            if checkpoint.exists():
                old = read(checkpoint)
                if (set(old) != {'identity_sha256', 'artifacts'}
                        or set(old['artifacts']) != {'case.json', 'records.json', 'summary.json'}
                        or old['identity_sha256'] != digest(value) or read(folder/'case.json') != case):
                    raise ValueError('B6h case checkpoint binding differs')
                for name, h in old['artifacts'].items():
                    if name not in ('case.json', 'records.json', 'summary.json') or sha(folder/name) != h:
                        raise ValueError('B6h case checkpoint member differs')
                summaries.append(read(folder/'summary.json'))
                completed += 1
                continue
            folder.mkdir(exist_ok=True)
            records = []
            permutations = core.assignments(case)
            for i, assignment in enumerate(permutations):
                records.append(core.record(case, assignment, clock.guard))
                progress(clock, case['name']+' assignments', i+1, len(permutations))
            summary = core.summarize(case, records)
            atomic(folder/'case.json', case)
            atomic(folder/'records.json', records)
            atomic(folder/'summary.json', summary)
            atomic(checkpoint, dict(identity_sha256=digest(value),
                artifacts={name: sha(folder/name) for name in ('case.json', 'records.json', 'summary.json')}))
            summaries.append(summary)
            completed += 1
            progress(clock, 'case checkpoints', completed, len(value['cases']), True)
        matrix = dict(cases=summaries, shifted_grid=core.shifted_grid_witness(),
                      activity_passed=next(s['status'] for s in summaries if s['name'] == 'witness') == 'active',
                      synthetic_only=True, independent_status='pending-separate-verification')
        atomic(run/'capability_matrix.json', matrix)
        clock.sample()
        atomic(runtime/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        atomic(runtime/'progress.json', dict(status='completed', completed=completed, total=completed, workers=0,
                                           active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        atomic(run/'summary.json', dict(outcome='synthetic-ancestral-module-capabilities-measured',
            cases=completed, assignments=sum(s['declared_assignments'] for s in summaries),
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
            HSI_source_state_reads=0, snapshot_payload_reads=0))
        if identity() != value:
            raise ValueError('B6h code/input identity changed while running')
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in run.rglob('*') if p.is_file()}
        atomic(run/'manifest.json', dict(schema='hsi-b6h-synthetic-manifest-v1', identity_sha256=digest(value),
            artifacts=artifacts, outcome='synthetic-ancestral-module-capabilities-measured',
            command=sys.argv, created_utc=datetime.now(timezone.utc).isoformat(), synthetic_only=True))
    h = sha(run/'manifest.json')
    print(f'Outcome: synthetic-ancestral-module-capabilities-measured\nManifest SHA-256: {h}\n'
          'STOP: verify separately; no HSI stage exists.', flush=True)
    print(f'Next PowerShell command: & "{sys.executable}" "{Path(__file__).resolve()}" --stage verify '
          f'--run-dir "{run}" --manifest-sha256 {h} --execute', flush=True)
    return 0


def verify_bank(run, expected):
    from v2.predictive_growth import ancestral_module_oracle as oracle
    if not expected or sha(run/'manifest.json') != expected:
        raise ValueError('B6h explicit synthetic manifest differs')
    manifest = check_manifest(run)
    value = read(run/'identity.json')
    if value != identity() or manifest['identity_sha256'] != digest(value):
        raise ValueError('B6h independent code/input binding differs')
    work, report = run.with_name(run.name+'_verification'), run.with_name(run.name+'_review.json')
    work.mkdir(exist_ok=True)
    with lock(work):
        previous = read(work/'clock.json')['active_seconds'] if (work/'clock.json').exists() else read(run/'summary.json')['active_seconds']
        clock = Clock(work, previous)
        cases, records, checked = registry(), {}, []
        for i, case in enumerate(cases):
            folder = run/case['name']
            if read(folder/'case.json') != case:
                raise ValueError('B6h fixed case changed')
            rows = read(folder/'records.json')
            summary = read(folder/'summary.json')
            checked.append(oracle.verify_case(case, rows, summary, clock.guard))
            records[case['name']] = rows
            progress(clock, 'independent literal P/H + ancestry', i+1, len(cases), True)
        matrix = read(run/'capability_matrix.json')
        if (matrix['cases'] != [read(run/c['name']/'summary.json') for c in cases]
                or matrix['shifted_grid'] != oracle.shifted_grid_witness() or not matrix['activity_passed']):
            raise ValueError('B6h matrix/grid replay differs')
        tamper = oracle.tamper_checks(cases, records, clock.guard)
        clock.sample()
        if identity() != value:
            raise ValueError('B6h verification code/input identity changed while running')
        result = dict(status='verified', manifest_sha256=expected, code=value['code'], cases=checked,
            assignments=sum(c['assignments'] for c in checked), verified_views=sum(c['views'] for c in checked),
            source_assignment_compositions=sum(c['group_compositions'] for c in checked),
            tamper_checks=tamper, shifted_grid=matrix['shifted_grid'], synthetic_only=True,
            HSI_source_state_reads=0, snapshot_payload_reads=0)
        if report.exists() and read(report) != result:
            raise ValueError('B6h existing review differs')
        if not report.exists():
            atomic(report, result)
        atomic(work/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        atomic(work/'progress.json', dict(status='completed', workers=0, active_seconds=clock.elapsed,
                                        peak_rss_bytes=clock.peak))
    print(f'Independent review: verified; {len(checked)} cases; {result["assignments"]} assignments; '
          f'{len(tamper)} tamper checks\nReport: {report}\nSTOP: no HSI stage starts automatically.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('run', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: synthetic ONLY; no input files read. Add --execute to run.')
        return 0
    run = args.run_dir.resolve()
    if OUTPUTS.resolve() not in run.parents:
        raise ValueError('B6h outputs must be below the dedicated project results directory')
    try:
        return run_bank(run) if args.stage == 'run' else verify_bank(run, args.manifest_sha256)
    except BaseException as error:
        print(f'[stopped] {error}\nPreserve {run}; no HSI is authorized. Resolve the cause before resuming.',
              file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
