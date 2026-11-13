"""Package B1: bounded synthetic capability tests, with no HSI input option."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
import time

from v2.predictive_growth.operation_state_bench import (
    cases, collision_witnesses, configuration, run_case, summarize,
)
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent / 'docs/HSI_v2_B_Operation_State_Package_B1_Spec_v0.1.md'
CODE = [Path(__file__), *(REPO / 'v2/predictive_growth' / name for name in
        ('operation_state.py', 'operation_state_bench.py', 'organisation_oracle.py', 'runtime.py'))]


def resume_checkpoint(run, path, identity):
    checkpoint = read(path)
    if (checkpoint['identity_sha256'] != digest(identity)
            or checkpoint['payload_sha256'] != digest(checkpoint['payload'])):
        raise ValueError('Case checkpoint identity/content changed')
    for name, expected in checkpoint['artifacts'].items():
        target = (run / name).resolve()
        if run.resolve() not in target.parents or sha(target) != expected:
            raise ValueError('State checkpoint path/content changed')
    return checkpoint['payload']


def execute(run):
    identity = dict(configuration=configuration(), specification_sha256=sha(SPEC),
                    code={p.name: sha(p) for p in CODE})
    run = Path(run).resolve()
    command = subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()),
                                     '--run-dir', str(run), '--execute'])
    work = cases()
    total_rows = len(work) * len(identity['configuration']['models']) * len(identity['configuration']['budgets'])
    print(f'[start] Package B1: D/J/L operation states; synthetic ONLY; {len(work)} cases / {total_rows} budget rows', flush=True)
    print(f'Output: {run}\nResume: {command}', flush=True)
    print('One worker; 2 GiB sampled RSS ceiling. Completed cases resume; interrupted case restarts.', flush=True)
    with lock(run):
        if (run / 'manifest.json').exists():
            manifest = check_manifest(run)
            if manifest['identity_sha256'] != digest(identity):
                raise ValueError('Completed run has another code/configuration identity')
            print('[completed] Existing synthetic run verified; no work repeated', flush=True)
            return
        if (run / 'identity.json').exists():
            if read(run / 'identity.json') != identity:
                raise ValueError('Interrupted run has another code/configuration identity')
        elif run.exists() and any(run.iterdir()):
            raise ValueError('Nonempty directory without run identity; preserve it')
        run.mkdir(parents=True, exist_ok=True)
        atomic(run / 'identity.json', identity)
        budget = Budget(run, seconds=1800, rss_limit=2 * 2**30)
        started = phase = time.monotonic()
        results, reused = [], 0
        try:
            witnesses = collision_witnesses()
            atomic(run / 'witnesses.json', witnesses)
            budget.show('synthetic cases', 0, len(work), 1, phase, True)
            for case in work:
                path = run / 'checkpoints' / (case['name'] + '.json')
                if path.exists():
                    result = resume_checkpoint(run, path, identity)
                    if result['case'] != case:
                        raise ValueError('Foreign case checkpoint')
                    reused += 1
                else:
                    result, blobs = run_case(case)
                    artifacts = {}
                    for model, payload in blobs.items():
                        name = f'states/{case["name"]}-{model}.bin'
                        atomic(run / name, payload)
                        artifacts[name] = sha(run / name)
                    atomic(path, dict(identity_sha256=digest(identity), payload=result,
                                      payload_sha256=digest(result), artifacts=artifacts))
                results.append(result)
                budget.show('synthetic cases', len(results), len(work),
                            int(len(results) != len(work)), phase, len(results) == len(work))
            result = summarize(results, witnesses)
            atomic(run / 'capabilities.json', results)
            atomic(run / 'summary.json', result)
            report = '\n'.join((
                '# Package B1: synthetic operation-state capabilities', '',
                'Outcome: ' + result['outcome'],
                f'Cases: {len(results)}; budget rows: {result["rows"]}; resumed cases: {reused}.', '',
                'All claimed exact updates were compared with a direct synthetic oracle.',
                'Unresolved and over-budget cases remain visible; they are not prediction successes.',
                'D and J collision witnesses disprove closure on the displayed grammar domain.',
                'Run counts do not identify arbitrary mixed-run slices, even with full structural depth.',
                'The retained frontier is count-exact when resolved, not an exact bit-string encoding.',
                'No HSI payload, symbolic B source, target count, future transport plan or manuscript was accessed.',
                'This is an instrument/capability bench, not the B23/B24 budget-matched prediction experiment.',
                'Budget ceilings match; actual sizes differ. No model-winner classification.', ''))
            atomic(run / 'report.md', report.encode('ascii'))
            progress = read(run / 'progress.json')
            atomic(run / 'progress.json', dict(progress, status='completed'))
            atomic(run / 'manifest.json', dict(
                schema_version=1, status='completed', stage='synthetic-operation-state-bench',
                identity_sha256=digest(identity), created_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), argv=sys.argv, elapsed_seconds=time.monotonic() - started,
                sampled_peak_rss_bytes=budget.peak, resumed_cases=reused,
                artifacts={p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*')) if p.is_file()}))
            print(f'Outcome: {result["outcome"]}\nManifest SHA-256: {sha(run / "manifest.json")}', flush=True)
            print('No HSI execution follows automatically. Read the capability matrix before specifying the source adapter.', flush=True)
        except BaseException as exc:
            atomic(run / 'progress.json', dict(status='stopped', completed=len(results),
                                              total=len(work), error=repr(exc)))
            print(f'[stopped] Preserve {run}. Resolve the cause, then use the resume command above.', flush=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('Synthetic-only dry run: --execute required. No HSI inputs accepted.')
        return 0
    if not __debug__:
        raise RuntimeError('Do not disable assertion checks with Python -O')
    execute(args.run_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
