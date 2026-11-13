"""Run the authorized R0 P1/P2 synthetic bank; never load HSI data."""
import argparse
import csv
import io
from pathlib import Path
import platform
import sys
import time

from v2.predictive_growth import bench, fixtures, oracle
from v2.predictive_growth.runtime import (Budget, atomic, check_manifest, digest,
                                         lock, read, schedule, sha)

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
REFERENCES = {
    'docs/HSI_v2_Predictive_Growth_R0_P1_P2_Specification_v0.1_DRAFT.md':
        '1FE3F5C33A241B4E1587FD21CBF058D7030E0E6AE5938E754240404E5FBA3AB9',
    'docs/HSI_v2_Audit_R0_P1_P2_Specification.md':
        'F48F4C3B60C2B2FE119BEFA171B30DD0DB1904763DD1B5120A09DDAF043B7A9C',
    'msgs/20260918T1903_iban_to-ariadna_r0-p1-p2-implementation-authorization.md':
        '1E529F3A1DF5CCEB2B47DD19712B2103E7967DEC3DF401B5370DA79F4737C964',
}


def identity():
    for name, expected in REFERENCES.items():
        if sha(WORKSPACE/name) != expected:
            raise ValueError(f'Authorization/specification mismatch: {name}')
    files = list((ROOT/'v2/predictive_growth').glob('*.py'))
    files += [Path(__file__), ROOT/'hsi_v2_predictive_growth_r0_verify.py',
              ROOT/'tests/test_predictive_growth_r0.py']
    return dict(schema=1, references=REFERENCES, synthetic_only=True,
                code={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)},
                python=platform.python_version(), platform=platform.platform())


def execute(run, workers):
    run = run.resolve()
    allowed = (ROOT/'results/hsi_v2').resolve()
    if allowed not in run.parents:
        raise ValueError('Run must be below the experimental results/hsi_v2 directory')
    ident = identity()
    if (run/'manifest.json').exists():
        check_manifest(run)
        if read(run/'identity.json') != ident:
            raise ValueError('Completed run belongs to another code identity')
        print(f'Already completed and intact: {run}', flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    if (run/'identity.json').exists():
        if read(run/'identity.json') != ident:
            raise ValueError('Resume identity changed; preserve this directory and start a new one')
    else:
        if any(run.iterdir()):
            raise ValueError('Nonempty directory without identity')
        atomic(run/'identity.json', ident)
    previous = read(run/'progress.json').get('elapsed_seconds', 0) if (run/'progress.json').exists() else 0
    budget = Budget(run, previous=previous)
    try:
        build_start = time.perf_counter()
        cases = fixtures.cases()
        build_seconds = time.perf_counter()-build_start
        atomic(run/'config.json', dict(case_ids=[c['case_id'] for c in cases], workers=workers,
                                      maximum_seconds=600, maximum_rss_bytes=512*2**20,
                                      command=sys.argv, identity_sha256=digest(ident)))
        jobs = bench.tasks(run, cases, ident)
        finished = [j for j in jobs if bench.checkpoint(j['folder'], j['binding']) is not None]
        print(f'[start] R0 P1/P2; synthetic ONLY; {len(finished)}/{len(jobs)} verified checkpoints\n'
              f'Output: {run}\nCompleted jobs do not repeat. Budget: 600s total, 512 MiB aggregate, {workers} workers.', flush=True)
        schedule(bench.execute_job, [j for j in jobs if j not in finished], workers, budget, 'synthetic predictions')
        checks = schedule(oracle.verify_job, [j['folder'] for j in jobs], workers, budget, 'independent oracle')
        accepted = oracle.verify_acceptance(run, checks)
        budget.sample()
        checks.sort(key=lambda v: v['case_id'])
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(checks)
        atomic(run/'oracle_checks.csv', stream.getvalue().encode())
        resources = dict(elapsed_seconds=budget.elapsed, peak_aggregate_rss_bytes=budget.peak,
                         fixture_and_recipe_construction_seconds=build_seconds,
                         workers=workers, sampling_interval_seconds=.2,
                         source_profiles={c['case_id']: read(run/c['case_id']/'summary.json')
                                          for c in cases if c['case_id'].startswith('R-')})
        atomic(run/'resources.json', resources)
        atomic(run/'summary.json', accepted)
        lines = ['# R0 P1/P2 synthetic bank', '',
                 f"Outcome: synthetic-r0-bank-verified; {accepted['cases']} cases; {accepted['rows']} rows.",
                 'Exhaustive coordinatewise extrema checks: 661504; zero mismatch tolerated.',
                 'No HSI bits read. No HSI forecast, fractality or emergence established.',
                 'Bounds concern words compatible with cell counts, not all HSI-reachable states.',
                 'The oracle uses different algorithms, but shares authorship and I/O with the executor.',
                 'Per-case recipes and boundaries: case.json; counts: source_summaries.json;',
                 'queries and exact rational values: predictions.csv; classifications/baselines: summary.json.',
                 'Algebraic rows use target_status=not-a-profile; unsupported profiles remain unevaluated.',
                 'Regional interval width is exactly (upper_ones-lower_ones)/(stop-start).',
                 f"Total: {budget.elapsed:.2f}s; sampled aggregate RSS peak {budget.peak/2**20:.1f} MiB."]
        atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
        atomic(run/'progress.json', dict(status='completed', elapsed_seconds=budget.elapsed,
                                        peak_rss_bytes=budget.peak, completed=len(jobs), total=len(jobs)))
        inventory = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
        budget.sample()
        atomic(run/'manifest.json', dict(schema=1, outcome='synthetic-r0-bank-verified',
                                        identity_sha256=digest(ident), artifacts=inventory))
        print(f'[completed] {len(jobs)}/{len(jobs)} cases; oracle verified\n'
              f'Manifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    except BaseException as exc:
        atomic(run/'progress.json', dict(status='stopped', elapsed_seconds=budget.elapsed,
                                        peak_rss_bytes=budget.peak, error=repr(exc)))
        print(f'[stopped] {exc}\nKeep {run}. Resolve the cause before resuming; do not enlarge the budget silently.', flush=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=(1, 2), default=2)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not args.execute:
        p.error('Explicit --execute required')
    with lock(args.run_dir.resolve()):
        execute(args.run_dir, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
