"""B6f synthetic capability bank and separate independent verification; no HSI adapter."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

from v2.predictive_growth import lineage_reorganisation as core
from v2.predictive_growth import lineage_reorganisation_bench as bench
from v2.predictive_growth import lineage_reorganisation_verify as oracle
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
RECORDS = {
    'design': (REPO.parent/'docs/HSI_v2_B6f_Lineage_Reorganisation_Plan_v0.1.md',
               '495E76B3D0362FEF22AA685D0F5EDFAC99DF147109E504BA60CFF751476163CB'),
    'interpretation': (REPO.parent/'docs/HSI_v2_B6f_Zero_Contrast_Interpretation_Addendum_20261014.md',
               '8FB9E30F9CDD44B5CD78575F7E1E02720176C5924636285735B397B8CF33EC03'),
    'design_review': (REPO.parent/'docs/HSI_v2_Review_B6f_Lineage_Reorganisation_Plan.md',
               '969E2EC950A5C6F5C63133B2058004AF0D389725B1488A848D7BDDC3E846FFF9'),
    'authorization': (REPO.parent/'msgs/20261014T1106_iban_to-ariadna_b6f-implementation-synthetic.md',
               '96E6DB6B14813870BE345810E7AB30A751BA481F429690FFC363165E69D43263')}
CODE = [Path(__file__), REPO/'tests/test_lineage_reorganisation.py', *[
    REPO/'v2/predictive_growth'/name for name in ('lineage_reorganisation.py',
    'lineage_reorganisation_bench.py', 'lineage_reorganisation_verify.py',
    'runtime.py', 'finite_memory.py', 'dependency_grammar.py', 'ordered_composition.py', 'operation_state.py')]]
VERIFY_PATCH1_PREDECESSOR = {
    'hsi_v2_b_lineage_reorganisation.py': '2CCF755B41E27C3D9CCFEA7194459A347C1CB2000C8191F7093DB735DFA7B9C5',
    'v2/predictive_growth/lineage_reorganisation_verify.py': 'A52A83C70D63A9A53007940711FE153075A9CC4309864440AF28075C60D0DB81',
    'tests/test_lineage_reorganisation.py': '30BD2CB777CAEE9820F7A8A04C262B8D5F3094069154EC42263BEA8F09F7301D'}


def tasks():
    cases = [dict(key=f'{kind}-seed{seed}', kind=kind, seed=seed)
             for kind in bench.KINDS for seed in range(1, 5)]
    profiles = [dict(key=f'profile-{n}-seed{seed}', kind='profile', n=n, seed=seed)
                for n in bench.PROFILE_SIZES for seed in (1, 2)]
    return cases+profiles


def identity():
    for path, expected in RECORDS.values():
        if sha(path) != expected:
            raise ValueError('B6f design/authority identity differs: '+str(path))
    return dict(schema_version=1, stage='synthetic', synthetic_only=True, hsi_reads=0,
        review_status='design-reviewed; implementation-review-pending',
        records={name: dict(path=str(p.resolve()), sha256=h) for name, (p, h) in RECORDS.items()},
        code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        tasks=tasks(), replicas=127, alphabet=72, context_orders=[1, 2, 3, 4],
        max_workers=4, sampled_rss_ceiling_bytes=20*2**30, active_seconds_ceiling=86400,
        output_ceiling_bytes=20*2**30, python=sys.version, numpy=np.__version__, numba=numba.__version__)


def command(args, stage=None):
    values = [sys.executable, Path(__file__).resolve(), '--stage', stage or args.stage,
              '--run-dir', args.run_dir.resolve()]
    if (stage or args.stage) == 'synthetic':
        values += ['--workers', args.workers]
    return '& '+' '.join('"'+str(v).replace('`', '``').replace('"', '`"').replace('$', '`$')+'"'
                        for v in (*values, '--execute'))


def verification_identity(value):
    current = identity()
    predecessor = dict(current, code={**current['code'], **VERIFY_PATCH1_PREDECESSOR})
    if value != current and value != predecessor:
        raise ValueError('Frozen synthetic/code identity no longer matches')
    return dict(patch='npz-array-loading-20261015', source_identity_sha256=digest(value),
                current_identity_sha256=digest(current), verifier_code=current['code'])


def synthetic(args):
    run = args.run_dir.resolve()
    value = identity()
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Use a new directory or an identified B6f checkpoint run')
    run.mkdir(parents=True, exist_ok=True)
    if (run/'identity.json').exists() and read(run/'identity.json') != value:
        raise ValueError('Run identity changed; preserve it and use a new directory')
    if (run/'manifest.json').exists():
        check_manifest(run)
        summary = read(run/'summary.json')
        print('[verified complete] No checkpoints or immutable files rewritten', flush=True)
    else:
        atomic(run/'identity.json', value)
        previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
        clock = Budget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
        print(f'[start] B6f synthetic ONLY; 48 capability cases + 6 size profiles\nOutput: {run}\n'
              f'Limits: {args.workers} workers, 20 GiB sampled aggregate RSS, 24 active h, 20 GiB outputs\n'
              f'Resume: {command(args)}\nCompleted checkpoints resume; an interrupted case restarts. No HSI.', flush=True)
        try:
            # Compile the packed word kernel in the parent; children reuse its on-disk cache.
            core.counts(np.asarray([0, 1, 0, 1, 1, 0], np.uint8), 3)
            batches = [('capability cases', [t for t in tasks() if t['kind'] != 'profile'])]
            batches += [(f'resource profile {n:,} symbols', [t for t in tasks() if t.get('n') == n])
                        for n in bench.PROFILE_SIZES]
            for phase, batch in batches:
                pending = []
                for task in batch:
                    folder = run/'cases'/task['key']
                    if bench.checkpoint(folder, digest(value), task['key']) is None:
                        pending.append(dict(task, folder=str(folder), identity=digest(value), seconds=86400-clock.elapsed))
                print(f'[resume / {phase}] {len(batch)-len(pending)}/{len(batch)} verified checkpoints', flush=True)
                schedule(bench.worker, pending, args.workers, clock, phase)
            payloads = [bench.checkpoint(run/'cases'/t['key'], digest(value), t['key']) for t in tasks()]
            cases, profiles = payloads[:48], payloads[48:]
            summary = dict(outcome='synthetic-lineage-reorganisation-capabilities-measured',
                cases=48, resource_profiles=6, activity_passed=all(p['passed'] for p in payloads),
                order_rows=sum(p['order_rows'] for p in cases), reference_pairs=sum(p['reference_pairs'] for p in cases),
                cartography_rows=sum(p['cartography_rows'] for p in cases), checks=[p['checks'] for p in cases],
                synthetic_only=True, hsi_reads=0, resource_tokens=[p['tokens'] for p in profiles])
            atomic(run/'summary.json', summary)
            status = dict(status='completed', completed=54, total=54, active_seconds=clock.elapsed,
                          sampled_peak_rss_bytes=clock.peak, workers_active=0)
            atomic(run/'budget.json', status)
            atomic(run/'progress.json', status)
            atomic(run/'environment.json', dict(platform=platform.platform(), command=sys.argv, workers=args.workers))
            files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
            if any(p.name.endswith('.partial') for p in files) or sum(p.stat().st_size for p in files) > 20*2**30:
                raise RuntimeError('Output ceiling or unfinished atomic file; preserve checkpoints')
            atomic(run/'manifest.json', dict(stage='synthetic', identity_sha256=digest(value),
                outcome=summary['outcome'], completed_utc=datetime.now(timezone.utc).isoformat(),
                artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
            print(f'[completed] 54/54 tasks | {clock.elapsed/60:.1f} active min | peak sampled RAM {clock.peak/2**20:.0f} MiB', flush=True)
        except BaseException as exc:
            status = dict(status='stopped', active_seconds=clock.elapsed, error=repr(exc), workers_active=0)
            atomic(run/'budget.json', status)
            atomic(run/'progress.json', status)
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print(f'Outcome: {summary["outcome"]}\nManifest SHA-256: {sha(run/"manifest.json")}\n'
          f'Activity passed: {summary["activity_passed"]}. Verify separately. No HSI stage follows.\n'
          f'Next PowerShell command: {command(args, "verify")}', flush=True)
    return 0 if summary['activity_passed'] else 2


def verify(args):
    run = args.run_dir.resolve()
    oracle.inventory(run, args.manifest_sha256)
    value = read(run/'identity.json')
    verifier_identity = verification_identity(value)
    if read(run/'manifest.json')['identity_sha256'] != sha(run/'identity.json'):
        raise ValueError('Manifest/identity binding differs')
    report_path = (args.report or run.with_name(run.name+'_review.json')).resolve()
    if report_path == run or run in report_path.parents:
        raise ValueError('Write independent review outside the immutable run')
    work = run.with_name(run.name+'_verification')
    work.mkdir(parents=True, exist_ok=True)
    clock = Budget(work, seconds=86400, rss_limit=20*2**30)
    totals = dict(order_rows=0, reference_pairs=0, cartography_rows=0, tokens=0, orders=0)
    checks = []
    with lock(work):
        for i, task in enumerate(tasks(), 1):
            clock.sample()
            folder = run/'cases'/task['key']
            receipt = read(folder/'checkpoint.json')
            if receipt['identity'] != digest(value) or receipt['key'] != task['key']:
                raise ValueError('Independent checkpoint binding differs')
            result = oracle.verify_profile(folder) if task['kind'] == 'profile' else oracle.verify_case(folder)
            if task['kind'] == 'profile':
                expected_payload = dict(passed=True, tokens=task['n'], orders=4, max_dense_rows=256)
            else:
                case_result = read(folder/'result.json')
                expected_payload = dict(passed=True, checks=case_result['checks'], **result)
            oracle.equal(expected_payload, receipt['payload'])
            for name, n in result.items():
                totals[name] += n
            checks.append(dict(key=task['key'], verified=True, **result))
            print(f'[independent literal replay] {i}/54 | {task["key"]} | '
                  f'{clock.elapsed/60:.1f} min | RAM {clock.sample()/2**20:.0f} MiB | workers 1', flush=True)
        summary = read(run/'summary.json')
        for name in ('order_rows', 'reference_pairs', 'cartography_rows'):
            if summary[name] != totals[name]:
                raise ValueError('Independent whole-bank totals differ')
        if not summary['activity_passed'] or summary['cases'] != 48 or summary['resource_profiles'] != 6:
            raise ValueError('Incomplete or failed capability bank')
        report = dict(status='verified', manifest_sha256=sha(run/'manifest.json'), synthetic_only=True,
            hsi_reads=0, cases=48, resource_profiles=6, full_literal_counts=True, full_probability_replay=True,
            full_copy_partition_replay=True, full_paired_reductions=True,
            verification_identity=verifier_identity, checks=checks, **totals)
        if report_path.exists():
            if read(report_path) != report:
                raise ValueError('Existing independent review differs; never overwrite it')
        else:
            atomic(report_path, report)
        atomic(work/'progress.json', dict(status='completed', completed=54, total=54,
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
    print(f'Independent review: verified; {totals["order_rows"]} order rows; {totals["reference_pairs"]} paired references\n'
          f'Report: {report_path}\nSTOP: capability matrix first; HSI execution is not implemented or authorized.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print(f'B6f synthetic only: 48 cases + 6 resource profiles. No files written.\nCommand: {command(args)}')
        return 0
    if args.stage == 'verify':
        return verify(args)
    with lock(args.run_dir.resolve()):
        return synthetic(args)


if __name__ == '__main__':
    raise SystemExit(main())
