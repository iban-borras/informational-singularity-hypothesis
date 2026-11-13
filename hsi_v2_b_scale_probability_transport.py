"""B6d: explicit synthetic, verify, source-only prepare and retrospective evaluate."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

import hsi_v2_b_cross_scale_prediction as prior
from v2.predictive_growth import cross_scale as old
from v2.predictive_growth import cross_scale_source as receipts
from v2.predictive_growth import dependency_grammar_source as events
from v2.predictive_growth import scale_transport as core
from v2.predictive_growth import scale_transport_source as adapter
from v2.predictive_growth import scale_transport_verify as verifier
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B6d_Scale_Probability_Transport_Plan_v0.1.md'
SPEC_SHA = '5C32834B28406A29478BE1239F039E6F9FA19931392E55BE6D9D9EBECD343DDF'
AUTH = REPO.parent/'msgs/20261012T2312_iban_to-ariadna_b6d-implementation.md'
PATHS = dict(prior.PATHS, b6c_prepared_run=prior.BASE/'cross_scale_prediction/B23_prepare_20261011')
EXPECTED = dict(prior.EXPECTED, b6c_prepared_run='234E9FE42DB2ACFE25D301B26773909E7C719D741CA7B8AA4D2658715578AE35')
CODE = sorted(set([*prior.CODE, Path(prior.__file__), Path(__file__),
    REPO/'v2/predictive_growth/scale_transport.py',
    REPO/'v2/predictive_growth/scale_transport_source.py',
    REPO/'v2/predictive_growth/scale_transport_verify.py',
    REPO/'tests/test_scale_transport.py']))


def code_identity(args):
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Approved B6d design differs')
    if not args.audit or not args.audit_sha256 or sha(args.audit) != args.audit_sha256.upper():
        raise ValueError('A code review and its exact identity are required before a run')
    code = {p.relative_to(REPO).as_posix(): sha(p) for p in CODE}
    review = args.audit.read_text(encoding='utf-8').upper()
    new = [p for p in CODE if 'scale_transport' in p.name or p == Path(__file__)]
    if SPEC_SHA not in review or any(code[p.relative_to(REPO).as_posix()] not in review for p in new):
        raise ValueError('Review must bind the design and all five new code files by their full digests')
    return dict(code=code,
        design_sha256=SPEC_SHA, authorization_sha256=sha(AUTH),
        audit_path=str(args.audit.resolve()), audit_sha256=sha(args.audit))


def identity_for(args):
    identity = dict(schema_version=1, stage=args.stage, **code_identity(args),
        formula=core.FORMULA, source_pair=[22, 24], diagnostic_pair=[20, 22],
        target_exponents=list(adapter.TARGETS), budgets=[65536, 262144], qs=[1, 4, 16, 64],
        max_workers=4, sampled_rss_ceiling_bytes=20*2**30, active_seconds_ceiling=86400,
        output_ceiling_bytes=20*2**30, python=sys.version, numpy=np.__version__, numba=numba.__version__)
    if args.stage == 'synthetic':
        identity.update(keys=[f'{f}-seed{s}' for f in core.FAMILIES for s in range(1, 9)], synthetic_tokens=32768)
        return identity
    if not args.synthetic_run or not args.synthetic_manifest_sha256:
        raise ValueError('Provide the completed synthetic run and manifest identity')
    verifier.inventory(args.synthetic_run, args.synthetic_manifest_sha256.upper())
    synthetic = read(args.synthetic_run/'identity.json')
    checks = read(args.synthetic_run/'summary.json')
    report = read(args.synthetic_run.with_name(args.synthetic_run.name+'_review.json'))
    if (synthetic['code'] != identity['code'] or synthetic['design_sha256'] != SPEC_SHA
            or checks['activity_passed'] is not True or len(checks['activity_checks']) != 24
            or report.get('status') != 'verified' or report.get('rows') != 4096
            or not all(report.get(k) for k in ('full_probability_replay', 'full_copy_replay',
                                              'full_source_count_replay', 'full_paired_reductions'))
            or report['manifest_sha256'] != args.synthetic_manifest_sha256.upper()):
        raise ValueError('Synthetic capability/independent verification gate failed')
    identity.update(synthetic_run=str(args.synthetic_run.resolve()), synthetic_manifest_sha256=sha(args.synthetic_run/'manifest.json'))
    parent = events.parent(args.source_run, EXPECTED['source_run'])
    bindings = events.bindings(parent, events.registry())
    for name in ('b6_prepared_run', 'b6b_prepared_run', 'b6c_prepared_run'):
        _, previous = prior.inventory(getattr(args, name), EXPECTED[name])
        if previous['bindings'] != bindings:
            raise ValueError('Predecessor panel bindings differ: '+name)
        for relative, expected in previous['code'].items():
            file = (REPO/relative).resolve()
            if REPO not in file.parents or sha(file) != expected:
                raise ValueError('Predecessor code changed: '+relative)
    identity.update({name: str(getattr(args, name).resolve()) for name in PATHS})
    identity.update(parent_identity=parent['identity_sha256'], bindings=bindings,
        pinned_manifests=dict(EXPECTED), retrospective=True, teacher_forcing=True,
        keys=[old.slot_key(s) for s in old.slots()], snapshot_reads=0)
    if args.stage == 'evaluate':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('Provide separately frozen B6d preparation and manifest identity')
        _, prepared = prior.inventory(args.prepared_run, args.prepared_manifest_sha256.upper())
        if prepared != dict(identity, stage='prepare'):
            raise ValueError('Frozen B6d preparation/inputs/code differ')
        prior.inventory(args.b6b_evaluated_run, EXPECTED['b6b_evaluated_run'])
        identity.update(prepared_run=str(args.prepared_run.resolve()),
                        prepared_manifest_sha256=sha(args.prepared_run/'manifest.json'))
    return identity


def tasks_for(run, identity, seconds):
    tasks = []
    for key in identity['keys']:
        folder = run/'panels'/key
        if receipts.checkpoint(folder, digest(identity), key, identity['stage']) is not None:
            continue
        task = dict(key=key, folder=str(folder), stage=identity['stage'], identity=digest(identity), seconds=seconds)
        if identity['stage'] == 'synthetic':
            family, seed = key.split('-seed')
            task.update(family=family, seed=int(seed))
        else:
            task.update(slot=next(s for s in old.slots() if old.slot_key(s) == key), inputs=identity)
        tasks.append(task)
    return tasks


def command(args):
    values = [sys.executable, Path(__file__).resolve(), '--stage', args.stage, '--run-dir', args.run_dir.resolve(), '--workers', args.workers]
    for name in ('audit', 'audit_sha256', *PATHS, 'synthetic_run', 'synthetic_manifest_sha256',
                 'prepared_run', 'prepared_manifest_sha256'):
        if args.stage == 'synthetic' and name in PATHS:
            continue
        value = getattr(args, name, None)
        if value is not None:
            values.extend(('--'+name.replace('_', '-'), value.resolve() if isinstance(value, Path) else value))
    return '& '+' '.join("'"+str(v).replace("'", "''")+"'" for v in (*values, '--execute'))


def execute(args, run):
    print('[inputs] Fixed design/code review and predecessor checks; synthetic opens no HSI inputs', flush=True)
    identity = identity_for(args)
    if (run/'identity.json').exists() and read(run/'identity.json') != identity:
        raise ValueError('Run identity changed; use a different output, preserve this run')
    if (run/'manifest.json').exists():
        check_manifest(run)
        summary = read(run/'summary.json')
        print('[verified complete] No work repeated or outputs rewritten', flush=True)
    else:
        atomic(run/'identity.json', identity)
        previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
        clock = prior.RunBudget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
        tasks = tasks_for(run, identity, 86400-clock.elapsed)
        print(f'[start] B6d / {args.stage}; two source scales, frozen conditional residual\n'
            f'Output: {run}\nResume: {command(args)}\n'
            f'[resume] {len(identity["keys"])-len(tasks)}/{len(identity["keys"])} verified checkpoints; '
            f'workers {args.workers}; aggregate RSS 20 GiB; 24 active h; 20 GiB outputs\n'
            'Completed tasks do not repeat; an interrupted task restarts. No raw snapshots.', flush=True)
        try:
            phase = dict(synthetic='synthetic transport controls', prepare='B23 source-only freeze / diagnostic',
                         evaluate='retrospective B24 probability transport')[args.stage]
            schedule(adapter.worker, tasks, args.workers, clock, phase)
            payloads = [receipts.checkpoint(run/'panels'/k, digest(identity), k, args.stage)['payload'] for k in identity['keys']]
            summary = adapter.merge(run, identity, payloads)
            atomic(run/'environment.json', dict(python=sys.version, numpy=np.__version__, numba=numba.__version__,
                platform=platform.platform(), workers=args.workers, command=sys.argv))
            clock.sample()
            status = dict(status='completed', active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
                          completed=len(identity['keys']), total=len(identity['keys']), workers_active=0)
            atomic(run/'progress.json', status)
            atomic(run/'budget.json', status)
            files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
            if sum(p.stat().st_size for p in files) > 20*2**30:
                raise RuntimeError('Retained-output ceiling exceeded')
            atomic(run/'manifest.json', dict(stage=args.stage, identity_sha256=digest(identity), outcome=summary['outcome'],
                completed_utc=datetime.now(timezone.utc).isoformat(), artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
            print(f'[completed] {len(identity["keys"])}/{len(identity["keys"])} tasks | '
                  f'{clock.elapsed/60:.1f} active min | peak RAM {clock.peak/2**20:.0f} MiB', flush=True)
        except BaseException as exc:
            if not (run/'manifest.json').exists():
                status = dict(status='stopped', active_seconds=clock.elapsed, error=repr(exc), workers_active=0)
                atomic(run/'progress.json', status)
                atomic(run/'budget.json', status)
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print(f'Outcome: {summary["outcome"]}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    if args.stage == 'synthetic':
        print(f'Activity passed: {summary["activity_passed"]}. Verify separately; no HSI stage starts automatically.', flush=True)
        return 0 if summary['activity_passed'] else 2
    if args.stage == 'prepare':
        print('STOP: source states frozen. Evaluate separately; no tuning after B24 answers.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'verify', 'prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--audit-sha256')
    for name, path in PATHS.items():
        parser.add_argument('--'+name.replace('_', '-'), type=Path, default=path)
    for name in ('synthetic', 'prepared'):
        parser.add_argument('--'+name+'-run', type=Path)
        parser.add_argument('--'+name+'-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; stages never chain automatically')
    run = args.run_dir.resolve()
    if args.stage == 'verify':
        report, work = run.with_name(run.name+'_review.json'), run.with_name(run.name+'_verification')
        with lock(work):
            work.mkdir(parents=True, exist_ok=True)
            previous = read(work/'budget.json').get('active_seconds', 0.) if (work/'budget.json').exists() else 0.
            clock = prior.RunBudget(work, previous=previous, seconds=86400, rss_limit=20*2**30)
            started = time.monotonic()
            verified = verifier.verify(run, progress=lambda d, n: clock.show('independent probability / copy replay', d, n, 1, started), guard=clock.sample)
            if report.exists() and read(report) != verified:
                raise ValueError('Existing independent report differs; preserve it')
            if not report.exists():
                atomic(report, verified)
            status = dict(status='completed', active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0)
            atomic(work/'budget.json', status)
            atomic(work/'progress.json', status)
        print(f'Independent review: {verified["status"]}; {verified["rows"]} rows\nReport: {report}', flush=True)
        return 0
    for name in (*PATHS, 'synthetic_run', 'prepared_run'):
        path = getattr(args, name, None)
        if path is not None:
            p = path.resolve()
            if run == p or run in p.parents or p in run.parents:
                parser.error('Input and output directories must be separate and non-nested')
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        return execute(args, run)


if __name__ == '__main__':
    raise SystemExit(main())
