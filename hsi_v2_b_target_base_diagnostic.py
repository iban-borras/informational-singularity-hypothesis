"""B6e: replay frozen synthetic states, prepare B23 bases, evaluate B24 separately."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

import hsi_v2_b_scale_probability_transport as inherited
from v2.predictive_growth import cross_scale as previous
from v2.predictive_growth import cross_scale_source as io
from v2.predictive_growth import target_base as core
from v2.predictive_growth import target_base_source as adapter
from v2.predictive_growth import target_base_verify as verifier
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B6e_Target_Base_Diagnostic_Plan_v0.1.md'
SPEC_SHA = 'E39DC95D5BBA9E8081152FB45BCEEDB6C41847EC3289CDB970C5B7017716D1CA'
AUTH = REPO.parent/'msgs/20261013T2223_iban_to-ariadna_b6e-implementation.md'
POST_REVIEW_AUTH_SHA = 'B7FB82C6F233B448E9F38E1E13EE00604F0E363D13509C0D84E8C6A582F19336'
BASE = inherited.prior.BASE
PATHS = dict(b6d_synthetic_run=BASE/'scale_probability_transport/synthetic_20261013',
    b6d_prepared_run=BASE/'scale_probability_transport/B23_prepare_20261013',
    b6d_evaluated_run=BASE/'scale_probability_transport/B23_B24_evaluate_20261013',
    b6b_prepared_run=BASE/'finite_memory/B23_B24_prepare_20261009')
EXPECTED = dict(b6d_synthetic_run='46A9BDF861BA1994162021D32F638F01786B644B8FC00ADDCEEA31F845AE3DA1',
    b6d_prepared_run='CA42DF1CCBF76BAD072024783F86EB72DE14F5445A70CA8FCB6ACA8003504731',
    b6d_evaluated_run='52FC6FBBD6030AEF57E50A56C28F8E9D2B5B1842D28A6100EF2CB06B61412FD1',
    b6b_prepared_run='2ABEC938D928E1B75901DC9656D69FF6D4E6B3042DA67A7786C92116D4534834')
REVIEWS = dict(b6d_synthetic_run='ED5548CA9D397AD19C899D7505652F1386082F7EE70DE18AD961498EC16C6AD8',
               b6d_evaluated_run='547B1BF14B08406302512CB5DD16559361D283C92366E3DD033EC42F35836731')
NEW_CODE = [Path(__file__), *[REPO/'v2/predictive_growth'/name for name in
    ('target_base.py', 'target_base_source.py', 'target_base_verify.py')], REPO/'tests/test_target_base.py']
CODE = sorted(set([*inherited.CODE, *NEW_CODE]))


def code_identity(args):
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Approved B6e design differs')
    authorization = getattr(args, 'execution_authorization', None)
    if authorization is not None:
        expected = getattr(args, 'execution_authorization_sha256', None)
        if (not expected or expected.upper() != POST_REVIEW_AUTH_SHA
                or sha(authorization) != POST_REVIEW_AUTH_SHA
                or getattr(args, 'audit', None) is not None or getattr(args, 'audit_sha256', None)):
            raise ValueError('Provide Iban\'s exact B6e post-execution review decision, not an audit substitute')
        return dict(code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
            design_sha256=SPEC_SHA, authorization_sha256=sha(AUTH),
            execution_authorization_path=str(authorization.resolve()),
            execution_authorization_sha256=POST_REVIEW_AUTH_SHA,
            review_status='pending_post_execution', audit_path=None, audit_sha256=None)
    if not args.audit or not args.audit_sha256 or sha(args.audit) != args.audit_sha256.upper():
        raise ValueError('A bounded code review and exact identity are required before execution')
    code = {p.relative_to(REPO).as_posix(): sha(p) for p in CODE}
    review = args.audit.read_text(encoding='utf-8').upper()
    if SPEC_SHA not in review or any(code[p.relative_to(REPO).as_posix()] not in review for p in NEW_CODE):
        raise ValueError('Review must bind the B6e design and all five new code files')
    return dict(code=code, design_sha256=SPEC_SHA, authorization_sha256=sha(AUTH),
                audit_path=str(args.audit.resolve()), audit_sha256=sha(args.audit), review_status='reviewed_pre_execution')


def pin(identity, args, name):
    path = getattr(args, name)
    verifier.inventory(path, EXPECTED[name])
    source = read(path/'identity.json')
    for relative, expected in source['code'].items():
        file = (REPO/relative).resolve()
        if REPO not in file.parents or sha(file) != expected:
            raise ValueError('Inherited code changed: '+relative)
    identity[name] = str(path.resolve())
    identity['pinned_manifests'][name] = EXPECTED[name]
    return source


def identity_for(args):
    identity = dict(schema_version=1, stage=args.stage, **code_identity(args), formula=core.FORMULA,
        target_exponents=list(adapter.TARGETS), budgets=[65536, 262144], qs=[1, 4, 16, 64],
        max_workers=4, sampled_rss_ceiling_bytes=20*2**30, active_seconds_ceiling=86400,
        output_ceiling_bytes=20*2**30, python=sys.version, numpy=np.__version__, numba=numba.__version__,
        pinned_manifests={})
    pin(identity, args, 'b6d_synthetic_run')
    old_review = args.b6d_synthetic_run.with_name(args.b6d_synthetic_run.name+'_review.json')
    if sha(old_review) != REVIEWS['b6d_synthetic_run']:
        raise ValueError('B6d independent synthetic review identity differs')
    report = read(old_review)
    if (report.get('status') != 'verified' or report.get('rows') != 4096
            or report.get('manifest_sha256') != EXPECTED['b6d_synthetic_run']
            or not all(report.get(k) for k in ('full_probability_replay', 'full_copy_replay',
                                               'full_source_count_replay', 'full_paired_reductions'))):
        raise ValueError('B6d frozen synthetic reference is not independently verified')
    identity['b6d_synthetic_review_sha256'] = sha(args.b6d_synthetic_run.with_name(args.b6d_synthetic_run.name+'_review.json'))
    if args.stage == 'synthetic':
        identity.update(target_exponents=[24, 26], anchor_exponents=[22, 24])
        identity['keys'] = [f'{f}-seed{s}' for f in ('constant', 'drift', 'memory', 'break') for s in range(1, 9)]
        return identity
    if not args.synthetic_run or not args.synthetic_manifest_sha256:
        raise ValueError('Provide the separately verified B6e synthetic replay')
    verifier.inventory(args.synthetic_run, args.synthetic_manifest_sha256.upper())
    syn, summary = read(args.synthetic_run/'identity.json'), read(args.synthetic_run/'summary.json')
    report_path = args.synthetic_run.with_name(args.synthetic_run.name+'_review.json')
    report = read(report_path)
    if (syn['code'] != identity['code'] or syn['design_sha256'] != SPEC_SHA
            or summary.get('activity_passed') is not True or len(summary.get('activity_checks', [])) != 4
            or report.get('status') != 'verified' or report.get('rows') != 4096
            or report.get('manifest_sha256') != args.synthetic_manifest_sha256.upper()
            or not all(report.get(k) for k in ('full_probability_replay', 'full_copy_replay',
                                               'full_source_count_replay', 'full_paired_reductions'))):
        raise ValueError('B6e synthetic capability/verification gate failed')
    identity.update(synthetic_run=str(args.synthetic_run.resolve()),
        synthetic_manifest_sha256=sha(args.synthetic_run/'manifest.json'), synthetic_review_sha256=sha(report_path))
    pin(identity, args, 'b6d_prepared_run')
    pin(identity, args, 'b6b_prepared_run')
    identity.update(keys=[previous.slot_key(s) for s in previous.slots()], retrospective=True,
                    teacher_forcing=True, snapshot_reads=0, anchor_exponents=[24])
    if args.stage == 'evaluate':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('Provide the separately frozen B6e B23 preparation')
        verifier.inventory(args.prepared_run, args.prepared_manifest_sha256.upper())
        if read(args.prepared_run/'identity.json') != dict(identity, stage='prepare'):
            raise ValueError('Frozen B6e preparation/input/code identity differs')
        pin(identity, args, 'b6d_evaluated_run')
        review_path = args.b6d_evaluated_run.with_name(args.b6d_evaluated_run.name+'_review.json')
        if sha(review_path) != REVIEWS['b6d_evaluated_run']:
            raise ValueError('B6d independent evaluation review identity differs')
        report = read(review_path)
        if (report.get('status') != 'verified' or report.get('rows') != 6144
                or report.get('manifest_sha256') != EXPECTED['b6d_evaluated_run']
                or not all(report.get(k) for k in ('full_probability_replay', 'full_copy_replay',
                                                   'full_source_count_replay', 'full_paired_reductions'))):
            raise ValueError('B6d frozen evaluation reference is not independently verified')
        identity.update(prepared_run=str(args.prepared_run.resolve()),
            prepared_manifest_sha256=sha(args.prepared_run/'manifest.json'), b6d_evaluation_review_sha256=sha(review_path))
    return identity


def command(args):
    values = [sys.executable, Path(__file__).resolve(), '--stage', args.stage,
              '--run-dir', args.run_dir.resolve(), '--workers', args.workers]
    for name in ('audit', 'audit_sha256', 'execution_authorization', 'execution_authorization_sha256',
                 *PATHS, 'synthetic_run', 'synthetic_manifest_sha256', 'prepared_run', 'prepared_manifest_sha256'):
        if args.stage == 'synthetic' and name in PATHS and name != 'b6d_synthetic_run':
            continue
        if args.stage == 'prepare' and name == 'b6d_evaluated_run':
            continue
        value = getattr(args, name, None)
        if value is not None:
            values.extend(('--'+name.replace('_', '-'), value.resolve() if isinstance(value, Path) else value))
    return '& '+' '.join("'"+str(v).replace("'", "''")+"'" for v in (*values, '--execute'))


def execute(args, run):
    print('[inputs] Frozen states only; synthetic opens no HSI; prepare opens no B24 payload', flush=True)
    identity = identity_for(args)
    if (run/'identity.json').exists() and read(run/'identity.json') != identity:
        raise ValueError('Run identity differs; preserve it and use a new output')
    if (run/'manifest.json').exists():
        check_manifest(run)
        summary = read(run/'summary.json')
        print('[verified complete] No work repeated or files rewritten', flush=True)
    else:
        atomic(run/'identity.json', identity)
        elapsed = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
        clock = inherited.prior.RunBudget(run, previous=elapsed, seconds=86400, rss_limit=20*2**30)
        tasks = [dict(folder=str(run/'panels'/k), key=k, identity=digest(identity), stage=args.stage,
                      inputs=identity, seconds=86400-clock.elapsed) for k in identity['keys']
                 if io.checkpoint(run/'panels'/k, digest(identity), k, args.stage) is None]
        print(f'[start] B6e / {args.stage}; frozen residual + source-local target base\nOutput: {run}\n'
            f'Code review status: {identity.get("review_status", "not_recorded")}\n'
            f'Resume: {command(args)}\n[resume] {len(identity["keys"])-len(tasks)}/{len(identity["keys"])} '
            f'verified checkpoints; {args.workers} workers; 20 GiB aggregate RSS; 24 active h; 20 GiB outputs\n'
            'Completed tasks do not repeat; an interrupted task restarts. No fitting or snapshots.', flush=True)
        try:
            phase = dict(synthetic='saved synthetic probability controls', prepare='B23 supplied-base freeze',
                         evaluate='retrospective B24 target-base diagnostic')[args.stage]
            schedule(adapter.worker, tasks, args.workers, clock, phase)
            payloads = [io.checkpoint(run/'panels'/k, digest(identity), k, args.stage)['payload'] for k in identity['keys']]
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
                raise RuntimeError('Output ceiling exceeded; preserve checkpoints')
            atomic(run/'manifest.json', dict(stage=args.stage, identity_sha256=digest(identity), outcome=summary['outcome'],
                completed_utc=datetime.now(timezone.utc).isoformat(), artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
            print(f'[completed] {len(identity["keys"])}/{len(identity["keys"])} tasks | '
                  f'{clock.elapsed/60:.1f} active min | peak RAM {clock.peak/2**20:.0f} MiB', flush=True)
        except BaseException as exc:
            status = dict(status='stopped', active_seconds=clock.elapsed, error=repr(exc), workers_active=0)
            atomic(run/'progress.json', status)
            atomic(run/'budget.json', status)
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print(f'Outcome: {summary["outcome"]}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    if args.stage == 'synthetic':
        print(f'Activity passed: {summary["activity_passed"]}. Verify separately; no HSI stage follows.', flush=True)
        return 0 if summary['activity_passed'] else 2
    if args.stage == 'prepare':
        print('STOP: source bases/residuals frozen. Evaluate separately; no tuning after B24 answers.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'verify', 'prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    authority = parser.add_mutually_exclusive_group()
    authority.add_argument('--audit', type=Path)
    authority.add_argument('--execution-authorization', type=Path,
        help='Exact Iban decision deferring Grace review until results; does not waive verification gates')
    parser.add_argument('--audit-sha256')
    parser.add_argument('--execution-authorization-sha256')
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
            elapsed = read(work/'budget.json').get('active_seconds', 0.) if (work/'budget.json').exists() else 0.
            clock = inherited.prior.RunBudget(work, previous=elapsed, seconds=86400, rss_limit=20*2**30)
            started = time.monotonic()
            result = verifier.verify(run, progress=lambda d, n: clock.show('independent target-base / copy replay', d, n, 1, started), guard=clock.sample)
            if report.exists() and read(report) != result:
                raise ValueError('Existing independent report differs; preserve it')
            if not report.exists():
                atomic(report, result)
            status = dict(status='completed', active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0)
            atomic(work/'budget.json', status)
            atomic(work/'progress.json', status)
        print(f'Independent review: {result["status"]}; {result["rows"]} rows\nReport: {report}', flush=True)
        return 0
    for name in (*PATHS, 'synthetic_run', 'prepared_run'):
        path = getattr(args, name, None)
        if path is not None and (run == path.resolve() or run in path.resolve().parents or path.resolve() in run.parents):
            parser.error('Input and output directories must be separate and non-nested')
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        return execute(args, run)


if __name__ == '__main__':
    raise SystemExit(main())
