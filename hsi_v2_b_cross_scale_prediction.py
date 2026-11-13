"""B6c: synthetic controls, shared B23 freeze, separate B24 transfer and replay."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

from hsi_v2_b_dependency_grammar_source import active_seconds
from v2.predictive_growth import cross_scale as core
from v2.predictive_growth import cross_scale_source as adapter
from v2.predictive_growth import cross_scale_readout as reader
from v2.predictive_growth import cross_scale_verify as verifier
from v2.predictive_growth import dependency_grammar_source as source
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
BASE = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
PATHS = dict(source_run=BASE/'ordered_composition/B23_B24_20261007',
    b6_prepared_run=BASE/'dependency_grammar/B23_B24_prepare_20261008',
    b6b_prepared_run=BASE/'finite_memory/B23_B24_prepare_20261009',
    b6b_evaluated_run=BASE/'finite_memory/B23_B24_evaluate_20261009')
EXPECTED = dict(source_run='4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254',
    b6_prepared_run='03885ACFCA4DE93788B517E86BE97D31D13C78CABA96379C7778AB2965085C22',
    b6b_prepared_run='2ABEC938D928E1B75901DC9656D69FF6D4E6B3042DA67A7786C92116D4534834',
    b6b_evaluated_run='62E4E90937C96FC005FF74AA4C753911B3DF3E00E5B56876A6C668942136CDC4')
SPEC = REPO.parent/'docs/HSI_v2_B6c_Cross_Scale_Predictive_Transfer_Plan_v0.1.md'
SPEC_SHA = 'F2056E0FE7624CF700F8869B3450A4F13B893DA5C236FBCB52799BBBA89B0818'
REVIEW = REPO.parent/'docs/HSI_v2_Review_B6c_Cross_Scale_Predictive_Transfer_Plan.md'
REVIEW_SHA = '52021EA3D83AC1CCBC215400C604C9A82AC440E199764915F1D6E65272D0DF55'
AUTH = REPO.parent/'msgs/20261010T1000_iban_to-ariadna_b6c-implementation.md'
CODE = [Path(__file__), REPO/'hsi_v2_b_dependency_grammar_source.py', *[
    REPO/'v2/predictive_growth'/name for name in ('cross_scale.py', 'cross_scale_source.py',
    'cross_scale_verify.py', 'cross_scale_readout.py', 'finite_memory.py', 'finite_memory_source.py',
    'finite_memory_verify.py', 'dependency_grammar.py', 'dependency_grammar_source.py',
    'dependency_grammar_oracle.py', 'runtime.py')], REPO/'tests/test_cross_scale.py']
OUTPUT_LIMIT = 20*2**30


class RunBudget(Budget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started, self.last_save, self.last_disk = active_seconds(), 0., 0.
        self.phases = {}

    @property
    def elapsed(self):
        return self.previous+active_seconds()-self.started

    def sample(self):
        rss, now = super().sample(), time.monotonic()
        if now-self.last_save >= 10:
            self.last_save = now
            atomic(self.run/'budget.json', dict(active_seconds=self.elapsed, sampled_peak_rss_bytes=self.peak))
        if now-self.last_disk >= 30:
            self.last_disk, size = now, 0
            for path in self.run.rglob('*'):
                try:
                    if path.is_file():
                        size += path.stat().st_size
                except (FileNotFoundError, PermissionError):
                    # Telemetry races must not abort a valid scientific checkpoint.
                    pass
            if size > OUTPUT_LIMIT:
                raise RuntimeError('20 GiB output ceiling reached; preserve checkpoints')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        rss, now = self.sample(), time.monotonic()
        if not force and now-self.last < 15:
            return
        self.last = now
        start = self.phases.setdefault((phase, phase_start), active_seconds())
        seconds = max(0., active_seconds()-start)
        rate = done/seconds if seconds else 0.
        eta = seconds*(total-done)/done if done else None
        eta_text = '0s' if done == total else f'~{eta/60:.1f} min tentative' if eta is not None else 'unavailable: first complete task pending'
        print(f'[{phase}] {done:g}/{total} tasks | {self.elapsed/60:.1f} active min | '
              f'{rate:.3f} tasks/s | ETA {eta_text} | RAM {rss/2**20:.0f} MiB '
              f'(peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(phase=phase, completed=done, total=total, workers_active=active,
            active_seconds=self.elapsed, phase_seconds=seconds, eta_seconds=eta,
            sampled_rss_bytes=rss, sampled_peak_rss_bytes=self.peak, status='running')
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as out:
            out.write(canonical(event))


def code_identity():
    if sha(SPEC) != SPEC_SHA or sha(REVIEW) != REVIEW_SHA:
        raise ValueError('Approved design/review identity differs')
    return dict(code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        design_sha256=SPEC_SHA, design_review_sha256=REVIEW_SHA, authorization_sha256=sha(AUTH))


def inventory(path, expected):
    manifest = verifier.inventory(path, expected)
    identity = read(Path(path)/'identity.json')
    if manifest['identity_sha256'] != digest(identity):
        raise ValueError('Manifest/identity binding differs')
    return manifest, identity


def identity_for(args):
    identity = dict(schema_version=1, stage=args.stage, **code_identity(), python=sys.version,
        numpy=np.__version__, numba=numba.__version__, scales=list(core.SCALES), fit_scales=list(core.FIT_SCALES),
        budgets=[65536, 262144], qs=[1, 4, 16, 64], max_workers=4,
        active_seconds_ceiling=86400, sampled_rss_ceiling_bytes=20*2**30,
        output_ceiling_bytes=OUTPUT_LIMIT, snapshot_reads=0)
    if args.stage == 'synthetic':
        identity['keys'] = [f'{f}-seed{s}' for f in ('shared', 'specific', 'drift', 'copy') for s in range(1, 9)]
        return identity
    if not args.synthetic_run or not args.synthetic_manifest_sha256:
        raise ValueError('Provide --synthetic-run and --synthetic-manifest-sha256')
    _, synthetic = inventory(args.synthetic_run, args.synthetic_manifest_sha256)
    checks = read(args.synthetic_run/'summary.json')
    report_path = args.synthetic_run.with_name(args.synthetic_run.name+'_review.json')
    if not report_path.exists():
        raise ValueError('Run the separate --stage verify command on the synthetic bank first')
    report = read(report_path)
    if (synthetic['code'] != identity['code'] or synthetic['design_sha256'] != SPEC_SHA
            or checks.get('activity_passed') is not True or len(checks['activity_checks']) != 32
            or report.get('status') != 'verified' or report.get('rows') != 40960
            or not report.get('full_probability_replay') or not report.get('full_copy_replay')
            or report['manifest_sha256'] != args.synthetic_manifest_sha256):
        raise ValueError('Synthetic capability/code/independent-replay gate failed')
    identity.update(synthetic_run=str(args.synthetic_run.resolve()), synthetic_manifest_sha256=args.synthetic_manifest_sha256)
    parent = source.parent(args.source_run, EXPECTED['source_run'])
    bindings = source.bindings(parent, source.registry())
    for name in ('b6_prepared_run', 'b6b_prepared_run'):
        _, previous = inventory(getattr(args, name), EXPECTED[name])
        if previous['bindings'] != bindings or previous['source_manifest_sha256'] != EXPECTED['source_run']:
            raise ValueError('Pinned training chain differs: '+name)
        for relative, expected in previous['code'].items():
            file = (REPO/relative).resolve()
            if REPO not in file.parents or sha(file) != expected:
                raise ValueError('Predecessor dependency changed: '+relative)
    identity.update({name: str(getattr(args, name).resolve()) for name in PATHS})
    identity.update(parent_identity=parent['identity_sha256'], bindings=bindings,
                    pinned_manifests=dict(EXPECTED), retrospective=True, teacher_forcing=True)
    if args.stage == 'prepare':
        identity['keys'] = [core.slot_key(slot) for slot in core.slots()]
    elif args.stage == 'evaluate':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('Provide frozen --prepared-run and --prepared-manifest-sha256')
        _, training = inventory(args.prepared_run, args.prepared_manifest_sha256)
        if (training['stage'] != 'prepare' or training['code'] != identity['code']
                or training['bindings'] != bindings
                or training['synthetic_manifest_sha256'] != args.synthetic_manifest_sha256):
            raise ValueError('B6c frozen training chain differs')
        _, evaluated = inventory(args.b6b_evaluated_run, EXPECTED['b6b_evaluated_run'])
        if evaluated['bindings'] != bindings or evaluated['prepared_manifest_sha256'] != EXPECTED['b6b_prepared_run']:
            raise ValueError('B6b evaluation chain differs')
        identity.update(prepared_run=str(args.prepared_run.resolve()), prepared_manifest_sha256=args.prepared_manifest_sha256,
            keys=[core.slot_key(slot)+'--'+str(origin) for slot in core.slots() for origin in (*core.SCALES, 'shared')])
    return identity


def tasks_for(run, identity, seconds):
    tasks = []
    for key in identity['keys']:
        folder = run/'panels'/key
        if adapter.checkpoint(folder, digest(identity), key, identity['stage']) is not None:
            continue
        task = dict(key=key, folder=str(folder), stage=identity['stage'], identity=digest(identity), seconds=seconds)
        if identity['stage'] == 'synthetic':
            family, seed = key.split('-seed')
            task.update(family=family, seed=int(seed))
        else:
            slot = next(s for s in core.slots() if key.split('--')[0] == core.slot_key(s))
            task.update(slot=slot, inputs=identity)
            if identity['stage'] == 'evaluate':
                origin = key.split('--')[1]
                task['origin'] = origin if origin == 'shared' else int(origin)
        tasks.append(task)
    return tasks


def finalize(run, identity, clock, workers):
    payloads = [adapter.checkpoint(run/'panels'/key, digest(identity), key, identity['stage'])['payload']
                for key in identity['keys']]
    summary = reader.merge(run, identity, payloads, guard=clock.sample)
    atomic(run/'environment.json', dict(python=sys.version, platform=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, workers=workers, command=sys.argv))
    clock.sample()
    status = dict(status='completed', active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
                  completed=len(identity['keys']), total=len(identity['keys']), workers_active=0)
    atomic(run/'progress.json', status)
    atomic(run/'budget.json', status)
    files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
    if sum(p.stat().st_size for p in files) > OUTPUT_LIMIT:
        raise RuntimeError('Final retained-output ceiling exceeded')
    atomic(run/'manifest.json', dict(stage=identity['stage'], identity_sha256=digest(identity),
        outcome=summary['outcome'], completed_utc=datetime.now(timezone.utc).isoformat(),
        artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
    return summary


def command(args):
    values = [sys.executable, Path(__file__).resolve(), '--stage', args.stage, '--run-dir', args.run_dir.resolve(), '--workers', args.workers]
    for name in (*PATHS, 'synthetic_run', 'synthetic_manifest_sha256', 'prepared_run', 'prepared_manifest_sha256'):
        if args.stage == 'synthetic' and name in PATHS:
            continue
        value = getattr(args, name, None)
        if value is not None:
            values.extend(('--'+name.replace('_', '-'), value.resolve() if isinstance(value, Path) else value))
    return '& '+' '.join("'"+str(v).replace("'", "''")+"'" for v in (*values, '--execute'))


def execute(args, run):
    print('[inputs] Checking fixed identities; synthetic mode opens no HSI artifacts; no snapshot scans', flush=True)
    identity = identity_for(args)
    if (run/'identity.json').exists() and read(run/'identity.json') != identity:
        raise ValueError('Run identity changed; preserve this directory')
    if (run/'manifest.json').exists():
        check_manifest(run)
        summary = read(run/'summary.json')
        print('[verified complete] No jobs repeated; immutable run preserved', flush=True)
    else:
        atomic(run/'identity.json', identity)
        previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
        if not isinstance(previous, (float, int)) or not 0 <= previous < 86400:
            raise ValueError('Cumulative active-time budget exhausted or malformed')
        clock = RunBudget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
        tasks = tasks_for(run, identity, 86400-clock.elapsed)
        print(f'[start] B6c / {args.stage}; {len(identity["keys"])} tasks; workers {args.workers}\n'
              f'Output: {run}\nResume: {command(args)}\n'
              f'[resume] {len(identity["keys"])-len(tasks)}/{len(identity["keys"])} verified checkpoints; '
              '20 GiB sampled aggregate RSS / 24 active h / 20 GiB output\n'
              'Completed tasks do not repeat; interrupted task restarts. No snapshot reads.', flush=True)
        try:
            phase = dict(synthetic='synthetic scale controls', prepare='B23 segmented fit / freeze', evaluate='source-target matrices / copy ledgers')[args.stage]
            schedule(adapter.worker, tasks, args.workers, clock, phase)
            summary = finalize(run, identity, clock, args.workers)
            print(f'[completed] {len(identity["keys"])}/{len(identity["keys"])} tasks | '
                  f'{clock.elapsed/60:.1f} active min | peak RAM {clock.peak/2**20:.0f} MiB', flush=True)
        except BaseException as exc:
            if not (run/'manifest.json').exists():
                atomic(run/'budget.json', dict(status='stopped', active_seconds=clock.elapsed, error=repr(exc)))
                atomic(run/'progress.json', dict(status='stopped', error=repr(exc), workers_active=0))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print(f'Outcome: {summary["outcome"]}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    if args.stage == 'synthetic':
        print(f'Activity passed: {summary["activity_passed"]}. Verify separately; no HSI stage starts automatically.', flush=True)
        return 0 if summary['activity_passed'] else 2
    if args.stage == 'prepare':
        print('STOP: states frozen; evaluate separately; no tuning after opening B24 answers.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'prepare', 'evaluate', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    for name, default in PATHS.items():
        parser.add_argument('--'+name.replace('_', '-'), type=Path, default=default)
    for name in ('synthetic', 'prepared'):
        parser.add_argument('--'+name+'-run', type=Path)
        parser.add_argument('--'+name+'-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; every stage is explicit')
    run = args.run_dir.resolve()
    if args.stage == 'verify':
        print('[verify inputs] Checking the immutable run and pinned references; full independent replay follows', flush=True)
        report = run.with_name(run.name+'_review.json')
        work = run.with_name(run.name+'_verification')
        with lock(work):
            work.mkdir(parents=True, exist_ok=True)
            previous = read(work/'budget.json').get('active_seconds', 0.) if (work/'budget.json').exists() else 0.
            clock = RunBudget(work, previous=previous, seconds=86400, rss_limit=20*2**30)
            started = time.monotonic()
            def progress(done, total):
                clock.show('independent suffix / copy replay', done, total, 1, started)
            verified = verifier.verify(run, progress=progress)
            if report.exists() and read(report) != verified:
                raise ValueError('Existing independent report differs; preserve it')
            if not report.exists():
                atomic(report, verified)
            status = dict(status='completed', active_seconds=clock.elapsed,
                          sampled_peak_rss_bytes=clock.peak, workers_active=0)
            atomic(work/'progress.json', status)
            atomic(work/'budget.json', status)
        print(f'Independent review: {verified["status"]}; {verified["rows"]} rows\nReport: {report}', flush=True)
        return 0
    for path in [getattr(args, name) for name in (*PATHS, 'synthetic_run', 'prepared_run')]:
        if path is not None:
            p = path.resolve()
            if run == p or run in p.parents or p in run.parents:
                parser.error('Use separate non-nested input and output directories')
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        return execute(args, run)


if __name__ == '__main__':
    raise SystemExit(main())
