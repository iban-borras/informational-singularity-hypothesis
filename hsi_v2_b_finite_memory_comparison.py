"""B6b synthetics, B23 finite-memory freeze, then separate B24 backtest."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import numba
import numpy as np

from hsi_v2_b_dependency_grammar_source import active_seconds
from v2.predictive_growth import dependency_grammar_source as source
from v2.predictive_growth import dependency_grammar_readout as old_reader
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import finite_memory_source as adapter
from v2.predictive_growth import finite_memory_verify as verifier
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
BASE = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
SOURCE = BASE/'ordered_composition/B23_B24_20261007'
OLD_PREPARED = BASE/'dependency_grammar/B23_B24_prepare_20261008'
OLD_EVALUATED = OLD_PREPARED.with_name(OLD_PREPARED.name+'_evaluate')
EXPECTED = dict(source='4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254',
    prepared='03885ACFCA4DE93788B517E86BE97D31D13C78CABA96379C7778AB2965085C22',
    evaluated='78341916BE6B470E6C3236AFD1DC3EF3686D36F071C40272D0A5112E27FCF39D')
SPEC = REPO.parent/'docs/HSI_v2_B6b_Finite_Memory_Comparison_Proposal_v0.1.md'
SPEC_SHA = 'D2C106EA2F54B2FEAEC7595589900172784A790078F5F97F55829EAC8DB6B442'
AUTH = REPO.parent/'msgs/20261009T1000_iban_to-ariadna-grace-sofia_b6b-authorized.md'
NOTE = REPO.parent/'docs/HSI_v2_B6b_Implementation_20261009.md'
CODE = [Path(__file__), REPO/'hsi_v2_b_dependency_grammar_source.py',
    *[REPO/'v2/predictive_growth'/f for f in ('finite_memory.py', 'finite_memory_source.py',
    'finite_memory_verify.py', 'dependency_grammar.py', 'dependency_grammar_source.py',
    'dependency_grammar_oracle.py', 'dependency_grammar_readout.py', 'runtime.py')],
    REPO/'tests/test_finite_memory.py', REPO/'tests/test_finite_memory_pipeline.py']
OUTPUT_LIMIT = 10*2**30
OUTCOMES = dict(synthetic='synthetic-finite-memory-capabilities-measured',
    prepare='source-finite-memory-models-frozen', evaluate='descriptive-finite-memory-comparison-completed')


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
                except FileNotFoundError:
                    pass
            if size > OUTPUT_LIMIT:
                raise RuntimeError('Output ceiling reached; retain checkpoints; no silent expansion')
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
        text = '0s' if done == total else f'~{eta/60:.1f} min tentative' if eta is not None else 'unavailable: first panel pending'
        print(f'[{phase}] {done}/{total} panels | {self.elapsed/60:.1f} active min | '
              f'{rate:.3f} panels/s | ETA {text} | RAM {rss/2**20:.0f} MiB '
              f'(peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(status='running', phase=phase, completed=done, total=total,
            active_seconds=self.elapsed, phase_seconds=seconds, eta_seconds=eta,
            throughput_panels_per_second=rate,
            rss_bytes=rss, sampled_peak_rss_bytes=self.peak, workers_active=active)
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as stream:
            stream.write(source.core.canonical(event))


def code_identity():
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Approved proposal identity changed')
    return dict(code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        design_sha256=SPEC_SHA, authorization_sha256=sha(AUTH), implementation_note_sha256=sha(NOTE))


def approved_synthetics(path, expected, current):
    path = Path(path).resolve()
    manifest = verifier.inventory(path, expected)
    identity, summary = read(path/'identity.json'), read(path/'summary.json')
    if (identity['stage'] != 'synthetic' or summary.get('activity_passed') is not True
            or len(summary['activity_checks']) != 32 or summary['panels'] != 32
            or identity['code'] != current['code'] or identity['design_sha256'] != SPEC_SHA
            or identity['implementation_note_sha256'] != current['implementation_note_sha256']
            or manifest['identity_sha256'] != digest(identity)):
        raise ValueError('Synthetic capability/code gate is not satisfied')
    verified = verifier.verify(path, expected)
    if verified['rows'] != 2048:
        raise ValueError('Synthetic score coverage differs')
    return dict(synthetic_run=str(path), synthetic_manifest_sha256=expected)


def parent_chain(args):
    pm, pi = old_reader.inventory(args.old_prepared_run, EXPECTED['prepared'])
    parent = source.parent(args.source_run, EXPECTED['source'])
    bindings = source.bindings(parent, source.registry())
    if (pi['bindings'] != bindings or pi['source_manifest_sha256'] != EXPECTED['source']
            or pi['parent_identity'] != parent['identity_sha256']):
        raise ValueError('Pinned B5/B6 training chain differs')
    for relative, expected in pi['code'].items():
        path = (REPO/relative).resolve()
        if REPO not in path.parents or sha(path) != expected:
            raise ValueError('Frozen B6 dependency changed: '+relative)
    return pm, pi, parent, bindings


def identity_for(args):
    current = code_identity()
    identity = dict(schema_version=1, stage=args.stage, **current,
        python=sys.version, numpy=np.__version__, numba=numba.__version__,
        orders=list(memory.ORDERS), models=list(memory.MODELS), budgets=list(source.core.BUDGETS),
        qs=list(source.core.QS), max_workers=4, sampled_rss_ceiling_bytes=20*2**30,
        active_seconds_ceiling=86400, output_ceiling_bytes=OUTPUT_LIMIT, snapshot_reads=0)
    if args.stage == 'synthetic':
        identity.update(keys=[f'{f}-seed{s}' for f in adapter.FAMILIES for s in range(1, 9)],
            families=list(adapter.FAMILIES), seeds=list(range(1, 9)), training_tokens=32768, target_tokens=32768)
        return identity
    if not args.synthetic_run or not args.synthetic_manifest_sha256:
        raise ValueError('Provide the completed synthetic run and its manifest SHA-256')
    identity.update(approved_synthetics(args.synthetic_run, args.synthetic_manifest_sha256, current))
    pm, pi, parent, bindings = parent_chain(args)
    identity.update(source_run=str(args.source_run.resolve()), source_manifest_sha256=EXPECTED['source'],
        old_prepared_run=str(args.old_prepared_run.resolve()), old_prepared_manifest_sha256=EXPECTED['prepared'],
        old_prepared_artifacts=pm['artifacts'], parent_identity=parent['identity_sha256'],
        bindings=bindings, keys=[b['key'] for b in bindings], retrospective=True)
    if args.stage == 'evaluate':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('Provide the frozen B6b prepare run and its manifest SHA-256')
        prior = verifier.inventory(args.prepared_run, args.prepared_manifest_sha256)
        training = read(args.prepared_run/'identity.json')
        if (training['stage'] != 'prepare' or prior['identity_sha256'] != digest(training)
                or training['code'] != current['code'] or training['bindings'] != bindings
                or training['synthetic_manifest_sha256'] != args.synthetic_manifest_sha256):
            raise ValueError('Frozen B6b training chain differs')
        em, ei = old_reader.inventory(args.old_evaluated_run, EXPECTED['evaluated'])
        if (ei['bindings'] != bindings or ei['prepared_manifest_sha256'] != EXPECTED['prepared']
                or ei['prepared_identity_sha256'] != pm['identity_sha256']):
            raise ValueError('Frozen B6 evaluation chain differs')
        identity.update(prepared_run=str(args.prepared_run.resolve()),
            prepared_manifest_sha256=args.prepared_manifest_sha256,
            prepared_identity=prior['identity_sha256'], prepared_artifacts=prior['artifacts'],
            old_evaluated_run=str(args.old_evaluated_run.resolve()), old_evaluated_artifacts=em['artifacts'])
    return identity


def tasks_for(run, identity, seconds):
    tasks, token, stage = [], digest(identity), identity['stage']
    for index, key in enumerate(identity['keys']):
        folder = run/'panels'/key
        if adapter.checkpoint(folder, token, key, stage) is not None:
            continue
        task = dict(key=key, folder=str(folder), identity=token, stage=stage, seconds=seconds)
        if stage == 'synthetic':
            family, seed = key.split('-seed')
            task.update(family=family, seed=int(seed))
        else:
            suffix = f'panels/{key}/'
            task.update(binding=identity['bindings'][index], source=identity['source_run'],
                parent_identity=identity['parent_identity'], old_prepared=identity['old_prepared_run'],
                old_checkpoint_sha256=identity['old_prepared_artifacts'][suffix+'checkpoint.json'],
                old_models={f'model-{b}.json': identity['old_prepared_artifacts'][suffix+f'model-{b}.json']
                            for b in source.core.BUDGETS})
            if stage == 'evaluate':
                task.update(prepared=identity['prepared_run'], prepared_identity=identity['prepared_identity'],
                    prepared_checkpoint_sha256=identity['prepared_artifacts'][suffix+'checkpoint.json'],
                    old_evaluated=identity['old_evaluated_run'],
                    old_checkpoint_sha256=identity['old_evaluated_artifacts'][suffix+'checkpoint.json'],
                    old_losses={f'losses-{b}.npy': identity['old_evaluated_artifacts'][suffix+f'losses-{b}.npy']
                                for b in source.core.BUDGETS})
        tasks.append(task)
    return tasks


def finalize(run, identity, clock, workers):
    token, stage, keys = digest(identity), identity['stage'], identity['keys']
    rows, payloads = [], []
    for key in keys:
        payloads.append(adapter.checkpoint(run/'panels'/key, token, key, stage)['payload'])
        if stage != 'prepare':
            with (run/'panels'/key/'scores.csv').open(encoding='utf-8', newline='') as stream:
                rows.extend(dict(panel=key, **r) for r in csv.DictReader(stream))
    if rows:
        adapter.write_csv(run/'scores.csv', rows)
    checks = []
    if stage == 'synthetic':
        indexed = {(r['panel'], r['model'], int(r['budget_bytes']), int(r['q'])): r for r in rows}
        for family, model in (('lag2', 'F2'), ('lag4', 'F4')):
            for seed in range(1, 9):
                for budget in source.core.BUDGETS:
                    row = indexed[f'{family}-seed{seed}', model, budget, 1]
                    gain = float(row['gain_m1'])
                    checks.append(dict(family=family, seed=seed, budget_bytes=budget,
                                       gain_bits_per_token=gain, threshold=.05, passed=gain >= .05))
    summary = dict(outcome=OUTCOMES[stage], panels=len(keys), rows=len(rows),
        scored_rows=sum(int(r['n']) > 0 for r in rows),
        activity_checks=checks, activity_passed=all(r['passed'] for r in checks) if checks else None,
        models=list(memory.MODELS), retrospective=stage == 'evaluate', snapshot_reads=0,
        no_statistical_inference=True, model_selection_on_target=False)
    atomic(run/'summary.json', summary)
    atomic(run/'environment.json', dict(python=sys.version, platform=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, workers=workers, command=sys.argv))
    clock.sample()
    status = dict(status='completed', active_seconds=clock.elapsed,
                  sampled_peak_rss_bytes=clock.peak, completed=len(keys), total=len(keys), workers_active=0)
    for name in ('progress.json', 'budget.json'):
        atomic(run/name, status)
    files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
    if sum(p.stat().st_size for p in files) > OUTPUT_LIMIT:
        raise RuntimeError('Final output ceiling exceeded')
    atomic(run/'manifest.json', dict(stage=stage, outcome=summary['outcome'], identity_sha256=token,
        completed_utc=datetime.now(timezone.utc).isoformat(),
        artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
    return summary


def execute(args, run):
    print('[inputs] Checking stage identities; synthetic mode never opens HSI artifacts', flush=True)
    identity = identity_for(args)
    if (run/'identity.json').exists() and read(run/'identity.json') != identity:
        raise ValueError('Run identity changed; preserve this directory')
    if (run/'manifest.json').exists():
        check_manifest(run)
        print('[verified complete] Completed work will not repeat', flush=True)
    else:
        atomic(run/'identity.json', identity)
        previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
        if not isinstance(previous, (float, int)) or not 0 <= previous < 86400:
            raise ValueError('Active-time budget exhausted or malformed')
        clock = RunBudget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
        tasks = tasks_for(run, identity, 86400-clock.elapsed)
        print(f'[start] B6b / {args.stage}; {len(identity["keys"])} panels; eight models / two budgets\n'
              f'Output: {run}\nResume: {command(args)}\n'
              f'[resume] {len(identity["keys"])-len(tasks)}/{len(identity["keys"])} verified; '
              f'workers {args.workers}; 20 GiB sampled aggregate RSS; 24 active h; 10 GiB output\n'
              'Interrupted panels restart; completed panels do not repeat. No snapshot reads.', flush=True)
        try:
            schedule(adapter.worker, tasks, args.workers, clock,
                     'synthetic controls' if args.stage == 'synthetic' else 'B23 fit / freeze' if args.stage == 'prepare' else 'B24 paired losses')
            summary = finalize(run, identity, clock, args.workers)
            print(f'[completed] {len(identity["keys"])}/{len(identity["keys"])} panels | '
                  f'{clock.elapsed/60:.1f} active min | peak RAM {clock.peak/2**20:.0f} MiB\n'
                  f'Outcome: {summary["outcome"]}', flush=True)
        except BaseException as exc:
            if not (run/'manifest.json').exists():
                atomic(run/'budget.json', dict(status='stopped', active_seconds=clock.elapsed,
                    sampled_peak_rss_bytes=clock.peak, error=repr(exc)))
                atomic(run/'progress.json', dict(status='stopped', error=repr(exc), workers_active=0))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print('[verify] Independent suffix oracle and complete paired loss accounting...', flush=True)
    reviewed = verifier.verify(run)
    review_path = run.with_name(run.name+'_review.json')
    if review_path.exists() and read(review_path) != reviewed:
        raise ValueError('Existing external review differs; preserve it')
    if not review_path.exists():
        atomic(review_path, reviewed)
    print(f'Independent review: {reviewed["status"]}; {reviewed["rows"]} rows\n'
          f'Manifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    summary = read(run/'summary.json')
    if args.stage == 'synthetic':
        print(f'Activity passed: {summary["activity_passed"]}; no HSI stage starts automatically.', flush=True)
        return 0 if summary['activity_passed'] else 2
    if args.stage == 'prepare':
        print('STOP: models frozen; evaluate separately; no tuning after B24 answers.', flush=True)
    return 0


def command(args):
    values = [sys.executable, Path(__file__).resolve(), '--stage', args.stage,
              '--run-dir', args.run_dir.resolve(), '--workers', args.workers]
    for name in ('synthetic_run', 'synthetic_manifest_sha256', 'prepared_run',
                 'prepared_manifest_sha256', 'source_run', 'old_prepared_run', 'old_evaluated_run'):
        value = getattr(args, name, None)
        if value is not None:
            values.extend(('--'+name.replace('_', '-'), value.resolve() if isinstance(value, Path) else value))
    values.append('--execute')
    return '& '+' '.join("'"+str(v).replace("'", "''")+"'" for v in values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--source-run', type=Path, default=SOURCE)
    parser.add_argument('--old-prepared-run', type=Path, default=OLD_PREPARED)
    parser.add_argument('--old-evaluated-run', type=Path, default=OLD_EVALUATED)
    parser.add_argument('--synthetic-run', type=Path)
    parser.add_argument('--synthetic-manifest-sha256')
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--prepared-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; stages are explicit')
    run = args.run_dir.resolve()
    for path in (args.source_run, args.old_prepared_run, args.old_evaluated_run, args.synthetic_run, args.prepared_run):
        if path is not None:
            path = path.resolve()
            if run == path or run in path.parents or path in run.parents:
                parser.error('Use separate non-nested input/output directories')
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        return execute(args, run)


if __name__ == '__main__':
    raise SystemExit(main())
