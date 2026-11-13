"""B6 saved B5 events: freeze B23 models, then evaluate B24 separately."""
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

from v2.predictive_growth import dependency_grammar_source as adapter
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B6_Source_Adapter_Design_v1.0.md'
AUTH = REPO.parent/'msgs/20261008T1551_iban_to-ariadna-grace-sofia_b6-source-adaptation-authorized.md'
B5_RUN = Path('D:/Iban/Projectes/HSI/results/hsi_v2/ordered_composition/B23_B24_20261007')
B5_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'
SYNTHETIC_RUN = REPO/'results/hsi_v2/dependency_grammar/synthetic_qa_20261008'
SYNTHETIC_SHA = 'B6F123BB089AF39109B9B535894F827D61E6EA23DC7E2218D5F63C8C21B9828F'
CODE = [Path(__file__), *[REPO/'v2/predictive_growth'/name for name in (
    'dependency_grammar_source.py', 'dependency_grammar.py', 'dependency_grammar_oracle.py', 'runtime.py')],
    REPO/'tests/test_dependency_grammar_source.py']
SECONDS, RSS_LIMIT, OUTPUT_LIMIT = 24*3600, 20*2**30, 1 << 30


def active_seconds():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


class RunBudget(Budget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = active_seconds()
        self.last_save = self.last_disk = 0.
        self.phases = {}

    @property
    def elapsed(self):
        return self.previous+active_seconds()-self.started

    def sample(self):
        rss = super().sample()
        now = time.monotonic()
        if now-self.last_save > 10:
            self.last_save = now
            atomic(self.run/'budget.json', dict(active_seconds=self.elapsed, sampled_peak_rss_bytes=self.peak))
        if now-self.last_disk > 30:
            self.last_disk = now
            size = 0
            for path in self.run.rglob('*'):
                try:
                    if path.is_file() and not path.name.endswith('.partial'):
                        size += path.stat().st_size
                except FileNotFoundError:
                    pass
            if size > OUTPUT_LIMIT:
                raise RuntimeError('Output ceiling reached; keep checkpoints; do not expand silently')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        rss, now = self.sample(), time.monotonic()
        if not force and now-self.last < 15:
            return
        self.last = now
        start = self.phases.setdefault((phase, phase_start), active_seconds())
        seconds = max(0., active_seconds()-start)
        rate = done/seconds if seconds else 0.
        eta = '0s' if done == total else 'unavailable: token counts/context costs vary'
        print(f'[{phase}] {done}/{total} panels | {self.elapsed/60:.1f} active min | '
              f'{rate:.3f} panels/s | ETA {eta} | RAM {rss/2**20:.0f} MiB '
              f'(peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(status='running', phase=phase, completed=done, total=total,
            active_seconds=self.elapsed, phase_seconds=seconds, panels_per_second=rate,
            eta_seconds=0 if done == total else None, eta_reason=None if done == total else eta,
            rss_bytes=rss, sampled_peak_rss_bytes=self.peak, workers_active=active)
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as stream:
            stream.write(adapter.core.canonical(event))


def synthetic_gate(root):
    root = Path(root).resolve()
    if sha(root/'manifest.json') != SYNTHETIC_SHA:
        raise ValueError('QA synthetic manifest differs')
    check_manifest(root)
    identity, summary = read(root/'identity.json'), read(root/'summary.json')
    if (identity.get('stage') != 'synthetic' or summary.get('passed') is not True
            or summary.get('predictors') != adapter.PREDICTORS or len(summary['checks']) != 12):
        raise ValueError('QA synthetic capability gate is not established')
    for name in ('dependency_grammar.py', 'dependency_grammar_oracle.py', 'runtime.py'):
        relative = 'v2/predictive_growth/'+name
        if identity['code'].get(relative) != sha(REPO/relative):
            raise ValueError(f'Synthetic core changed: {relative}')
    return dict(path=str(root), manifest_sha256=SYNTHETIC_SHA)


def checkpoint(folder, identity, binding, stage):
    folder = Path(folder)
    if not (folder/'checkpoint.json').exists():
        return None
    row = read(folder/'checkpoint.json')
    if (row.get('identity_sha256') != identity or row.get('binding') != binding
            or row.get('stage') != stage or row.get('payload_sha256') != digest(row.get('payload'))):
        raise ValueError(f'Changed/corrupt panel checkpoint: {folder}')
    actual = {p.name for p in folder.iterdir() if p.is_file()
              and p.name != 'checkpoint.json' and not p.name.endswith('.partial')}
    if actual != set(row['artifacts']):
        raise ValueError(f'Checkpoint inventory differs: {folder}')
    for name, expected in row['artifacts'].items():
        adapter.member(folder, dict(path=name, sha256=expected))
    return row


def worker(task):
    folder, binding, stage = Path(task['folder']), task['binding'], task['stage']
    if checkpoint(folder, task['identity'], binding, stage) is not None:
        return binding['key']
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=RSS_LIMIT)
    if stage == 'prepare':
        payload = adapter.train_panel(task['root'], binding, task['parent_identity'], folder, clock.sample)
    else:
        prepared = Path(task['prepared'])
        if sha(prepared/'checkpoint.json') != task['prepared_checkpoint_sha256']:
            raise ValueError('Prepared panel identity differs')
        if checkpoint(prepared, task['prepared_identity'], binding, 'prepare') is None:
            raise ValueError('Prepared panel is missing')
        payload = adapter.evaluate_panel(task['root'], binding, task['parent_identity'], prepared, folder, clock.sample)
    clock.sample()
    atomic(folder/'budget.json', dict(status='completed', active_seconds=clock.elapsed,
                                    sampled_peak_rss_bytes=clock.peak))
    files = [p for p in folder.iterdir() if p.is_file()
             and p.name != 'checkpoint.json' and not p.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(stage=stage, identity_sha256=task['identity'], binding=binding,
        payload=payload, payload_sha256=digest(payload), artifacts={p.name: sha(p) for p in files}))
    print(f'[checkpoint] {"B23 frozen" if stage == "prepare" else "B24 scored"}: {binding["key"]}', flush=True)
    return binding['key']


def code_identity():
    return {p.relative_to(REPO).as_posix(): sha(p) for p in CODE}


def freeze_identity(stage, source_root, source_sha, synthetic, prepared=None, prepared_sha=None):
    current = dict(schema_version=1, stage=stage, design_sha256=sha(SPEC), authorization_sha256=sha(AUTH),
        code=code_identity(), python=sys.version, numpy=np.__version__, numba=numba.__version__,
        synthetic=synthetic, predictors=adapter.PREDICTORS, budgets=list(adapter.core.BUDGETS),
        qs=list(adapter.core.QS), reference_seeds=list(range(1, 32)),
        seconds_ceiling=SECONDS, sampled_rss_ceiling_bytes=RSS_LIMIT, output_ceiling_bytes=OUTPUT_LIMIT,
        source_root=str(source_root), source_manifest_sha256=source_sha)
    if stage == 'prepare':
        parent = adapter.parent(source_root, source_sha)
        current.update(parent_identity=parent['identity_sha256'],
                       bindings=adapter.bindings(parent, adapter.registry()), target_payload_reads=0)
    else:
        if not prepared_sha or sha(prepared/'manifest.json') != prepared_sha:
            raise ValueError('Prepared manifest differs; use the command emitted by prepare')
        manifest = check_manifest(prepared)
        old = read(prepared/'identity.json')
        if (manifest.get('stage') != 'prepare' or manifest.get('outcome') != 'source-dependency-grammar-models-frozen'
                or manifest.get('identity_sha256') != digest(old) or old.get('stage') != 'prepare'):
            raise ValueError('Expected a complete frozen preparation')
        for k, value in current.items():
            if k != 'stage' and old.get(k) != value:
                raise ValueError(f'Prepared configuration/code changed: {k}')
        if [b['panel'] for b in old['bindings']] != adapter.registry():
            raise ValueError('Prepared panel domain differs')
        parent = adapter.parent(source_root, source_sha)
        if adapter.bindings(parent, adapter.registry()) != old['bindings']:
            raise ValueError('Frozen input bindings differ')
        current.update(bindings=old['bindings'], parent_identity=old['parent_identity'],
            prepared_root=str(prepared), prepared_manifest_sha256=prepared_sha,
            prepared_identity_sha256=digest(old))
    return current


def matrix_csv(payloads):
    fields = ['key', 'horizon', 'ell', 'phase_quarters', 'ownership', 'training_tokens', 'target_tokens',
        'budget_bytes', 'q', 'n', 'loss_M0', 'loss_M1', 'loss_MG', 'loss_QA', 'gain',
        'smoothing_gain', 'context_gain', 'retained_bytes', 'contexts', 'rules', 'runtime_table_bytes',
        'movable', 'distinct_arrangements', 'reference_context_empirically_flat', 'matched_context_answers',
        'scored_package_span_bits_min', 'scored_package_span_bits_max', 'literal_max_error']
    fields += [f'reference_{g}_{suffix}' for g in ('gain', 'smoothing_gain', 'context_gain')
               for suffix in ('min', 'median', 'max')]
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    for p in payloads:
        for row in p['rows']:
            values = {k: row[k] for k in fields if k in row}
            values.update(p['panel'], key=p['key'], training_tokens=p['training_tokens'],
                          target_tokens=p['target_tokens'])
            values.update({k: row['original'][k] for k in ('n', 'gain', 'smoothing_gain', 'context_gain')})
            values.update(zip(('loss_M0', 'loss_M1', 'loss_MG', 'loss_QA'), row['original']['losses'] or [None]*4))
            writer.writerow(values)
    return stream.getvalue().encode()


def command(stage, run, workers, source_root, source_sha, synthetic, prepared=None, prepared_sha=None):
    args = [sys.executable, Path(__file__), '--stage', stage, '--run-dir', run, '--workers', workers,
            '--b5-run', source_root, '--b5-manifest-sha256', source_sha, '--synthetic-run', synthetic, '--execute']
    if prepared is not None:
        args += ['--prepared-run', prepared, '--prepared-manifest-sha256', prepared_sha]
    return '& '+' '.join("'"+str(a).replace("'", "''")+"'" for a in args)


def locations(args):
    run, root, prepared = args.run_dir.resolve(), args.b5_run.resolve(), None
    if args.prepared_run is not None:
        prepared = args.prepared_run.resolve()
    inputs = [root, args.synthetic_run.resolve()]+([prepared] if prepared is not None else [])
    if any(run == p or run in p.parents or p in run.parents for p in inputs):
        raise ValueError('Use separate non-nested output and input directories')
    return run, root, prepared


def execute(args):
    run, root, prepared = locations(args)
    synthetic = synthetic_gate(args.synthetic_run)
    frozen = freeze_identity(args.stage, root, args.b5_manifest_sha256, synthetic,
                             prepared, args.prepared_manifest_sha256)
    token = digest(frozen)
    if (run/'identity.json').exists() and read(run/'identity.json') != frozen:
        raise ValueError('Run identity changed; preserve it and use a new directory')
    if (run/'manifest.json').exists():
        check_manifest(run)
        print(f'[verified complete] No panels repeated\nManifest SHA-256: {sha(run/"manifest.json")}')
        return
    atomic(run/'identity.json', frozen)
    old_budget = read(run/'budget.json') if (run/'budget.json').exists() else {}
    previous = old_budget.get('active_seconds', 0.)
    if not isinstance(previous, (int, float)) or not 0 <= previous < SECONDS:
        raise ValueError('Active-time ceiling reached or malformed budget record')
    clock = RunBudget(run, previous=previous, seconds=SECONDS, rss_limit=RSS_LIMIT)
    print(f'[start] B6 / {args.stage}; B23 -> B24; h16 main / h32 sensitivity; '
          f'{len(frozen["bindings"])} fixed panels; 4 predictors / 2 budgets / 4 package sizes', flush=True)
    print(f'Output: {run}\nStructured log: {run/"events.jsonl"}\n'
          f'Limits: {args.workers} workers; 20 GiB sampled aggregate RSS; 24 active h; 1 GiB output.', flush=True)
    print('Resume: '+command(args.stage, run, args.workers, root, args.b5_manifest_sha256,
                            args.synthetic_run.resolve(), prepared, args.prepared_manifest_sha256), flush=True)
    print('Verified panels resume; an interrupted panel restarts. No snapshot reads or source generation.', flush=True)
    try:
        tasks = []
        for binding in frozen['bindings']:
            clock.sample()
            depth = 23 if args.stage == 'prepare' else 24
            for name in (('receipt', 'events') if depth == 23 else ('receipt', 'events', 'lineage')):
                adapter.member(root, binding[f'B{depth}'][name])
            folder = run/'panels'/binding['key']
            if checkpoint(folder, token, binding, args.stage) is not None:
                continue
            task = dict(folder=str(folder), binding=binding, stage=args.stage, identity=token,
                        root=str(root), parent_identity=frozen['parent_identity'],
                        seconds=max(1., SECONDS-clock.elapsed))
            if prepared is not None:
                src = prepared/'panels'/binding['key']
                task.update(prepared=str(src), prepared_checkpoint_sha256=sha(src/'checkpoint.json'),
                            prepared_identity=frozen['prepared_identity_sha256'])
            tasks.append(task)
        total = len(frozen['bindings'])
        print(f'[resume] {total-len(tasks)}/{total} verified panels; {len(tasks)} pending', flush=True)
        phase = 'B23 grammar / freeze' if args.stage == 'prepare' else 'B24 causal scores / package references'
        schedule(worker, tasks, args.workers, clock, phase)
        payloads = [checkpoint(run/'panels'/b['key'], token, b, args.stage)['payload'] for b in frozen['bindings']]
        if args.stage == 'prepare':
            outcome = 'source-dependency-grammar-models-frozen'
            summary = dict(outcome=outcome, panels=total, models=2*total, target_payload_reads=0,
                           predictors=adapter.PREDICTORS, separate_evaluation_required=True)
        else:
            outcome = 'descriptive-source-dependency-grammar-transfer-completed'
            atomic(run/'matrix.csv', matrix_csv(payloads))
            summary = dict(outcome=outcome, panels=total, models=2*total, rows=8*total,
                scored_rows=sum(r['original']['n'] > 0 for p in payloads for r in p['rows']),
                predictors=adapter.PREDICTORS, no_statistical_inference=True,
                historical_exposure=True, independent_holdout=False, no_b25_prediction=True,
                copied_support_is_not_aligned_training_genealogy=True)
        atomic(run/'summary.json', summary)
        report = ('# B6 saved-event '+args.stage+'\n\nOutcome: '+outcome+'\n\n'
            'Historically exposed, copy-related B23/B24 backtest; no independent holdout.\n'
            'Losses/gaps are bits per scored dependency token, not original source bits.\n'
            'QA is a matched-smoothing ablation, not a context-free law.\n'
            'Package references are descriptive and do not preserve every larger copy.\n'
            'Copy categories certify support regions, not matching ancestral training occurrences.\n'
            'No p-values, significance, Holm, FWER, infinite fractal or physical claims.\n')
        atomic(run/'report.md', report.encode())
        atomic(run/'environment.json', dict(python=sys.version, numpy=np.__version__, numba=numba.__version__,
                                            platform=platform.platform(), workers=args.workers, command=sys.argv))
        for name in ('progress.json', 'budget.json'):
            atomic(run/name, dict(status='completed', completed=total, total=total,
                active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
        if sum(p.stat().st_size for p in files) > OUTPUT_LIMIT:
            raise RuntimeError('Final output ceiling exceeded; keep all checkpoints')
        atomic(run/'manifest.json', dict(schema_version=1, stage=args.stage, outcome=outcome,
            identity_sha256=token, artifacts={p.relative_to(run).as_posix(): sha(p) for p in files},
            completed_utc=datetime.now(timezone.utc).isoformat()))
        check_manifest(run)
        print(f'[completed] {total}/{total} panels | {clock.elapsed/60:.1f} active min | '
              f'peak sampled RAM {clock.peak/2**20:.0f} MiB\nOutcome: {outcome}\n'
              f'Manifest SHA-256: {sha(run/"manifest.json")}', flush=True)
        if args.stage == 'prepare':
            print('STOP: models frozen. Evaluate separately; do not tune after opening B24 answers.', flush=True)
            print('Next PowerShell command: '+command('evaluate', run.with_name(run.name+'_evaluate'),
                args.workers, root, args.b5_manifest_sha256, args.synthetic_run.resolve(),
                run, sha(run/'manifest.json')), flush=True)
    except BaseException as exc:
        if not (run/'manifest.json').exists():
            for name in ('progress.json', 'budget.json'):
                atomic(run/name, dict(status='stopped', reason=repr(exc), active_seconds=clock.elapsed,
                                      sampled_peak_rss_bytes=clock.peak, workers_active=0))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--b5-run', type=Path, default=B5_RUN)
    parser.add_argument('--b5-manifest-sha256', default=B5_SHA)
    parser.add_argument('--synthetic-run', type=Path, default=SYNTHETIC_RUN)
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--prepared-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; production is launched explicitly by Iban')
    if (args.stage == 'evaluate') != (args.prepared_run is not None and args.prepared_manifest_sha256 is not None):
        parser.error('Evaluate requires --prepared-run and --prepared-manifest-sha256; prepare accepts neither')
    if args.stage == 'prepare' and (args.prepared_run is not None or args.prepared_manifest_sha256 is not None):
        parser.error('Prepare accepts no target/evaluation configuration')
    run, _, _ = locations(args)
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        execute(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
