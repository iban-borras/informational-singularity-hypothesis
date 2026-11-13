"""B6f source-adapter fixtures, B23 freeze, B24 analysis and independent replay."""
import argparse
import csv
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import platform
import sys
import time

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numba
import numpy as np

from hsi_v2_b_dependency_grammar_source import active_seconds
from v2.predictive_growth import dependency_grammar_source as events
from v2.predictive_growth import lineage_reorganisation_source as source
from v2.predictive_growth import lineage_reorganisation_source_verify as oracle
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
BASE = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
SOURCE_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'
MODELS_SHA = '2ABEC938D928E1B75901DC9656D69FF6D4E6B3042DA67A7786C92116D4534834'
BANK_SHA = '584C7EF094404059C5E9723DE248568E68907E2B83B51A07314AD1059FF6527A'
REVIEW_SHA = 'DB7622D302D42C21BA7B6CCF5F9CE5C20593B01D0C7258DDCBA1D0AE087472BC'
SCOPE = REPO.parent/'docs/HSI_v2_B6f_Source_Adapter_Scope_20261016.md'
SCOPE_SHA = '4282E7F663DA7229A8DC246EC216898B63DA5F8D56646AD8883AABED9D406DA0'
AUTH = REPO.parent/'msgs/20261016T0100_iban_to-ariadna_b6f-source-implementation.md'
CODE = [Path(__file__), REPO/'tests/test_lineage_reorganisation_source.py', *[
    REPO/'v2/predictive_growth'/name for name in ('lineage_reorganisation_source.py',
    'lineage_reorganisation_source_verify.py', 'lineage_reorganisation.py',
    'lineage_reorganisation_verify.py', 'dependency_grammar_source.py', 'finite_memory.py',
    'dependency_grammar.py', 'ordered_composition.py', 'operation_state.py', 'runtime.py')],
    REPO/'hsi_v2_b_dependency_grammar_source.py']
OUTCOMES = dict(fixtures='synthetic-source-lineage-bridge-capabilities-measured',
    prepare='source-lineage-reorganisation-states-frozen', analyse='descriptive-source-lineage-reorganisation-completed')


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
        try:
            rss = super().sample()
        except RuntimeError as exc:
            reason = (f'Active time limit reached: {self.elapsed/3600:.2f}/{self.seconds/3600:.2f} h'
                      if self.elapsed > self.seconds else f'Sampled aggregate RAM limit reached: {self.peak/2**30:.2f} GiB')
            raise RuntimeError(reason+'; preserve checkpoints, no silent budget expansion') from exc
        now = time.monotonic()
        if now-self.last_save >= 15:
            self.last_save = now
            atomic(self.run/'budget.json', dict(active_seconds=self.elapsed, sampled_peak_rss_bytes=self.peak))
        if now-self.last_disk >= 30:
            self.last_disk, size = now, 0
            for p in self.run.rglob('*'):
                try:
                    if p.is_file(): size += p.stat().st_size
                except FileNotFoundError:
                    pass
            if size > 20*2**30:
                raise RuntimeError('20 GiB output ceiling reached; preserve checkpoints')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        now = time.monotonic()
        if not force and now-self.last < 15:
            return
        rss = self.sample()
        self.last = now
        start = self.phases.setdefault((phase, phase_start), active_seconds())
        elapsed = active_seconds()-start
        eta = elapsed*(total-done)/done if done else None
        text = '0s' if done == total else f'~{eta/60:.1f} min tentative' if eta is not None else 'unavailable: first task pending'
        print(f'[{phase}] {done}/{total} cells | {self.elapsed/60:.1f} active min | '
              f'ETA {text} | RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(phase=phase, completed=done, total=total, active_seconds=self.elapsed,
            phase_seconds=elapsed, eta_seconds=eta, rss_bytes=rss, sampled_peak_rss_bytes=self.peak,
            workers_active=active, status='running')
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as stream: stream.write(canonical(event))


def code_identity():
    if sha(SCOPE) != SCOPE_SHA:
        raise ValueError('Source-adapter scope differs')
    return dict(code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
                scope_sha256=SCOPE_SHA, authorization_sha256=sha(AUTH),
                python=sys.version, numpy=np.__version__, numba=numba.__version__)


def identity(args):
    result = dict(schema_version=1, stage=args.stage, **code_identity(), snapshot_reads=0,
        retrospective=True, descriptive_only=True, max_workers=4, sampled_rss_ceiling_bytes=20*2**30,
        output_ceiling_bytes=20*2**30, active_seconds_ceiling=86400)
    if args.stage == 'fixtures':
        return dict(result, synthetic_only=True, tasks=[dict(key=k, kind=k) for k in source.FIXTURES])
    if not (args.fixtures_run and args.fixtures_manifest_sha256 and args.fixtures_review and args.code_audit and args.code_audit_sha256):
        raise ValueError('Provide verified adapter fixtures and the new source-code audit before HSI stages')
    bank = BASE/'lineage_reorganisation/synthetic_20261014'
    if sha(bank/'manifest.json') != BANK_SHA or sha(bank.with_name(bank.name+'_review.json')) != REVIEW_SHA:
        raise ValueError('Original B6f bank/review metadata differ; no bank regeneration is permitted')
    result.update(base_bank_manifest_sha256=BANK_SHA, base_bank_review_sha256=REVIEW_SHA)
    fm = oracle.literal.inventory(args.fixtures_run, args.fixtures_manifest_sha256.upper())
    fi = read(args.fixtures_run/'identity.json')
    review = read(args.fixtures_review)
    if (fi['stage'] != 'fixtures' or fi['code'] != result['code'] or fm['identity_sha256'] != digest(fi)
            or review.get('status') != 'verified' or review['manifest_sha256'] != sha(args.fixtures_run/'manifest.json')):
        raise ValueError('Adapter fixture/code verification differs')
    if sha(args.code_audit) != args.code_audit_sha256.upper():
        raise ValueError('Source-code audit identity differs')
    audit = args.code_audit.read_text(encoding='utf-8').upper()
    for name in ('hsi_v2_b_lineage_reorganisation_source.py', 'tests/test_lineage_reorganisation_source.py',
                 'v2/predictive_growth/lineage_reorganisation_source.py', 'v2/predictive_growth/lineage_reorganisation_source_verify.py'):
        if result['code'][name] not in audit:
            raise ValueError('Source-code audit must identify each of the four new files: '+name)
    parent = events.parent(args.source_run, SOURCE_SHA)
    if sha(args.models_run/'manifest.json') != MODELS_SHA:
        raise ValueError('Frozen B23 model manifest differs')
    mm, mi = read(args.models_run/'manifest.json'), read(args.models_run/'identity.json')
    if (mm['identity_sha256'] != digest(mi) or mi['source_manifest_sha256'] != SOURCE_SHA
            or mi['parent_identity'] != parent['identity_sha256']):
        raise ValueError('Frozen model/source chain differs')
    bindings = {b['key']: b for b in events.bindings(parent, events.registry())}
    if list(bindings.values()) != mi['bindings']:
        raise ValueError('Frozen model panel bindings differ')
    tasks = []
    for cell in source.cells():
        bb = [bindings[events.panel_key(source.panel(cell, f))] for f in (cell['low'], cell['high'])]
        model_records = {}
        for view, b in zip(('low', 'high'), bb):
            for model in source.MODELS:
                for budget in source.BUDGETS:
                    name = f'panels/{b["key"]}/{model}-{budget}.json'
                    if name not in mm['artifacts']:
                        raise ValueError('Frozen model artifact is missing: '+name)
                    model_records[f'{view}-{model}-{budget}'] = dict(path=name, sha256=mm['artifacts'][name])
        tasks.append(dict(key=source.cell_key(cell), cell=cell, bindings=bb, model_records=model_records))
    result.update(tasks=tasks, source=str(args.source_run.resolve()), models=str(args.models_run.resolve()),
        parent_identity=parent['identity_sha256'], source_manifest_sha256=SOURCE_SHA, models_manifest_sha256=MODELS_SHA,
        fixtures_manifest_sha256=fm and sha(args.fixtures_run/'manifest.json'),
        fixtures_review_sha256=sha(args.fixtures_review), code_audit_sha256=sha(args.code_audit), synthetic_only=False)
    if args.stage == 'analyse':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('Provide the completed source prepare run and its manifest')
        pm = oracle.literal.inventory(args.prepared_run, args.prepared_manifest_sha256.upper())
        pi = read(args.prepared_run/'identity.json')
        if (pi['stage'] != 'prepare' or pi['code'] != result['code'] or pm['identity_sha256'] != digest(pi)
                or pi['tasks'] != tasks or pi['fixtures_manifest_sha256'] != result['fixtures_manifest_sha256']):
            raise ValueError('Frozen prepare identity/domain differs')
        result.update(prepared=str(args.prepared_run.resolve()), prepared_identity=digest(pi),
                      prepared_manifest_sha256=sha(args.prepared_run/'manifest.json'))
    return result


def command(args, stage=None):
    values = [sys.executable, Path(__file__).resolve(), '--stage', stage or args.stage, '--run-dir', args.run_dir.resolve()]
    for name in ('source_run', 'models_run', 'fixtures_run', 'fixtures_manifest_sha256', 'fixtures_review',
                 'code_audit', 'code_audit_sha256', 'prepared_run', 'prepared_manifest_sha256', 'manifest_sha256', 'report'):
        value = getattr(args, name, None)
        if value is not None: values += ['--'+name.replace('_', '-'), value]
    if (stage or args.stage) != 'verify': values += ['--workers', args.workers]
    return '& '+' '.join('"'+str(v).replace('`', '``').replace('"', '`"').replace('$', '`$')+'"'
                        for v in (*values, '--execute'))


def write_csv(path, rows):
    stream = io.StringIO(newline='')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue().encode('utf-8'))


def run(args):
    run = args.run_dir.resolve()
    current = identity(args)
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Use a new directory or an identified source-adapter run')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != current:
            raise ValueError('Run identity differs; preserve it and use a new directory')
        if (run/'manifest.json').exists():
            check_manifest(run)
            print('[verified complete] Immutable run unchanged', flush=True)
        else:
            atomic(run/'identity.json', current)
            previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
            clock = RunBudget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
            print(f'[start] B6f source adapter / {args.stage}; {len(current["tasks"])} cells\nOutput: {run}\n'
                  f'Limits: {args.workers} workers, 20 GiB sampled aggregate RSS, 24 active h, 20 GiB outputs\n'
                  f'Resume: {command(args)}\nCompleted checkpoints resume; interrupted cells restart. No snapshot reads.', flush=True)
            pending = []
            for task in current['tasks']:
                folder = run/'cells'/task['key']
                if source.checkpoint(folder, digest(current), args.stage, task['key']) is None:
                    pending.append(dict(task, stage=args.stage, folder=str(folder), identity=digest(current),
                        source=current.get('source'), models=current.get('models'), parent_identity=current.get('parent_identity'),
                        prepared=current.get('prepared'), prepared_identity=current.get('prepared_identity'), seconds=86400-clock.elapsed))
            print(f'[resume] {len(current["tasks"])-len(pending)}/{len(current["tasks"])} verified cell checkpoints', flush=True)
            try:
                schedule(source.worker, pending, args.workers, clock, args.stage)
                payloads = [source.checkpoint(run/'cells'/t['key'], digest(current), args.stage, t['key']) for t in current['tasks']]
                order_rows = sum(p['order_rows'] for p in payloads)
                if args.stage != 'prepare':
                    flat = []
                    for task in current['tasks']:
                        r = read(run/'cells'/task['key']/'result.json')
                        for row in r['order_rows']:
                            for ch, fields in row['channels'].items():
                                flat.append(dict(cell=task['key'], view=row['view'], model=row['model'], budget=row['budget'],
                                    weighting=row['weighting'], channel=ch, origins=row['origin_count'], distinct_maps=row['distinct_maps'],
                                    unknown_edges=row['unknown_edges'], censored_images=row['censored_images'],
                                    observed_delta=fields['observed_delta'], double_contrast=fields['double_contrast'],
                                    limited=fields['limited'], metric_flat=fields['metric_flat'], status=fields['status']))
                    write_csv(run/'order_summary.csv', flat)
                summary = dict(outcome=OUTCOMES[args.stage], completed=len(payloads), order_rows=order_rows,
                    synthetic_only=args.stage == 'fixtures', descriptive_only=True, snapshot_reads=0)
                atomic(run/'summary.json', summary)
                final = dict(status='completed', completed=len(payloads), total=len(payloads),
                    active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0)
                atomic(run/'budget.json', final)
                atomic(run/'progress.json', final)
                atomic(run/'environment.json', dict(platform=platform.platform(), command=sys.argv))
                artifacts = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
                if sum(p.stat().st_size for p in artifacts) > 20*2**30 or any(p.name.endswith('.partial') for p in artifacts):
                    raise RuntimeError('Output ceiling or unfinished temporary; preserve run')
                atomic(run/'manifest.json', dict(stage=args.stage, identity_sha256=digest(current),
                    outcome=OUTCOMES[args.stage], completed_utc=datetime.now(timezone.utc).isoformat(),
                    artifacts={p.relative_to(run).as_posix(): sha(p) for p in artifacts}))
                print(f'[completed] {len(payloads)}/{len(payloads)} cells | {clock.elapsed/60:.1f} active min | peak RAM {clock.peak/2**20:.0f} MiB', flush=True)
            except BaseException as exc:
                stopped = dict(status='stopped', error=repr(exc), active_seconds=clock.elapsed,
                               sampled_peak_rss_bytes=clock.peak, workers_active=0)
                atomic(run/'budget.json', stopped)
                atomic(run/'progress.json', stopped)
                print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
                raise
    print(f'Outcome: {OUTCOMES[args.stage]}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    if args.stage == 'fixtures':
        print('STOP: verify adapter fixtures separately; no HSI stage follows.\n'+command(args, 'verify'), flush=True)
    elif args.stage == 'prepare':
        print('STOP: source states frozen; analyse separately; no tuning after B24 answers.', flush=True)
    else:
        print('STOP: run independent verify separately; descriptive results only.', flush=True)
    return 0


def verify(args):
    run = args.run_dir.resolve()
    manifest = oracle.literal.inventory(run, args.manifest_sha256)
    value = read(run/'identity.json')
    if (any(value.get(k) != v for k, v in code_identity().items()) or manifest['identity_sha256'] != digest(value)
            or value['stage'] not in ('fixtures', 'prepare', 'analyse')):
        raise ValueError('Independent source verification identity differs')
    oracle.domain(value)
    if value['stage'] == 'analyse':
        oracle.literal.inventory(value['prepared'], value['prepared_manifest_sha256'])
    report = (args.report or run.with_name(run.name+'_review.json')).resolve()
    if report == run or run in report.parents:
        raise ValueError('Independent report must be outside immutable run')
    work = run.with_name(run.name+'_verification')
    work.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(work, seconds=86400, rss_limit=20*2**30)
    checks = []
    with lock(work):
        for i, t in enumerate(value['tasks'], 1):
            folder = run/'cells'/t['key']
            print(f'[verify cell] {i}/{len(value["tasks"])} | {t["key"]}', flush=True)
            def guard():
                clock.show('independent source replay', i-1, len(value['tasks']), 1, clock.started)
            checked = oracle.verify_cell(folder, value, t, guard)
            oracle.check_receipt(folder, value, t, checked)
            checks.append(dict(key=t['key'], **checked))
            clock.show('independent source replay', i, len(value['tasks']), 1, clock.started, True)
        result = dict(status='verified', manifest_sha256=sha(run/'manifest.json'), identity_sha256=digest(value),
            stage=value['stage'], cells=len(checks), order_rows=sum(c.get('order_rows', 0) for c in checks),
            reference_pairs=sum(c.get('reference_pairs', 0) for c in checks), checks=checks,
            synthetic_only=value['stage'] == 'fixtures', snapshot_reads=0, descriptive_only=True)
        summary = read(run/'summary.json')
        if summary['completed'] != len(checks) or summary['order_rows'] != result['order_rows'] or summary['snapshot_reads'] != 0:
            raise ValueError('Independent whole-run totals differ')
        if report.exists():
            if read(report) != result: raise ValueError('Existing review differs; never overwrite it')
        else: atomic(report, result)
        atomic(work/'progress.json', dict(status='completed', completed=len(checks), total=len(checks),
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
    print(f'Independent review: verified; {result["cells"]} cells; {result["order_rows"]} order rows\nReport: {report}\n'
          'STOP: no stage starts automatically; keep the source-adapter review and permission gates.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('fixtures', 'prepare', 'analyse', 'verify'))
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--source-run', type=Path, default=BASE/'ordered_composition/B23_B24_20261007')
    parser.add_argument('--models-run', type=Path, default=BASE/'finite_memory/B23_B24_prepare_20261009')
    for name in ('fixtures-run', 'fixtures-review', 'code-audit', 'prepared-run', 'report'):
        parser.add_argument('--'+name, type=Path)
    for name in ('fixtures-manifest-sha256', 'code-audit-sha256', 'prepared-manifest-sha256', 'manifest-sha256'):
        parser.add_argument('--'+name)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run only; no files or HSI inputs opened.\n'+command(args))
        return 0
    return verify(args) if args.stage == 'verify' else run(args)


if __name__ == '__main__':
    raise SystemExit(main())
