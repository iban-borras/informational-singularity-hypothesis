"""B6g retained B23/B24: prepare, analyse, then independent verify (separate)."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np
import psutil

import numba
from v2.predictive_growth import dependency_grammar_source as saved
from v2.predictive_growth import lineage_reorganisation_source as old
from v2.predictive_growth import transformed_order_pipeline as pipeline
from v2.predictive_growth import transformed_order_source as source
from v2.predictive_growth.runtime import Budget, atomic, canonical, digest, lock, read, schedule, sha


ROOT = Path(__file__).resolve().parent
BASE = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
AUTH = ROOT.parent/'msgs/20261017T2103_iban_to-ariadna_b6g-implementation-go.md'
PLAN = ROOT.parent/'docs/HSI_v2_B6g_Transformed_Order_Implementation_Plan_v0.1.md'
B5_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'
MODEL_SHA = '2ABEC938D928E1B75901DC9656D69FF6D4E6B3042DA67A7786C92116D4534834'
PROV_SHA = '19A1321DE3DFCD1219D390D531003871EBBA24CA1F25EA70253CF4C4AD7E7858'
BANK_SHA = '5DF8F2D75B83F1F00FCD1939B54FE636D34DC3547AF83B8780539CC0700D628E'
BANK_REVIEW_SHA = 'EF91FA571350CDE338A7E6CBE4EE074EF89DEEC41AF3EA9ABE035142B675F945'
CODE = ('hsi_v2_b_transformed_order_source.py',
        'tests/test_transformed_order_source.py', 'tests/test_transformed_order_pipeline.py',
        *('v2/predictive_growth/'+n+'.py' for n in ('transformed_order_source', 'transformed_order_pipeline',
        'transformed_order_source_verify', 'transformed_order', 'transformed_order_verify',
        'source_provenance_verify', 'dependency_grammar_source', 'dependency_grammar',
        'lineage_reorganisation', 'lineage_reorganisation_source', 'lineage_reorganisation_source_verify',
        'lineage_reorganisation_verify', 'finite_memory', 'operation_state', 'operation_state_graph',
        'ordered_provenance', 'interval_provenance_oracle', 'ordered_provenance_oracle',
        'dependency_grammar_oracle', 'runtime')))
LIMITS = dict(aggregate_rss_bytes=20 << 30, worker_rss_bytes=4 << 30, active_seconds=86400,
              output_bytes=20 << 30, query_batch_states=1_000_000, max_workers=4)
_ARENA = None
_ARENA_KEY = None


def active_seconds():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


def checked(root, name, expected, ceiling=64 << 20):
    root = Path(root).resolve()
    p = (root/name).resolve()
    if root not in p.parents or not p.is_file() or p.stat().st_size > ceiling or sha(p) != expected:
        raise ValueError('B6g input path/size/identity differs: '+str(p))
    return p


def manifest(root, expected):
    return read(checked(root, 'manifest.json', expected, 8 << 20))


def identity(args):
    bank = manifest(args.synthetic_run, BANK_SHA)
    review_path = args.synthetic_run.with_name(args.synthetic_run.name+'_review.json')
    if sha(review_path) != BANK_REVIEW_SHA:
        raise ValueError('B6g corrected synthetic review differs')
    review = read(review_path)
    matrix = read(checked(args.synthetic_run, 'capability_matrix.json', bank['artifacts']['capability_matrix.json']))
    bi = read(checked(args.synthetic_run, 'identity.json', bank['artifacts']['identity.json']))
    if (review.get('status') != 'verified' or review.get('manifest_sha256') != BANK_SHA
            or not matrix.get('activity_passed') or any(sha(ROOT/k) != v for k, v in bi['code'].items())):
        raise ValueError('B6g corrected bank/code capability gate differs')
    pm = manifest(args.provenance_run, PROV_SHA)
    binding = read(checked(args.provenance_run, 'bindings.json', pm['artifacts']['bindings.json']))
    if binding['source'] != 1 or binding['total'] != 81 or len(binding['frames']) != 36:
        raise ValueError('B6g retained source binding domain differs')
    bm = saved.parent(args.source_run, B5_SHA)
    mm = manifest(args.models_run, MODEL_SHA)
    mi = read(checked(args.models_run, 'identity.json', mm['artifacts']['identity.json']))
    bindings = saved.bindings(bm, saved.registry())
    if (mi['parent_identity'] != bm['identity_sha256'] or mi['source_manifest_sha256'] != B5_SHA
            or mi['bindings'] != bindings):
        raise ValueError('B6g frozen model/source binding differs')
    models = {}
    for b in bindings:
        records = {}
        for m in old.MODELS:
            for budget in old.BUDGETS:
                name = f'panels/{b["key"]}/{m}-{budget}.json'
                records[f'{m}-{budget}'] = dict(path=name, sha256=mm['artifacts'][name])
        models[b['key']] = records
    return dict(schema='hsi-b6g-source-execution-v1', stage=args.stage,
        code={n: sha(ROOT/n) for n in CODE}, authorization_sha256=sha(AUTH), plan_sha256=sha(PLAN),
        python=sys.version, numpy=np.__version__, numba=numba.__version__, platform=platform.platform(),
        limits=LIMITS, source_run=str(args.source_run.resolve()), source_manifest_sha256=B5_SHA,
        parent_identity=bm['identity_sha256'], models_run=str(args.models_run.resolve()), model_manifest_sha256=MODEL_SHA,
        provenance_run=str(args.provenance_run.resolve()), provenance_manifest_sha256=PROV_SHA,
        arena_sha256=pm['artifacts']['arena.json'], views=[binding['source'], binding['total']],
        construction_frame_cuts=sorted({x for f in binding['frames'] for x in (f['start_char'], f['stop_char'])})[:-1],
        synthetic_run=str(args.synthetic_run.resolve()), bank_manifest_sha256=BANK_SHA, bank_review_sha256=BANK_REVIEW_SHA,
        bindings=bindings, model_records=models, cells=old.cells(),
        widths=sorted({4*(1 << c['high']) for c in old.cells()}),
        snapshot_payload_reads=0, retrospective=True, descriptive_only=True,
        prepared_run=str(args.prepared_run.resolve()) if args.prepared_run else None,
        prepared_manifest_sha256=args.prepared_manifest_sha256)


class RunBudget(Budget):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.started = active_seconds()
        self.saved = self.disk_checked = 0.
        self.phase_starts = {}

    @property
    def elapsed(self):
        return self.previous+active_seconds()-self.started

    def sample(self):
        try:
            rss = super().sample()
        except RuntimeError as exc:
            reason = (f'active time {self.elapsed/3600:.2f}/{self.seconds/3600:.2f} h'
                      if self.elapsed > self.seconds else f'sampled RAM {self.peak/2**30:.2f}/{self.rss_limit/2**30:.2f} GiB')
            raise RuntimeError('B6g resource ceiling: '+reason+'; preserve checkpoints, no silent expansion') from exc
        for child in psutil.Process().children(recursive=True):
            try:
                if child.memory_info().rss > LIMITS['worker_rss_bytes']:
                    raise RuntimeError('B6g worker RAM ceiling reached; preserve checkpoints')
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        now = time.monotonic()
        if now-self.saved > 10:
            self.saved = now
            atomic(self.run/'runtime/clock.json', dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
        if now-self.disk_checked > 30:
            self.disk_checked, total = now, 0
            for p in self.run.rglob('*'):
                try:
                    if p.is_file():
                        total += p.stat().st_size
                except FileNotFoundError:
                    pass
                except PermissionError:
                    if p.name.endswith('.partial') or 'runtime' in p.relative_to(self.run).parts:
                        continue
                    raise
            if total > LIMITS['output_bytes']:
                raise RuntimeError('B6g output ceiling reached; preserve checkpoints')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        now = time.monotonic()
        if not force and now-self.last < 15:
            return
        self.last = now
        rss = self.sample()
        start = self.phase_starts.setdefault(phase, active_seconds())
        elapsed = active_seconds()-start
        speed = done/elapsed if elapsed > 0 else 0.
        eta = (total-done)/speed if speed else None
        txt = '0 min' if done == total else f'~{eta/60:.1f} min tentative' if eta is not None else 'unavailable: first complete job pending'
        print(f'[{phase}] {done}/{total} jobs | {self.elapsed/60:.1f} active min | '
              f'{speed:.3f} jobs/s | ETA {txt} | RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(phase=phase, completed=done, total=total, active_seconds=self.elapsed,
            phase_seconds=elapsed, throughput=speed, eta_seconds=eta, sampled_rss_bytes=rss,
            peak_rss_bytes=self.peak, workers=active, status='running')
        atomic(self.run/'runtime/progress.json', event)
        with (self.run/'runtime/events.jsonl').open('ab') as out:
            out.write(canonical(event))


def task_guard(clock):
    previous = [0.]
    def guard():
        now = time.monotonic()
        if now-previous[0] >= .25:
            clock.sample()
            previous[0] = now
    return guard


def arena_for(value, guard):
    global _ARENA, _ARENA_KEY
    key = value['provenance_run'], value['arena_sha256']
    if key != _ARENA_KEY:
        _ARENA = None
        gc.collect()
        path = checked(value['provenance_run'], 'arena.json', value['arena_sha256'], source.MAX_BYTES)
        _ARENA = source.Arena(path.read_bytes(), guard)
        _ARENA_KEY = key
    return _ARENA


def seal(folder, identity_sha, task, names):
    payload = dict(identity_sha256=identity_sha, task=task,
                   artifacts={n: sha(folder/n) for n in names})
    atomic(folder/'checkpoint.json', payload)


def checkpoint(folder, identity_sha, task):
    path = folder/'checkpoint.json'
    if not path.exists():
        return False
    value = read(path)
    if value['identity_sha256'] != identity_sha or value['task'] != task:
        raise ValueError('B6g checkpoint identity differs; use a fresh run')
    for name, expected in value['artifacts'].items():
        checked(folder, name, expected, 512 << 20)
    return True


def panel_arrays(run, key):
    with np.load(run/'panels'/key/'bound.npz', allow_pickle=False) as f:
        return {n: f[n] for n in f.files}


def worker(task):
    value, run, kind, key = task['value'], Path(task['run']), task['kind'], task['key']
    folder = run/kind/key
    folder.mkdir(parents=True, exist_ok=True)
    marker = dict(kind=kind, key=key)
    if checkpoint(folder, digest(value), marker):
        return key
    clock = RunBudget(folder, seconds=LIMITS['active_seconds'], rss_limit=LIMITS['worker_rss_bytes'])
    guard = task_guard(clock)
    names = []
    if kind == 'geometry':
        a = arena_for(value, guard)
        result = pipeline.geometry(a, task['view'], task['width'], guard)
        atomic(folder/'geometry.json', result)
        names = ['geometry.json']
    elif kind == 'panels':
        a = arena_for(value, guard)
        b = task['binding']
        events, meta = [], []
        for depth, view in zip((23, 24), value['views']):
            e, p, _ = saved.load_events(value['source_run'], b, depth, value['parent_identity'])
            if p['source_chars'] != a.size(view) or p['source_bits'] != a.rank(view, a.size(view)):
                raise ValueError('B6g saved events and retained arena lengths differ')
            events.append(e); meta.append(p)
        record, arrays, words = pipeline.panel_binding(a, value['views'], events, b['panel']['ell'], guard,
                                                      cuts=value['construction_frame_cuts'])
        atomic(folder/'binding.json', dict(record, binding=b, meta=meta))
        old.save_arrays(folder/'bound.npz', arrays)
        atomic(folder/'words.json', words)
        for model, rec in value['model_records'][key].items():
            state = read(saved.member(value['models_run'], rec, 1 << 20))
            old.core.memory.validate(state)
            base = old.core.memory.base(saved.event_tokens(events[0], b['panel']['ell']))
            if state['unigram'] != base['unigram'] or state['transitions'] != base['transitions']:
                raise ValueError('B6g frozen predictor/source base differs')
            if any(len(c['word']) != int(model[1]) for c in state['contexts']):
                raise ValueError('B6g frozen model context order differs')
            atomic(folder/(model+'.json'), state)
            names.append(model+'.json')
        names += ['binding.json', 'bound.npz', 'words.json']
    elif kind == 'cells':
        cell = task['cell']
        if value['stage'] == 'prepare':
            geometry = [read(run/'geometry'/f'v{v}-w{4*(1 << cell["high"])}'/'geometry.json') for v in value['views']]
            bindings = {b['key']: b for b in value['bindings']}
            events, tokens, matches = [[], []], [[], []], []
            for f in (cell['low'], cell['high']):
                b = bindings[saved.panel_key(old.panel(cell, f))]
                for track, depth in enumerate((23, 24)):
                    e, _, _ = saved.load_events(value['source_run'], b, depth, value['parent_identity'])
                    events[track].append(e)
                    tokens[track].append(saved.event_tokens(e, 1 << f))
                matches.append(panel_arrays(run, b['key'])['matches'])
            result = pipeline.prepare_cell(cell, geometry, events, tokens, matches, guard)
            atomic(folder/'prepared.json', result)
            names = ['prepared.json']
        else:
            prep = Path(value['prepared_run'])
            prepared = read(prep/'cells'/key/'prepared.json')
            models = {}
            for view, f in zip(('low', 'high'), (cell['low'], cell['high'])):
                panel = saved.panel_key(old.panel(cell, f))
                for m in old.MODELS:
                    for budget in old.BUDGETS:
                        models[f'{view}-{m}-{budget}'] = read(prep/'panels'/panel/f'{m}-{budget}.json')
            atomic(folder/'analysis.json', pipeline.score_cell(prepared, models, guard))
            names = ['analysis.json']
    else:
        raise ValueError('B6g unknown worker stage')
    clock.sample()
    atomic(folder/'cost.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
    seal(folder, digest(value), marker, names+['cost.json'])
    return key


def inventory(run, expected):
    value = manifest(run, expected)
    for name, h in value['artifacts'].items():
        checked(run, name, h, 512 << 20)
    return value


def command(stage, run, prepared=None, expected=None):
    parts = [sys.executable, str(Path(__file__).resolve()), '--stage', stage, '--run-dir', str(run)]
    if prepared:
        parts += ['--prepared-run', str(prepared), '--prepared-manifest-sha256', expected]
    if stage == 'verify' and expected:
        parts += ['--manifest-sha256', expected]
    parts += ['--workers', '4', '--execute']
    return '& '+' '.join('"'+str(p)+'"' for p in parts)


def run_stage(args):
    run = args.run_dir.resolve()
    value = identity(args)
    if args.stage == 'analyse':
        if not args.prepared_run or not args.prepared_manifest_sha256:
            raise ValueError('B6g analyse requires the separately frozen prepare manifest')
        pm = inventory(args.prepared_run, args.prepared_manifest_sha256)
        pi = read(args.prepared_run/'identity.json')
        if (pm['outcome'] != 'source-transformed-order-descriptors-frozen' or pi['code'] != value['code']
                or any(pi[k] != value[k] for k in ('cells', 'bindings', 'arena_sha256', 'model_manifest_sha256'))):
            raise ValueError('B6g prepared code/domain/input binding differs')
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').is_file():
        raise ValueError('B6g use a clean or identified directory; preserve existing files')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != value:
            raise ValueError('B6g run identity changed; preserve it and use a fresh directory')
        if not (run/'identity.json').exists():
            atomic(run/'identity.json', value)
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'))
            print('[complete] Existing manifest verified; no jobs repeated.', flush=True)
            return 0
        previous = read(run/'runtime/clock.json')['active_seconds'] if (run/'runtime/clock.json').exists() else 0.
        clock = RunBudget(run, previous=previous, seconds=86400, rss_limit=20 << 30)
        print(f'[start] B6g / {args.stage}; 208 cells; no fitting, regeneration or gzip reads\nOutput: {run}\n'
              f'Limits: 20 GiB aggregate; 4 GiB/worker; workers {args.workers}; 24 active h; 20 GiB output\n'
              f'Resume: {command(args.stage, run, args.prepared_run, args.prepared_manifest_sha256)}\n'
              'Completed checkpoints are rechecked and reused; only interrupted jobs restart.', flush=True)
        try:
            phases = []
            if args.stage == 'prepare':
                phases.append(('geometry', [dict(kind='geometry', key=f'v{v}-w{w}', view=v, width=w)
                    for w in value['widths'] for v in value['views']]))
                phases.append(('panels', [dict(kind='panels', key=b['key'], binding=b) for b in value['bindings']]))
            phases.append(('cells', [dict(kind='cells', key=old.cell_key(c), cell=c) for c in value['cells']]))
            artifacts = {'identity.json': sha(run/'identity.json')}
            for phase, tasks in phases:
                pending = [dict(t, value=value, run=str(run)) for t in tasks
                    if not checkpoint(run/t['kind']/t['key'], digest(value), dict(kind=t['kind'], key=t['key']))]
                print(f'[resume / {phase}] {len(tasks)-len(pending)}/{len(tasks)} verified checkpoints; {len(pending)} pending', flush=True)
                if pending:
                    schedule(worker, pending, args.workers, clock, phase)
                for t in tasks:
                    folder = run/t['kind']/t['key']
                    cp = read(folder/'checkpoint.json')
                    for n, h in cp['artifacts'].items():
                        artifacts[folder.relative_to(run).as_posix()+'/'+n] = h
                    artifacts[folder.relative_to(run).as_posix()+'/checkpoint.json'] = sha(folder/'checkpoint.json')
            if args.stage == 'analyse':
                # Stream cells into one plain table; do not select a winner.
                temp = run/'all_scores.csv.partial'
                with temp.open('w', newline='', encoding='utf-8') as out:
                    writer = None
                    total = 0
                    for c in value['cells']:
                        key = old.cell_key(c)
                        for r in read(run/'cells'/key/'analysis.json')['rows']:
                            row = dict(cell=key, **r)
                            if writer is None:
                                writer = csv.DictWriter(out, fieldnames=list(row)); writer.writeheader()
                            writer.writerow(row); total += 1
                os.replace(temp, run/'all_scores.csv')
                artifacts['all_scores.csv'] = sha(run/'all_scores.csv')
            else:
                total = 0
            outcome = ('source-transformed-order-descriptors-frozen' if args.stage == 'prepare'
                       else 'descriptive-transformed-order-completed')
            atomic(run/'summary.json', dict(outcome=outcome, cells=len(value['cells']), score_rows=total,
                snapshot_payload_reads=0, descriptive_only=True, family_semantics='strict-ordered-closed-query-handle',
                no_operational_counterpart_is_not_zero=True))
            artifacts['summary.json'] = sha(run/'summary.json')
            clock.sample()
            atomic(run/'runtime/progress.json', dict(status='completed', completed=208, total=208,
                active_seconds=clock.elapsed, workers=0, peak_rss_bytes=clock.peak))
            atomic(run/'manifest.json', dict(schema='hsi-b6g-source-manifest-v1', outcome=outcome,
                identity_sha256=sha(run/'identity.json'), artifacts=artifacts,
                command_argv=[sys.executable, *sys.argv], active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=clock.peak, completed_utc=datetime.now(timezone.utc).isoformat()))
        except BaseException as exc:
            atomic(run/'runtime/clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
            atomic(run/'runtime/progress.json', dict(status='stopped', error=repr(exc), workers=0, active_seconds=clock.elapsed))
            print(f'[stopped] {exc}\nKeep {run}. Resolve the cause, then repeat the SAME command.', flush=True)
            raise
    print(f'Outcome: {outcome}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    if args.stage == 'prepare':
        target = run.with_name(run.name+'_analyse')
        print('STOP: descriptors/controls frozen; analyse separately; no retuning.\nNext PowerShell command: '+
              command('analyse', target, run, sha(run/'manifest.json')), flush=True)
    else:
        print('STOP: run independent verify separately.\nNext PowerShell command: '+
              command('verify', run, expected=sha(run/'manifest.json')), flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('prepare', 'analyse', 'verify'), required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    p.add_argument('--provenance-run', type=Path, default=BASE/'source_provenance/B23_B24_prepare_20261017')
    p.add_argument('--source-run', type=Path, default=BASE/'ordered_composition/B23_B24_20261007')
    p.add_argument('--models-run', type=Path, default=BASE/'finite_memory/B23_B24_prepare_20261009')
    p.add_argument('--synthetic-run', type=Path, default=BASE/'transformed_order/synthetic_20261018_patch1')
    p.add_argument('--prepared-run', type=Path)
    p.add_argument('--prepared-manifest-sha256')
    p.add_argument('--manifest-sha256')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(argv)
    if not a.execute:
        print('Dry run: no HSI payloads opened; add --execute to run the requested stage.')
        return 0
    if a.stage == 'verify':
        from v2.predictive_growth.transformed_order_source_verify import verify_run
        try:
            return verify_run(a.run_dir, a.manifest_sha256)
        except BaseException:
            print(f'[stopped] Preserve {a.run_dir} and its sibling verification checkpoints. '
                  'Resolve the cause, then repeat the SAME verify command.', flush=True)
            raise
    return run_stage(a)


if __name__ == '__main__':
    raise SystemExit(main())
