"""Supervision and readout for the B growth forecast; no generator changes."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import numba
import psutil

from v2.predictive_growth.runtime import atomic, canonical, digest, read, sha
from . import model, scan, spec

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DOCS = {
    'docs/HSI_v2_B_Growth_Domain_Spec_v0.1_DRAFT.md':
        'BB83EC0ADA6D3D3C85425050859E42F56A11A00805F7EF98E02A9AB47557D69C',
    'docs/HSI_v2_B_Growth_Forecast_Card_v0.1_DRAFT.md':
        'DF302C15FAE554A464970F02E99638B25D28600E199EBB2C263AD6B50EE706E9',
}


def powershell_command(argv):
    return '& '+' '.join("'"+str(value).replace("'", "''")+"'" for value in argv)


def resume_command():
    return powershell_command([sys.executable, ROOT/'hsi_v2_b_growth_forecast.py', *sys.argv[1:]])


def package_identity():
    paths = list((ROOT/'v2/growth_forecast').glob('*.py'))
    paths += [ROOT/'hsi_v2_b_growth_forecast.py', ROOT/'tests/test_b_growth_forecast.py',
              ROOT/'v2/predictive_growth/runtime.py']
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}
    for name, expected in DOCS.items():
        if sha(WORKSPACE/name) != expected:
            raise ValueError(f'Design bytes changed: {name}')
    operational = WORKSPACE/'docs/HSI_v2_B_Growth_Implementation_Addendum_20260919.md'
    return dict(code=code, design=DOCS, operational_sha256=sha(operational),
                package_sha256=digest(dict(code=code, design=DOCS, operational_sha256=sha(operational))))


class Monitor:
    def __init__(self, run, previous, workers, seconds=86400, rss=20*2**30):
        self.run, self.previous, self.workers = run, previous, workers
        self.started, self.last, self.peak = time.monotonic(), 0., 0
        self.seconds, self.rss = seconds, rss

    @property
    def elapsed(self):
        return self.previous+time.monotonic()-self.started

    def sample(self):
        parent = psutil.Process()
        rss = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(rss, self.peak)
        if rss > self.rss or self.elapsed > self.seconds:
            raise RuntimeError('Resource ceiling reached; keep checkpoints and request one cost decision')
        return rss

    def show(self, phase, done, total, pending=(), force=False, status='running'):
        rss = self.sample()
        now = time.monotonic()
        if not force and now-self.last < 15:
            return
        self.last = now
        states, texts = [], []
        for job in pending:
            try:
                state = read(Path(job['folder'])/'progress.json')
                pct = 100*state['packed_bytes']/state['packed_total']
                rate = state['rate_packed_bytes']
                eta = ((state['packed_total']-state['packed_bytes'])/rate/60) if rate else None
                texts.append(f"B@{job['spec']['depth']} {pct:.1f}% {rate/2**20:.1f} MiB/s "
                             + (f'ETA ~{eta:.1f} min' if eta is not None else 'ETA pending first chunk'))
                states.append(dict(depth=job['spec']['depth'], **state))
                if (state['seconds'] >= 60 and state['packed_bytes'] >= 16*2**20
                        and eta is not None and self.elapsed+60*eta > self.seconds):
                    raise RuntimeError('Measured remaining source ETA exceeds time budget; keep checkpoints')
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                texts.append(f"B@{job['spec']['depth']}: starting / telemetry temporarily unavailable")
        event = dict(status=status, phase=phase, completed=done, total=total,
                     elapsed_seconds=self.elapsed, rss_bytes=rss, peak_rss_bytes=self.peak,
                     workers_active=len(pending), sources=states)
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as out:
            out.write(canonical(event))
        print(f'[{phase}] {done}/{total} snapshots | {self.elapsed/60:.1f} min | '
              f'RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {len(pending)}', flush=True)
        if texts:
            print('  '+'; '.join(texts), flush=True)


def schedule(jobs, monitor, phase):
    finished = {}
    for job in jobs:
        old = scan.checkpoint(job['folder'], job['binding'])
        if old is not None:
            # Resumed snapshots are not re-read: validate result digest + source stat.
            path = Path(job['path'])
            if (path.stat().st_size, path.stat().st_mtime_ns) != (old['file_size'], old['mtime_ns']):
                raise ValueError('Completed source changed; preserve run')
            finished[job['spec']['depth']] = old
    todo = [j for j in jobs if j['spec']['depth'] not in finished]
    print(f'[resume] {len(finished)}/{len(jobs)} source checkpoints verified; active gzip restarts from byte zero', flush=True)
    if not todo:
        return finished
    iterator = iter(todo)
    pool = ProcessPoolExecutor(max_workers=monitor.workers)
    pending = {}

    def submit():
        job = next(iterator, None)
        if job is not None:
            pending[pool.submit(scan.scan, job)] = job

    try:
        for _ in range(min(monitor.workers, len(todo))):
            submit()
        monitor.show(phase, len(finished), len(jobs), pending.values(), True)
        while pending:
            ready, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
            monitor.sample()
            for future in ready:
                job = pending.pop(future)
                finished[job['spec']['depth']] = future.result()
                print(f"[checkpoint] B@{job['spec']['depth']}: lengths, profiles and hashes recorded", flush=True)
                submit()
            monitor.show(phase, len(finished), len(jobs), pending.values(), force=bool(ready))
    except BaseException:
        for future in pending:
            future.cancel()
        # These are only the processes owned by this runner.
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return finished


def freeze_forecast(parent, seed, future_lengths, scales=spec.SCALES):
    certificate = scan.certify(parent, seed)
    _, _, x = scan.profile(parent, 'full', 256)
    _, widths, y = scan.profile(seed, 'T', 256)
    coefficients = model.fit(x, y, widths)
    profiles = {str(k): scan.profile(seed, 'full', k)[2].tolist() for k in scales}
    # This function does not accept observations at any held-out depth.
    rows = model.forecast(seed['spec']['observable'], profiles, future_lengths, coefficients)
    return dict(schema=1, coefficients=coefficients, rows=rows,
                training_certificate=certificate, seed_sha256=seed['compressed_sha256'],
                training_sha256=parent['compressed_sha256'], known_future_lengths=future_lengths,
                seed_profiles=profiles, mode='open-loop-no-teacher-forcing',
                claim='descriptive finite density forecast conditional on known lengths')


def evaluate(frozen, sources, seed_depth=20):
    scores, diagnostics, bounds = [], [], []
    certificates = [scan.certify(sources[d-1], sources[d]) for d in sorted(sources) if d > seed_depth-1]
    for row in frozen['rows']:
        depth, k = seed_depth+row['horizon'], row['k']
        observed, parent = sources[depth], sources[depth-1]
        _, _, actual_parent = scan.profile(parent, 'full', k)
        one_step, clipped = model.compose(row['parent_length'], row['total'], actual_parent,
                                         row['model'], frozen['coefficients'])
        for support, predicted in row['profiles'].items():
            _, widths, target = scan.profile(observed, support, k)
            scores.append(dict(depth=depth, horizon=row['horizon'], k=k, model=row['model'],
                               support=support, **model.metrics(target, predicted, widths)))
            a, b = observed['spec']['supports'][support]
            direct = model.integrate(one_step, spec.partition(a, b, k))
            diagnostics.append(dict(depth=depth, k=k, model=row['model'], support=support,
                                    clipped_fraction=clipped, mode='one-step-actual-parent-diagnostic-only',
                                    **model.metrics(target, direct, widths)))
        if row['horizon'] == 1 and row['model'] == 'scale2':
            source_counts, _, _ = scan.profile(parent, 'full', k)
            for support in ('P', 'C'):
                a, b = observed['spec']['supports'][support]
                edges = spec.partition(a, b, k)
                counts, widths, _ = scan.profile(observed, support, k)
                for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
                    lower, upper = model.copy_bounds(row['parent_length'], source_counts, lo, hi)
                    if not lower <= counts[i] <= upper:
                        raise ArithmeticError('Certified copy violates integer bounds')
                    bounds.append(dict(k=k, support=support, cell=i, observed=int(counts[i]),
                                       lower=lower, upper=upper, width=int(widths[i])))
    indexed = {(r['horizon'], r['k'], r['support'], r['model']): r for r in scores}
    for r in scores:
        key = (r['horizon'], r['k'], r['support'])
        reference = min(indexed[key+(name,)]['error'] for name in ('global', 'copy', 'drift'))
        r['simple_reference_error'] = reference
        r['material_advantage'] = (reference-r['error'] >= spec.EPSILON and r['error'] <= .9*reference)
        r['scale0_at_least_as_good'] = indexed[key+('scale0',)]['error'] <= r['error']
    required = [(h, 256) for h in range(1, 5)]+[(4, 64), (4, 1024)]
    candidate = all(indexed[(h, k, 'T', 'scale2')]['informative']
                    and indexed[(h, k, 'T', 'scale2')]['material_advantage'] for h, k in required)
    return dict(outcome='descriptive-growth-forecast-completed',
                finite_effective_closure_candidate=bool(candidate), scores=scores,
                one_step_diagnostics=diagnostics, first_step_integer_bounds=bounds,
                domain_certificates=certificates)


def write_csv(path, rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, out.getvalue().encode())


def execute(args):
    run = args.run_dir.resolve()
    allowed = (spec.OUTPUT_ROOT.resolve(), (ROOT/'results/hsi_v2/b_growth_forecast').resolve())
    if not any(p == run or p in run.parents for p in allowed):
        raise ValueError('Use the declared local/external results/hsi_v2/b_growth_forecast domain')
    package = package_identity()
    if not args.audit or not args.audit_sha256:
        raise ValueError('One combined code/model review is required before production')
    if sha(args.audit) != args.audit_sha256.upper():
        raise ValueError('Review artifact changed')
    if package['package_sha256'] not in args.audit.read_text(encoding='utf-8').upper():
        raise ValueError('Review does not bind this implementation package')
    ident = dict(package=package, audit_sha256=args.audit_sha256.upper(), workers=args.workers,
                 source_root=str(args.source_root.resolve()), lengths=spec.N,
                 python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                 ram_limit_bytes=20*2**30, max_seconds=86400, output_ceiling_bytes=20*2**30)
    ident = json.loads(canonical(ident))
    if (run/'identity.json').exists():
        if read(run/'identity.json') != ident:
            raise ValueError('Resume identity differs; do not reuse this directory')
    else:
        run.mkdir(parents=True, exist_ok=True)
        if any(run.iterdir()):
            raise ValueError('Nonempty output without identity')
        atomic(run/'identity.json', ident)
        atomic(run/'command.json', dict(argv=sys.argv, resume=resume_command()))
    if (run/'manifest.json').exists():
        artifacts = read(run/'manifest.json')['artifacts']
        actual = {p.relative_to(run).as_posix() for p in run.rglob('*')
                  if p.is_file() and p.name != 'manifest.json' and not p.name.endswith('.partial')}
        if actual != set(artifacts):
            raise ValueError('Completed run inventory changed')
        for name, expected in artifacts.items():
            if sha(run/name) != expected:
                raise ValueError(f'Completed artifact changed: {name}')
        print(f'Already complete and intact: {run}', flush=True)
        return
    previous = read(run/'progress.json') if (run/'progress.json').exists() else {}
    monitor = Monitor(run, previous.get('elapsed_seconds', 0), args.workers)
    monitor.peak = previous.get('peak_rss_bytes', 0)
    jobs = []
    for d in range(19, 25):
        job = dict(spec=spec.production_job(d), path=str(args.source_root/f'phi_iter{d}.struct.gz'),
                   sidecar=str(args.source_root/f'phi_iter{d}.json'), folder=str(run/f'B{d}'))
        job['binding'] = digest(dict(identity=ident, spec=job['spec'], path=job['path']))
        jobs.append(job)
    print(f'[start] B@19..24; fit 19->20, four recursive horizons; five models / five scales\n'
          f'Output: {run}\nLimits: 20 GiB sampled aggregate RSS; {args.workers} workers; 24 h cumulative\n'
          f'Resume: {resume_command()}\n'
          'No B@25. No full bit cache. Completed snapshots resume; interrupted gzip restarts.', flush=True)
    try:
        # Synthetic fixture check is small and never opens a production source.
        from .synthetic import preflight
        atomic(run/'preflight.json', preflight())
        sources = schedule(jobs[:2], monitor, 'training scans')
        prediction = freeze_forecast(sources[19], sources[20], [spec.N[d] for d in range(21, 25)])
        forecast_path = run/'forecast_before_readout.json'
        if forecast_path.exists() and read(forecast_path) != prediction:
            raise ValueError('Frozen forecast changed on resume')
        if not forecast_path.exists():
            atomic(forecast_path, prediction)
        frozen_sha = sha(forecast_path)
        print('[forecast frozen] Fit and four-step predictions saved before opening B@21..24 in this run', flush=True)
        sources.update(schedule(jobs[2:], monitor, 'held-out profile scans'))
        if sha(forecast_path) != frozen_sha:
            raise ValueError('Forecast modified before scoring')
        monitor.show('readout', 6, 6, force=True)
        result = evaluate(prediction, sources)
        for key, filename in (('scores', 'errors_by_support_scale_horizon.csv'),
                              ('one_step_diagnostics', 'one_step_diagnostics.csv'),
                              ('first_step_integer_bounds', 'first_step_integer_bounds.csv')):
            write_csv(run/filename, result.pop(key))
        atomic(run/'summary.json', result)
        atomic(run/'source_ledger.json', {d: {k: v for k, v in s.items() if k != 'profiles'}
                                         for d, s in sources.items()})
        report = '\n'.join([
            '# B finite density forecast', '', f"Outcome: {result['outcome']}",
            f"Finite effective closure candidate: {result['finite_effective_closure_candidate']}",
            'All five models, five scales and four horizons are reported; no target-selected phase.',
            'Predictions use known future lengths. They do not predict growth lengths.',
            'Recipe certificates establish observable content compatibility, NOT unique historical genealogy.',
            'R0 guarantees apply only to the first-step integer P/C bounds, not predicted fractional states.',
            'Historical exposure: D-0158, D-0167, multiscale, inspection and density-field work.',
            'Held-out here means excluded from fitting, not historically unseen or confirmatory.',
            'Simple baselines are not the full copy/collapse grammar. T may itself contain copies.',
            'No p-values, infinite fractality, emergent physics or manuscript modification.',
            f'Forecast artifact: {frozen_sha}',
            'Observed counts: B19..B24/result.json. Complete predictions: forecast_before_readout.json.',
            'One-step diagnostics cannot rescue a failed recursive forecast.',
        ])+'\n'
        atomic(run/'report.md', report.encode())
        monitor.show('completed', 6, 6, force=True, status='completed')
        files = [p for p in run.rglob('*') if p.is_file() and not p.name.endswith('.partial')]
        if sum(p.stat().st_size for p in files) > 20*2**30:
            raise RuntimeError('Output ceiling exceeded')
        inventory = {p.relative_to(run).as_posix(): sha(p) for p in sorted(files)}
        atomic(run/'manifest.json', dict(schema=1, outcome=result['outcome'],
                                        identity_sha256=digest(ident), artifacts=inventory))
        print(f"Outcome: {result['outcome']}\nOutput: {run}\nManifest SHA-256: {sha(run/'manifest.json')}", flush=True)
    except BaseException as exc:
        atomic(run/'progress.json', dict(status='stopped', elapsed_seconds=monitor.elapsed,
                                        peak_rss_bytes=monitor.peak, error=repr(exc)))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause then repeat the same command.', flush=True)
        raise
