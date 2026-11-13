"""B6i: fixed large-scale census on retained B23 only; run and verify separately."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import uuid

from v2.predictive_growth import module_mobility as core
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.runtime import Budget, atomic, canonical, digest, lock, read, replace, sha


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path('D:/Iban/Projectes/HSI/results/hsi_v2/ordered_composition/B23_B24_20261007')
B5_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'
PLAN = ROOT.parent/'docs/HSI_v2_B6h_Closure_And_B6i_Mobility_Census_Proposal_v0.1.md'
AUTH = ROOT.parent/'msgs/20261018T2250_iban_to-ariadna_b6i-mobility-census-go.md'
LEVELS = list(core.EXPONENTS)
LIMITS = dict(aggregate_rss_bytes=20 << 30, worker_rss_policy='aggregate-limit-divided-by-workers',
              active_seconds=86400, max_workers=4)
CODE = ('hsi_v2_b_module_mobility_census.py', 'tests/test_module_mobility.py',
        'tests/test_module_mobility_pipeline.py', *('v2/predictive_growth/'+s+'.py' for s in
        ('module_mobility', 'module_mobility_oracle', 'operation_state_graph', 'operation_state', 'runtime')))
NAMES = ('modules.csv', 'terms.jsonl', 'proofs.jsonl', 'classes.json', 'summary.json')
COLUMNS = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit',
           'mask_root', 'content_root', 'mask_proof', 'content_proof', 'ones')
STOP = None


def active_time():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    value = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        raise ctypes.WinError()
    return value.value/10_000_000


class Clock(Budget):
    def __init__(self, folder, previous=0., rss_limit=None):
        folder.mkdir(parents=True, exist_ok=True)
        super().__init__(folder, previous, LIMITS['active_seconds'], rss_limit or LIMITS['aggregate_rss_bytes'])
        self.active_start, self.next_sample = active_time(), 0.
        self.peak = telemetry(folder/'clock.json').get('peak_rss_bytes', 0)

    @property
    def elapsed(self):
        return self.previous+active_time()-self.active_start

    def guard(self):
        if STOP is not None and STOP.is_set():
            raise RuntimeError('Worker stopped by supervisor; keep checkpoints')
        now = time.monotonic()
        if now >= self.next_sample:
            self.sample()
            atomic(self.run/'clock.json', dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
            self.next_sample = now+.5


def checked(path, expected, ceiling):
    if not path.is_file() or path.stat().st_size > ceiling:
        raise ValueError('Input absent or too large: '+str(path))
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest().upper() != expected:
        raise ValueError('Input identity differs: '+str(path))
    return value


def source_inputs(source):
    parent = checked(source/'manifest.json', B5_SHA, 8 << 20)
    manifest = json.loads(parent)
    blobs = {'parent_manifest.json': parent}
    hashes = {}
    for name in ('B23.bin', 'B23.json'):
        value = manifest['artifacts']['sources/'+name]
        h = value['sha256'] if isinstance(value, dict) else value
        blobs[name] = checked(source/'sources'/name, h, 16 << 20 if name.endswith('.bin') else 8 << 20)
        hashes[name] = h
    return blobs, hashes


def identity(hashes):
    return dict(schema='hsi-b6i-mobility-v1', parent_manifest_sha256=B5_SHA, source_files=hashes,
        code={p: sha(ROOT/p) for p in CODE}, plan_sha256=sha(PLAN), authorization_sha256=sha(AUTH),
        levels=LEVELS, phase_chars=0, units='structural-characters', limits=LIMITS,
        python=sys.version, platform=platform.platform(), raw_snapshot_reads=0,
        B24_source_reads=0, counterfactuals_computed=0, source_scope='retained-B23-state-only',
        retrospective=True, descriptive_only=True)


def receipt_check(payload, receipt):
    g = graph.decode(payload, 16 << 20)
    if (receipt.get('summary') != asdict(g.summaries[g.root])
            or receipt.get('snapshot_payload_reads') != 0 or receipt.get('snapshot_payload_writes') != 0
            or receipt.get('independent_snapshot_payload_equality_claim') is not False):
        raise ValueError('Retained B23 receipt summary/scope differs')
    return g


def stream_file(path, write, guard):
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with temporary.open('x', encoding='utf-8', newline='') as out:
        write(out)
        guard()
        out.flush(); os.fsync(out.fileno())
    replace(temporary, path)


def json_lines(path, rows, guard):
    def write(out):
        for j, r in enumerate(rows):
            if j % 4096 == 0:
                guard()
            out.write(json.dumps(r, separators=(',', ':'), allow_nan=False)+'\n')
    stream_file(path, write, guard)


def module_csv(path, rows, guard):
    def write(out):
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator='\n')
        writer.writeheader()
        for j, r in enumerate(rows):
            if j % 4096 == 0:
                guard()
            writer.writerow(r)
    stream_file(path, write, guard)


def checkpoint(folder, value):
    path = folder/'checkpoint.json'
    if not path.exists():
        return None
    old = read(path)
    if (set(old) != {'identity_sha256', 'level', 'artifacts'} or old['identity_sha256'] != digest(value)
            or old['level'] not in value['levels'] or folder.name != 'scale-'+str(old['level'])
            or set(old['artifacts']) != set(NAMES)
            or any(sha(folder/n) != old['artifacts'][n] for n in NAMES)):
        raise ValueError('Scale checkpoint binding/inventory differs: '+str(folder))
    return read(folder/'summary.json')


def init_worker(event):
    global STOP
    STOP = event


def scale_worker(task):
    run, level, value, previous = task[:4]
    console = task[4] if len(task) > 4 else False
    run = Path(run)
    folder = run/('scale-'+str(level))
    folder.mkdir(exist_ok=True)
    clock = Clock(run/'runtime'/('scale-'+str(level)), previous,
                  rss_limit=task[5] if len(task) > 5 else LIMITS['aggregate_rss_bytes'])
    clock.guard()
    payload = checked(run/'inputs/B23.bin', value['source_files']['B23.bin'], 16 << 20)
    g = graph.decode(payload, 16 << 20)
    last, last_console = [0.], [0.]
    proof_start = active_time()
    def progress(done, total, engine):
        clock.guard()
        now = time.monotonic()
        if now >= last[0] or done == total:
            atomic(clock.run/'progress.json', dict(level=level, modules_completed=done,
                modules_total=total, terms=len(engine.terms), fragment_proofs=len(engine.proofs),
                calls=engine.calls, memo_hits=engine.hits, active_seconds=clock.elapsed,
                fragment_calls_per_second=engine.calls/max(.001, active_time()-proof_start),
                status='running', phase='exact-mask-and-content'))
            last[0] = now+2
        if console and now >= last_console[0]:
            print(f'[scale 2^{level}] {done:,}/{total:,} modules | {len(engine.terms):,} terms | '
                  f'{len(engine.proofs):,} proofs | {clock.elapsed/60:.1f} active min | '
                  f'{engine.calls/max(.001, active_time()-proof_start):.0f} fragment calls/s | '
                  f'RAM {clock.sample()/2**20:.0f} MiB | workers 1 | ETA unavailable: fragment costs differ', flush=True)
            last_console[0] = now+10
    engine, rows, groups, summary = core.census(g, level, clock.guard, progress)
    atomic(clock.run/'progress.json', dict(level=level, phase='write-proof-and-inventory',
        modules_completed=len(rows), terms=len(engine.terms), fragment_proofs=len(engine.proofs), status='running'))
    module_csv(folder/'modules.csv', rows, clock.guard)
    json_lines(folder/'terms.jsonl', engine.terms, clock.guard)
    json_lines(folder/'proofs.jsonl', engine.proofs, clock.guard)
    # Classes are one complete JSON value, not a filtered list of favourable cases.
    stream_file(folder/'classes.json', lambda out: json.dump(groups, out, separators=(',', ':'), allow_nan=False), clock.guard)
    atomic(folder/'summary.json', summary)
    clock.guard()
    atomic(folder/'checkpoint.json', dict(identity_sha256=digest(value), level=level,
                                          artifacts={n: sha(folder/n) for n in NAMES}))
    atomic(clock.run/'progress.json', dict(status='completed', level=level,
        active_seconds=clock.elapsed, peak_rss_bytes=clock.peak, modules_completed=len(rows)))
    atomic(clock.run/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
    return summary


def telemetry(path):
    try:
        return read(path)
    except (OSError, ValueError):
        return {}


def schedule_scales(run, pending, value, clock, workers):
    if workers == 1:
        for level in pending:
            print(f'[scale 2^{level}] exact compressed mask/content proofs; one worker', flush=True)
            scale_worker((str(run), level, value, clock.elapsed, True, LIMITS['aggregate_rss_bytes']))
            clock.guard()
        return
    ctx = mp.get_context('spawn')
    event = ctx.Event()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=init_worker, initargs=(event,))
    todo, futures, done, last = iter(pending), {}, 0, 0.
    def submit():
        level = next(todo, None)
        if level is not None:
            futures[pool.submit(scale_worker, (str(run), level, value, clock.elapsed,
                                               False, LIMITS['aggregate_rss_bytes']//workers))] = level
    try:
        for _ in range(workers):
            submit()
        while futures:
            clock.guard()
            ready, _ = wait(futures, timeout=.25, return_when=FIRST_COMPLETED)
            for f in ready:
                level = futures.pop(f)
                s = f.result(); done += 1
                print(f'[checkpoint] 2^{level}: {s["resolved_modules"]:,}/{s["full_modules"]:,} modules; '
                      f'{s["mobile_classes"]:,} mobile classes; {s["status"]}', flush=True)
                submit()
            now = time.monotonic()
            if now >= last:
                info = []
                for level in futures.values():
                    p = telemetry(run/'runtime'/('scale-'+str(level))/'progress.json')
                    info.append(f'2^{level}: {p.get("modules_completed", 0):,} modules, '
                                f'{p.get("terms", 0):,} terms, '
                                f'{p.get("fragment_calls_per_second", 0):.0f} calls/s/{p.get("phase", "starting")}')
                print(f'[census] {done}/{len(pending)} scales this session | {clock.elapsed/60:.1f} active min | '
                      f'RAM {clock.sample()/2**20:.0f} MiB (peak {clock.peak/2**20:.0f}) | workers {len(futures)} | '
                      'ETA unavailable: scale proof costs differ | '+'; '.join(info), flush=True)
                last = now+10
    except BaseException:
        event.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def outcome(summaries):
    if any(s['status'] != 'closed' for s in summaries):
        return 'descriptive-module-mobility-census-unresolved'
    return 'descriptive-module-mobility-census-completed'


def previous_time(run):
    return max([0., telemetry(run/'runtime/clock.json').get('active_seconds', 0.),
                *(telemetry(run/'runtime'/('scale-'+str(k))/'clock.json').get('active_seconds', 0.) for k in LEVELS)])


def check_inventory(run, expected=None, guard=lambda: None, progress=lambda *args: None):
    if expected is not None and sha(run/'manifest.json') != expected:
        raise ValueError('Explicit census manifest differs')
    m = read(run/'manifest.json')
    wanted = {'identity.json', 'summary.json', 'inputs/B23.bin', 'inputs/B23.json', 'inputs/parent_manifest.json'}
    wanted.update('scale-'+str(k)+'/'+n for k in LEVELS for n in (*NAMES, 'checkpoint.json'))
    if set(m['artifacts']) != wanted:
        raise ValueError('Census canonical inventory differs')
    for i, (name, h) in enumerate(m['artifacts'].items()):
        guard()
        if sha(run/name) != h:
            raise ValueError('Census canonical inventory differs: '+name)
        progress(i+1, len(wanted), name)
    return m


def run_census(args):
    run = args.run_dir.resolve()
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Nonempty unidentified directory; preserve it and choose a fresh run')
    print('[inputs] Binding retained B23 only; no B24 state, raw gzip or generation', flush=True)
    started = active_time()
    blobs, hashes = source_inputs(args.source_run.resolve())
    g = receipt_check(blobs['B23.bin'], json.loads(blobs['B23.json']))
    print(f'[source] B23: {g.summaries[g.root].chars:,} structural chars; '
          f'{g.summaries[g.root].bits:,} bits; {len(g.nodes):,} retained nodes', flush=True)
    value = identity(hashes)
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != value:
            raise ValueError('Census code/source/design identity changed; use a fresh run')
        if (run/'manifest.json').exists():
            check_inventory(run)
            print('Already completed. Verify separately. Manifest SHA-256: '+sha(run/'manifest.json'))
            return 0
        atomic(run/'identity.json', value)
        (run/'inputs').mkdir(exist_ok=True)
        for name, blob in blobs.items():
            p = run/'inputs'/name
            if p.exists() and p.read_bytes() != blob:
                raise ValueError('Retained input copy changed')
            if not p.exists():
                atomic(p, blob)
        clock = Clock(run/'runtime', previous_time(run)+active_time()-started)
        pending = [k for k in LEVELS if checkpoint(run/('scale-'+str(k)), value) is None]
        print(f'[start] B6i: {len(LEVELS)} fixed scales; {len(LEVELS)-len(pending)}/{len(LEVELS)} verified checkpoints\n'
              f'Output: {run}\nLimits: 20 GiB aggregate sampled RSS; up to 4 workers; 24 cumulative active h.\n'
              'Interrupted scale restarts; completed scales do not repeat. No source word is permuted.', flush=True)
        try:
            schedule_scales(run, pending, value, clock, args.workers)
        except BaseException as exc:
            completed = [k for k in LEVELS if checkpoint(run/('scale-'+str(k)), value) is not None]
            atomic(run/'runtime'/('stop-'+uuid.uuid4().hex+'.json'), dict(
                status='interrupted-unresolved', reason=repr(exc), completed_scales=completed,
                unresolved_scales=[k for k in LEVELS if k not in completed],
                active_seconds=clock.elapsed, identity_sha256=digest(value),
                interpretation='unresolved coverage, not evidence of immobility'))
            raise
        summaries = [checkpoint(run/('scale-'+str(k)), value) for k in LEVELS]
        if any(s is None for s in summaries) or identity(hashes) != value:
            raise ValueError('Census incomplete or code/design identity changed during execution')
        peak = max(clock.peak, *(telemetry(run/'runtime'/('scale-'+str(k))/'clock.json').get('peak_rss_bytes', 0) for k in LEVELS))
        result = dict(outcome=outcome(summaries), scales=summaries, source_files=hashes,
            source_scope=value['source_scope'], counterfactuals_computed=0, raw_snapshot_reads=0,
            active_seconds=clock.elapsed, peak_sampled_rss_bytes=peak)
        atomic(run/'summary.json', result)
        clock.guard()
        atomic(clock.run/'progress.json', dict(status='completed', workers=0, active_seconds=clock.elapsed,
                                              peak_rss_bytes=clock.peak))
        atomic(clock.run/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        names = ['identity.json', 'summary.json', 'inputs/B23.bin', 'inputs/B23.json', 'inputs/parent_manifest.json']
        names.extend('scale-'+str(k)+'/'+n for k in LEVELS for n in (*NAMES, 'checkpoint.json'))
        atomic(run/'manifest.json', dict(schema='hsi-b6i-manifest-v1', identity_sha256=digest(value),
            artifacts={n: sha(run/n) for n in names}, outcome=result['outcome'],
            inventory_scope='canonical census evidence; runtime and incomplete temporary files excluded',
            command=[sys.executable, *sys.argv], created_utc=datetime.now(timezone.utc).isoformat()))
    h = sha(run/'manifest.json')
    print(f'[completed] {len(LEVELS)}/{len(LEVELS)} scales | {clock.elapsed/60:.1f} cumulative active min | '
          f'peak sampled RAM {peak/2**20:.0f} MiB | workers 0\nOutcome: {result["outcome"]}\n'
          f'Manifest SHA-256: {h}\nSTOP: independent verify is a separate command.', flush=True)
    print(f'Next PowerShell command: & "{sys.executable}" "{Path(__file__).resolve()}" --stage verify '
          f'--run-dir "{run}" --manifest-sha256 {h} --execute', flush=True)
    return 0


def lines(path, guard):
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            if i % 4096 == 0:
                guard()
            if len(line) > 4096:
                raise ValueError('Oversized fixed-shape proof record')
            yield json.loads(line)


def verify_census(args):
    from v2.predictive_growth import module_mobility_oracle as oracle
    run = args.run_dir.resolve()
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256 for independent verification')
    work = run.with_name(run.name+'_verification')
    report = run.with_name(run.name+'_review.json')
    work.mkdir(exist_ok=True)
    with lock(work):
        prior = max(previous_time(run), telemetry(work/'clock.json').get('active_seconds', 0.))
        clock = Clock(work, prior)
        last = [0.]
        def progress(done, total, name):
            now = time.monotonic()
            if now >= last[0] or done == total:
                print(f'[verify inventory] {done}/{total} files | {clock.elapsed/60:.1f} active min | '
                      f'RAM {clock.sample()/2**20:.0f} MiB | {name}', flush=True)
                last[0] = now+10
        m = check_inventory(run, args.manifest_sha256, clock.guard, progress)
        value = read(run/'identity.json')
        if value != identity(value['source_files']) or m['identity_sha256'] != digest(value):
            raise ValueError('Census verification code/design identity differs')
        blobs = {}
        parent = json.loads(checked(run/'inputs/parent_manifest.json', B5_SHA, 8 << 20))
        for name in ('B23.bin', 'B23.json'):
            h = parent['artifacts']['sources/'+name]
            h = h['sha256'] if isinstance(h, dict) else h
            if h != value['source_files'][name]:
                raise ValueError('Independent parent binding differs')
            blobs[name] = checked(run/'inputs'/name, h, 16 << 20 if name.endswith('.bin') else 8 << 20)
        source = oracle.Source(blobs['B23.bin'], clock.guard)
        receipt = json.loads(blobs['B23.json'])
        if (tuple(receipt['summary'][k] for k in ('chars', 'bits', 'ones')) != source.sums[source.root]
                or receipt.get('snapshot_payload_reads') != 0 or receipt.get('snapshot_payload_writes') != 0
                or receipt.get('independent_snapshot_payload_equality_claim') is not False):
            raise ValueError('Independent retained receipt counts differ')
        checked_scales = []
        for k in LEVELS:
            clock.guard()
            folder = run/('scale-'+str(k))
            summary = read(folder/'summary.json')
            binding = dict(manifest_sha256=args.manifest_sha256, identity_sha256=digest(value), level=k)
            cache = work/('scale-'+str(k)+'-review.json')
            if cache.exists():
                old = read(cache)
                expected = dict(level=k, modules=summary['resolved_modules'], classes=summary['classes'],
                    proofs=summary['fragment_proofs'], terms=summary['canonical_terms'],
                    status=summary['status'], mobile_classes=summary['mobile_classes'])
                if (set(old) != {'binding', 'result', 'result_sha256'} or old['binding'] != binding
                        or old['result'] != expected or digest(old['result']) != old['result_sha256']):
                    raise ValueError('Independent per-scale review checkpoint differs')
                checked_scales.append(old['result'])
                print(f'[resume independent review] 2^{k}: verified checkpoint reused', flush=True)
                continue
            terms, proofs = list(lines(folder/'terms.jsonl', clock.guard)), list(lines(folder/'proofs.jsonl', clock.guard))
            with (folder/'modules.csv').open(newline='', encoding='utf-8') as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames) != COLUMNS:
                    raise ValueError('Module CSV schema differs')
                rows = [{n: int(v) for n, v in r.items()} for r in reader]
            groups = read(folder/'classes.json')
            result = oracle.verify(source, k, terms, proofs, rows, groups, summary, clock.guard)
            atomic(cache, dict(binding=binding, result=result, result_sha256=digest(result)))
            checked_scales.append(result)
            print(f'[independent compressed replay] 2^{k}: {len(rows):,} modules; {len(proofs):,} proofs; '
                  f'{clock.elapsed/60:.1f} cumulative active min; RAM {clock.sample()/2**20:.0f} MiB', flush=True)
            del terms, proofs, rows, groups
        summary = read(run/'summary.json')
        if (summary['scales'] != [read(run/('scale-'+str(k))/'summary.json') for k in LEVELS]
                or summary['outcome'] != outcome(summary['scales']) or summary['outcome'] != m['outcome']
                or summary['source_files'] != value['source_files'] or summary['source_scope'] != value['source_scope']
                or summary['counterfactuals_computed'] != 0 or summary['raw_snapshot_reads'] != 0
                or identity(value['source_files']) != value):
            raise ValueError('Overall census summary or final identity differs')
        result = dict(status='verified', manifest_sha256=args.manifest_sha256, scales=checked_scales,
            modules=sum(s['modules'] for s in checked_scales), code=value['code'],
            source_files=value['source_files'], raw_snapshot_reads=0, B24_source_reads=0,
            counterfactuals_computed=0, descriptive_only=True)
        clock.guard()
        if report.exists() and read(report) != result:
            raise ValueError('Existing independent census review differs')
        if not report.exists():
            atomic(report, result)
        atomic(work/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        atomic(work/'progress.json', dict(status='completed', workers=0))
    print(f'Independent review: verified; {len(checked_scales)} scales; {result["modules"]:,} modules\n'
          f'Report: {report}\nSTOP: no intervention or B24 stage starts automatically.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('run', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run only: fixed eight-scale B23 census; no data files opened. Add --execute.')
        return 0
    try:
        return run_census(args) if args.stage == 'run' else verify_census(args)
    except BaseException as exc:
        print(f'[stopped] {exc}\nKeep {args.run_dir}; completed scale checkpoints are preserved.\n'
              'Resolve the cause, then repeat the SAME command; no automatic budget expansion.', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
