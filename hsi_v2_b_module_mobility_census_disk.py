"""B6i disk revision: shared exact census; immutable production and separate replay."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sqlite3
import sys
import time
import uuid

import hsi_v2_b_module_mobility_census as prior
from v2.predictive_growth import module_mobility_disk as core
from v2.predictive_growth.runtime import atomic, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUTS = ROOT/'results/hsi_v2/module_mobility/B23_census_20261018/inputs'
LEVELS = list(prior.LEVELS)
B5_SHA = prior.B5_SHA
CHOICE = ROOT.parent/'msgs/20261018T2333_iban_to-ariadna_b6i-shared-disk-go.md'
CODE = (*prior.CODE, 'hsi_v2_b_module_mobility_census_disk.py',
        'v2/predictive_growth/module_mobility_disk.py',
        'v2/predictive_growth/module_mobility_disk_oracle.py', 'tests/test_module_mobility_disk.py')
SCALE_NAMES = ('modules.csv', 'classes.json', 'summary.json')


def inputs(folder):
    parent = prior.checked(folder/'parent_manifest.json', B5_SHA, 8 << 20)
    artifacts = json.loads(parent)['artifacts']
    blobs, hashes = {'parent_manifest.json': parent}, {}
    for name in ('B23.bin', 'B23.json'):
        h = artifacts['sources/'+name]
        h = h['sha256'] if isinstance(h, dict) else h
        blobs[name] = prior.checked(folder/name, h, 16 << 20 if name.endswith('.bin') else 8 << 20)
        hashes[name] = h
    return blobs, hashes


def identity(hashes):
    return dict(schema='hsi-b6i-shared-disk-v1', source_files=hashes, parent_manifest_sha256=B5_SHA,
                code={p: sha(ROOT/p) for p in CODE}, levels=LEVELS, phase_chars=0,
                plan_sha256=sha(prior.PLAN), authorization_sha256=sha(prior.AUTH),
                storage_authorization_sha256=sha(CHOICE),
                limits=dict(prior.LIMITS, worker_rss_policy='one-shared-writer-global-aggregate-ceiling'),
                storage='sqlite-exact-keys-one-shared-content-and-mask-DAG',
                sqlite_cache_KiB=65536, python_cache_entries_per_table=32768,
                python=sys.version, platform=platform.platform(), sqlite=sqlite3.sqlite_version,
                source_scope='retained-B23-state-only', retrospective=True, descriptive_only=True,
                raw_snapshot_reads=0, B24_source_reads=0, counterfactuals_computed=0)


def names():
    return ['identity.json', 'summary.json', 'shared.sqlite', 'inputs/B23.bin',
            'inputs/B23.json', 'inputs/parent_manifest.json',
            *('scale-'+str(k)+'/'+n for k in LEVELS for n in (*SCALE_NAMES, 'checkpoint.json'))]


def inventory(run, expected, clock):
    prior.checked(run/'manifest.json', expected, 8 << 20)
    m = read(run/'manifest.json')
    if set(m['artifacts']) != set(names()):
        raise ValueError('Disk census final inventory domain differs')
    for name, h in m['artifacts'].items():
        clock.guard()
        if sha(run/name) != h:
            raise ValueError('Disk census artifact differs: '+name)
    return m


def complete(folder, value):
    p = folder/'checkpoint.json'
    if not p.exists():
        return False
    v = read(p)
    if v != dict(identity_sha256=digest(value), artifacts={n: sha(folder/n) for n in SCALE_NAMES}):
        raise ValueError('Scale checkpoint differs: '+str(folder))
    return True


def run(args):
    run = args.run_dir.resolve()
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Nonempty unidentified directory; preserve it and use a fresh directory')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        clock = prior.Clock(run/'runtime', prior.previous_time(run))
        clock.guard()
        if (run/'identity.json').exists():
            value = read(run/'identity.json')
            blobs, hashes = inputs(run/'inputs')
        else:
            blobs, hashes = inputs(args.source_inputs.resolve())
            value = identity(hashes)
            atomic(run/'identity.json', value)
            for name, blob in blobs.items():
                atomic(run/'inputs'/name, blob)
        if value != identity(hashes):
            raise ValueError('Disk census code/design/source identity differs; preserve the run')
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'), clock)
            print('Already completed; manifest SHA-256: '+sha(run/'manifest.json'), flush=True)
            return 0
        g = prior.receipt_check(blobs['B23.bin'], json.loads(blobs['B23.json']))
        store = core.Store(run/'shared.sqlite', g, clock.guard)
        h = digest(value)
        old = store.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
        if old is not None and old != (h,):
            store.close()
            raise ValueError('Shared store identity differs')
        store.db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)', ('identity', h))
        store.db.commit()
        print(f'[start] Shared exact B23 census; {len(LEVELS)} fixed scales; one canonical writer\n'
              f'Output: {run}\nLimits: 20 GiB sampled aggregate RAM; 24 active hours; '
              'SQLite page cache 64 MiB; bounded Python caches\n'
              'No raw snapshots. Committed modules resume; an interrupted module rolls back.\n'
              f'Resume: & "{sys.executable}" "{Path(__file__).resolve()}" --stage run '
              f'--run-dir "{run}" --workers {args.workers} --execute', flush=True)
        last, active_level = [0.], [LEVELS[0]]
        rate_start, rate_fragments = [time.monotonic()], [store.next_fragment]
        def progress(e):
            clock.guard()
            now = time.monotonic()
            if now < last[0]:
                return
            k = active_level[0]
            done = e.db.execute('SELECT COUNT(*) FROM modules WHERE level=?', (k,)).fetchone()[0]
            total = g.summaries[g.root].chars >> k
            size = (run/'shared.sqlite').stat().st_size
            rate = (e.next_fragment-rate_fragments[0])/max(.001, now-rate_start[0])
            event = dict(status='running', level=k, modules_committed=done, modules_total=total,
                         terms=e.next_term, fragments=e.next_fragment, calls_this_session=e.calls,
                         memo_hits_this_session=e.hits, new_proofs_per_second=rate,
                         active_seconds=clock.elapsed, database_bytes=size, peak_rss_bytes=clock.peak)
            atomic(clock.run/'progress.json', event)
            print(f'[shared census 2^{k}] {done:,}/{total:,} committed modules | '
                  f'{e.next_term:,} terms / {e.next_fragment:,} proofs ({rate:,.0f} new/s) | '
                  f'{clock.elapsed/60:.1f} active min | RAM {clock.sample()/2**20:.0f} MiB '
                  f'(peak {clock.peak/2**20:.0f}) | DB {size/2**30:.2f} GiB | workers 1\n'
                  '  ETA unavailable: exact fragment reuse differs by module and scale', flush=True)
            if shutil.disk_usage(run).free < 2 << 30:
                raise RuntimeError('Less than 2 GiB free disk; preserve store and free space before resuming')
            last[0] = now+10
            rate_start[0], rate_fragments[0] = now, e.next_fragment
        store.progress = progress
        try:
            summaries = []
            for k in LEVELS:
                active_level[0], last[0] = k, 0.
                folder = run/('scale-'+str(k))
                folder.mkdir(exist_ok=True)
                if complete(folder, value):
                    print(f'[resume] 2^{k}: complete scale checkpoint rechecked', flush=True)
                    summaries.append(read(folder/'summary.json'))
                    continue
                progress(store)
                rows, groups, summary = core.scale(store, k)
                def write_csv(out):
                    w = csv.DictWriter(out, fieldnames=core.MODULE_COLUMNS, lineterminator='\n')
                    w.writeheader(); w.writerows(rows)
                prior.stream_file(folder/'modules.csv', write_csv, clock.guard)
                atomic(folder/'classes.json', groups)
                atomic(folder/'summary.json', summary)
                atomic(folder/'checkpoint.json', dict(identity_sha256=h,
                       artifacts={n: sha(folder/n) for n in SCALE_NAMES}))
                summaries.append(summary)
                print(f'[scale complete] 2^{k}: {len(rows):,} modules; '
                      f'{summary["mobile_classes"]:,} mobile classes', flush=True)
            counts = dict(terms=store.next_term, fragments=store.next_fragment)
        except BaseException as exc:
            atomic(clock.run/('stop-'+uuid.uuid4().hex+'.json'), dict(error=repr(exc),
                   active_seconds=clock.elapsed, peak_rss_bytes=clock.peak, identity_sha256=h))
            raise
        finally:
            store.close()
            atomic(clock.run/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        result = dict(outcome=prior.outcome(summaries), scales=summaries, shared_store=counts,
                      source_files=hashes, source_scope=value['source_scope'], raw_snapshot_reads=0,
                      B24_source_reads=0, counterfactuals_computed=0, descriptive_only=True)
        atomic(run/'summary.json', result)
        clock.guard()
        artifacts = {}
        for n in names():
            clock.guard()
            artifacts[n] = sha(run/n)
        atomic(run/'manifest.json', dict(schema='hsi-b6i-shared-disk-manifest-v1', identity_sha256=h,
               artifacts=artifacts, outcome=result['outcome'], created_utc=datetime.now(timezone.utc).isoformat(),
               command=[sys.executable, *sys.argv]))
        atomic(clock.run/'progress.json', dict(status='completed', active_seconds=clock.elapsed,
               peak_rss_bytes=clock.peak, workers=0))
    m = sha(run/'manifest.json')
    print(f'[completed] {len(LEVELS)}/{len(LEVELS)} scales | {clock.elapsed/60:.1f} active min | '
          f'peak RAM {clock.peak/2**20:.0f} MiB\nOutcome: {result["outcome"]}\nManifest SHA-256: {m}\n'
          'STOP: independent verify is separate.\n'
          f'Next PowerShell command: & "{sys.executable}" "{Path(__file__).resolve()}" --stage verify '
          f'--run-dir "{run}" --manifest-sha256 {m} --execute', flush=True)
    return 0


def verify(args):
    from v2.predictive_growth import module_mobility_disk_oracle as oracle
    run = args.run_dir.resolve()
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256')
    work, report = run.with_name(run.name+'_verification'), run.with_name(run.name+'_review.json')
    work.mkdir(exist_ok=True)
    with lock(work):
        clock = prior.Clock(work, max(prior.previous_time(run),
                            prior.telemetry(work/'clock.json').get('active_seconds', 0.)))
        m = inventory(run, args.manifest_sha256, clock)
        blobs, hashes = inputs(run/'inputs')
        value = read(run/'identity.json')
        if value != identity(hashes) or m['identity_sha256'] != digest(value):
            raise ValueError('Independent disk census identity differs')
        source = oracle.Source(blobs['B23.bin'], clock.guard)
        receipt = json.loads(blobs['B23.json'])
        if (tuple(receipt['summary'][k] for k in ('chars', 'bits', 'ones')) != source.sums[source.root]
                or receipt.get('snapshot_payload_reads') != 0 or receipt.get('snapshot_payload_writes') != 0
                or receipt.get('independent_snapshot_payload_equality_claim') is not False):
            raise ValueError('Independent source receipt differs')
        last = [0.]
        def progress(phase, done, total):
            now = time.monotonic()
            if now >= last[0]:
                print(f'[independent {phase}] {done:,}/{total:,} | {clock.elapsed/60:.1f} active min | '
                      f'RAM {clock.sample()/2**20:.0f} MiB | workers 1', flush=True)
                last[0] = now+10
        replay = oracle.Replay(run/'shared.sqlite', source, work, clock.guard, progress)
        try:
            if replay.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone() != (digest(value),):
                raise ValueError('Independent shared-store identity differs')
            if [r[0] for r in replay.db.execute('SELECT DISTINCT level FROM modules ORDER BY level')] != [
                    k for k in LEVELS if source.exact and source.sums[source.root][0] >> k]:
                raise ValueError('Independent SQL scale domain differs')
            scales = []
            for k in LEVELS:
                if not complete(run/('scale-'+str(k)), value):
                    raise ValueError('Missing scale checkpoint')
                scales.append(replay.scale(run/('scale-'+str(k)), k))
            counts = replay.proofs()
        finally:
            replay.close()
            atomic(work/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        summaries = [read(run/('scale-'+str(k))/'summary.json') for k in LEVELS]
        expected = dict(outcome=prior.outcome(summaries), scales=summaries, shared_store=counts,
                        source_files=hashes, source_scope=value['source_scope'], raw_snapshot_reads=0,
                        B24_source_reads=0, counterfactuals_computed=0, descriptive_only=True)
        if read(run/'summary.json') != expected or m['outcome'] != expected['outcome']:
            raise ValueError('Independent overall summary differs')
        result = dict(status='verified', manifest_sha256=args.manifest_sha256, scales=scales,
                      shared_store=counts, modules=sum(s['modules'] for s in scales),
                      descriptive_only=True, raw_snapshot_reads=0, B24_source_reads=0)
        if report.exists() and read(report) != result:
            raise ValueError('Existing independent report differs')
        if not report.exists():
            atomic(report, result)
    print(f'Independent review: verified; {len(scales)} scales; {result["modules"]:,} modules\n'
          f'Report: {report}\nSTOP: no intervention or B24 stage starts automatically.', flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('run', 'verify'), required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--source-inputs', type=Path, default=DEFAULT_INPUTS)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=4,
                   help='CPU allowance; canonical SQL construction deliberately uses one shared writer')
    p.add_argument('--manifest-sha256')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if not args.execute:
        print('Dry run; no source opened. Fixed B23 eight-scale shared-disk census.')
        return 0
    try:
        return run(args) if args.stage == 'run' else verify(args)
    except BaseException:
        print(f'[stopped] Preserve {args.run_dir}. Committed modules remain; '
              'resolve the cause and repeat the same command. No budget increase.', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
