"""B6j: synthetic preflight, retained B23 macro census, and separate replay."""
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

import hsi_v2_b_module_mobility_census_disk as io
from v2.predictive_growth import grammar_modules as core
from v2.predictive_growth import module_mobility_disk as storage
from v2.predictive_growth.runtime import atomic, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
PLAN = ROOT.parent/'docs/HSI_v2_B6i_Closure_And_B6j_Grammar_Module_Proposal_v0.1.md'
AUTH = ROOT.parent/'msgs/20261019T1329_iban_to-ariadna_b6j-grammar-modules-go.md'
LEVELS = list(core.LEVELS)
CODE = (*io.CODE, 'hsi_v2_b_grammar_module_census.py', 'tests/test_grammar_modules.py',
        *('v2/predictive_growth/'+n+'.py' for n in ('grammar_modules', 'grammar_modules_oracle', 'grammar_module_bank')))
FILES = ('anchors.jsonl', 'modules.csv', 'classes.json', 'gaps.json', 'summary.json')
DEFAULT_INPUTS = ROOT/'results/hsi_v2/module_mobility/B23_census_20261018_disk1/inputs'


def write_band(folder, values, guard):
    folder.mkdir(parents=True, exist_ok=True)
    anchors, rows, groups, gaps, summary = values
    io.prior.json_lines(folder/'anchors.jsonl', anchors, guard)
    def write(out):
        w = csv.DictWriter(out, fieldnames=core.FIELDS, lineterminator='\n'); w.writeheader()
        for r in rows:
            guard()
            w.writerow({**r, 'components': json.dumps(r['components'], separators=(',', ':'))})
    io.prior.stream_file(folder/'modules.csv', write, guard)
    for name, data in (('classes', groups), ('gaps', gaps), ('summary', summary)):
        atomic(folder/(name+'.json'), data)


def code():
    return {n: sha(ROOT/n) for n in CODE}


def check_fixtures(path, expected, guard):
    raw = io.prior.checked(path, expected, 8 << 20)
    m = json.loads(raw)
    if m['schema'] != 'b6j-synthetic-bank-v1' or m['code'] != code():
        raise ValueError('Synthetic bank code identity differs')
    for n, h in m['artifacts'].items():
        guard()
        if Path(n).is_absolute() or '..' in Path(n).parts or sha(path.parent/n) != h:
            raise ValueError('Synthetic bank artifact differs: '+n)
    report = read(path.parent/'report.json')
    if not report['passed'] or len(report['cases']) != 32:
        raise ValueError('Synthetic capability gate did not pass')
    return raw, (path.parent/'report.json').read_bytes()


def identity(hashes, fixture_sha):
    return dict(schema='hsi-b6j-grammar-macros-v1', source_files=hashes, parent_manifest_sha256=io.B5_SHA,
        code=code(), plan_sha256=sha(PLAN), authorization_sha256=sha(AUTH), levels=LEVELS,
        domain='all-inclusion-maximal-matched-subexpressions-in-[L,4L)',
        anchors='multiples-of-L-for-complete-discovery-only-not-module-boundaries',
        limits=dict(io.prior.LIMITS, worker_rss_policy='one-shared-canonical-writer'),
        fixtures_manifest_sha256=fixture_sha, retrospective=True, descriptive_only=True,
        python=sys.version, platform=platform.platform(), sqlite=sqlite3.sqlite_version,
        raw_snapshot_reads=0, B24_source_reads=0,
        counterfactuals_computed=0, source_scope='retained-B23-state-only')


def names():
    return ['identity.json', 'summary.json', 'shared.sqlite', 'inputs/B23.bin', 'inputs/B23.json',
            'inputs/parent_manifest.json', 'inputs/fixtures_manifest.json', 'inputs/fixtures_report.json',
            *('band-'+str(k)+'/'+n for k in LEVELS for n in (*FILES, 'checkpoint.json'))]


def checkpoint(folder, value):
    p = folder/'checkpoint.json'
    if not p.exists():
        return False
    if read(p) != dict(identity_sha256=digest(value), artifacts={n: sha(folder/n) for n in FILES}):
        raise ValueError('B6j band checkpoint differs')
    return True


def inventory(run, expected, clock):
    io.prior.checked(run/'manifest.json', expected, 8 << 20)
    m = read(run/'manifest.json')
    if set(m['artifacts']) != set(names()):
        raise ValueError('B6j manifest domain differs')
    for n, h in m['artifacts'].items():
        clock.guard()
        if sha(run/n) != h:
            raise ValueError('B6j artifact differs: '+n)
    return m


def run(args):
    run = args.run_dir.resolve()
    if not (run/'identity.json').exists() and (not args.fixtures_manifest or not args.fixtures_manifest_sha256):
        raise ValueError('Supply --fixtures-manifest and --fixtures-manifest-sha256')
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Nonempty unidentified directory; preserve it and choose a new one')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        previous = io.prior.telemetry(run/'runtime/clock.json').get('active_seconds', 0.)
        clock = io.prior.Clock(run/'runtime', previous)
        clock.guard()
        if (run/'identity.json').exists():
            value = read(run/'identity.json')
            blobs, hashes = io.inputs(run/'inputs')
            fixture_sha = value['fixtures_manifest_sha256']
            io.prior.checked(run/'inputs/fixtures_manifest.json', fixture_sha, 8 << 20)
        else:
            fm, fr = check_fixtures(args.fixtures_manifest.resolve(), args.fixtures_manifest_sha256, clock.guard)
            blobs, hashes = io.inputs(args.source_inputs.resolve())
            fixture_sha = args.fixtures_manifest_sha256
            value = identity(hashes, fixture_sha)
            atomic(run/'identity.json', value)
            for n, raw in {**blobs, 'fixtures_manifest.json': fm, 'fixtures_report.json': fr}.items():
                atomic(run/'inputs'/n, raw)
        if value != identity(hashes, fixture_sha):
            raise ValueError('B6j source/code/design identity differs')
        fm = read(run/'inputs/fixtures_manifest.json')
        if fm['code'] != code() or sha(run/'inputs/fixtures_report.json') != fm['artifacts']['report.json']:
            raise ValueError('Saved synthetic gate evidence differs')
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'), clock)
            print('Already completed; manifest SHA-256: '+sha(run/'manifest.json'), flush=True)
            return 0
        g = io.prior.receipt_check(blobs['B23.bin'], json.loads(blobs['B23.json']))
        nav = core.Navigator(g, clock.guard)
        store = storage.Store(run/'shared.sqlite', g, clock.guard)
        old = store.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
        if old is not None and old != (digest(value),):
            store.close(); raise ValueError('B6j store identity differs')
        store.db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)', ('identity', digest(value))); store.db.commit()
        print(f'[start] B6j retained B23; eight fixed macro bands; intrinsic matching, open fringe unchanged\n'
              f'Output: {run}\nLimits: 20 GiB sampled aggregate RSS, 24 active h; one shared writer\n'
              'Anchors are navigation probes, not module cuts. No raw snapshots or B24 intervention.\n'
              f'Resume: & "{sys.executable}" "{Path(__file__).resolve()}" --stage run --run-dir "{run}" --workers 1 --execute', flush=True)
        phase, done, total, level, last, since, baseline = ['navigation'], [0], [0], [LEVELS[0]], [0.], [time.monotonic()], [0]
        def show(e=None):
            clock.guard()
            now = time.monotonic()
            if now < last[0]:
                return
            rate = max(0, done[0]-baseline[0])/max(.001, now-since[0])
            event = dict(status='running', phase=phase[0], level=level[0], completed=done[0], total=total[0],
                         rate_per_second=rate, active_seconds=clock.elapsed, navigation_visits=nav.visits,
                         terms=store.next_term, fragments=store.next_fragment, peak_rss_bytes=clock.peak)
            atomic(clock.run/'progress.json', event)
            print(f'[{phase[0]} / 2^{level[0]}] {done[0]:,}/{total[0]:,} | {clock.elapsed/60:.1f} active min | '
                  f'{rate:.2f} items/s | RAM {clock.sample()/2**20:.0f} MiB (peak {clock.peak/2**20:.0f}) | '
                  f'{store.next_fragment:,} proofs | workers 1\n'
                  '  ETA unavailable: ancestor depth and exact proof reuse differ by item', flush=True)
            if shutil.disk_usage(run).free < 2 << 30:
                raise RuntimeError('Less than 2 GiB free disk; preserve checkpoints')
            last[0], since[0], baseline[0] = now+10, now, done[0]
        def progress(p, d, t):
            if phase[0] != p:
                phase[0], since[0], baseline[0], last[0] = p, time.monotonic(), 0, 0.
            done[0], total[0] = d, t
            show()
        store.progress = show
        # Long navigation queries also surface telemetry, not only completed anchors.
        nav.guard = show
        summaries = []
        try:
            for k in LEVELS:
                level[0], last[0], since[0], baseline[0] = k, 0., time.monotonic(), 0
                phase[0], done[0], total[0] = 'navigation', 0, core.anchor_count(nav.size, k)
                folder = run/('band-'+str(k))
                if checkpoint(folder, value):
                    summaries.append(read(folder/'summary.json'))
                    print(f'[resume] 2^{k}: complete band rechecked', flush=True)
                    continue
                show()
                values = core.census(store, nav, k, progress)
                write_band(folder, values, clock.guard)
                atomic(folder/'checkpoint.json', dict(identity_sha256=digest(value), artifacts={n: sha(folder/n) for n in FILES}))
                summaries.append(values[-1])
                print(f'[band complete] 2^{k}: {values[-1]["selected_modules"]:,} matched macro modules; '
                      f'{values[-1]["mobile_classes"]:,} mobile classes', flush=True)
            counts = dict(terms=store.next_term, fragments=store.next_fragment)
        except BaseException as exc:
            atomic(clock.run/('stop-'+uuid.uuid4().hex+'.json'), dict(error=repr(exc), active_seconds=clock.elapsed,
                   peak_rss_bytes=clock.peak, identity_sha256=digest(value)))
            raise
        finally:
            store.close()
            atomic(clock.run/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        summary = dict(outcome='descriptive-grammar-module-census-completed', bands=summaries,
            shared_store=counts, source_files=hashes, source_delta=g.summaries[g.root].delta,
            source_low=g.summaries[g.root].low, raw_snapshot_reads=0, B24_source_reads=0,
            counterfactuals_computed=0, descriptive_only=True)
        atomic(run/'summary.json', summary)
        artifacts = {}
        for n in names():
            clock.guard(); artifacts[n] = sha(run/n)
        atomic(run/'manifest.json', dict(schema='b6j-manifest-v1', identity_sha256=digest(value), artifacts=artifacts,
            outcome=summary['outcome'], command=[sys.executable, *sys.argv], created_utc=datetime.now(timezone.utc).isoformat()))
        atomic(clock.run/'progress.json', dict(status='completed', active_seconds=clock.elapsed, peak_rss_bytes=clock.peak, workers=0))
    h = sha(run/'manifest.json')
    print(f'[completed] {len(LEVELS)}/{len(LEVELS)} bands | {clock.elapsed/60:.1f} active min | '
          f'peak RAM {clock.peak/2**20:.0f} MiB\nOutcome: {summary["outcome"]}\nManifest SHA-256: {h}\n'
          'STOP: independent verify is separate; no B24 stage follows.\n'
          f'Next PowerShell command: & "{sys.executable}" "{Path(__file__).resolve()}" --stage verify '
          f'--run-dir "{run}" --manifest-sha256 {h} --execute', flush=True)
    return 0


def verify(args):
    from v2.predictive_growth import grammar_modules_oracle as oracle
    from v2.predictive_growth.module_mobility_disk_oracle import Replay, Source
    run = args.run_dir.resolve()
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256 using the complete command printed after run')
    work, report = run.with_name(run.name+'_verification'), run.with_name(run.name+'_review.json')
    work.mkdir(exist_ok=True)
    with lock(work):
        previous = max(io.prior.telemetry(run/'runtime/clock.json').get('active_seconds', 0.),
                       io.prior.telemetry(work/'clock.json').get('active_seconds', 0.))
        clock = io.prior.Clock(work, previous)
        m = inventory(run, args.manifest_sha256, clock)
        blobs, hashes = io.inputs(run/'inputs')
        value = read(run/'identity.json')
        if value != identity(hashes, value['fixtures_manifest_sha256']) or m['identity_sha256'] != digest(value):
            raise ValueError('B6j verification identity differs')
        fm = json.loads(io.prior.checked(run/'inputs/fixtures_manifest.json', value['fixtures_manifest_sha256'], 8 << 20))
        if sha(run/'inputs/fixtures_report.json') != fm['artifacts']['report.json'] or fm['code'] != code():
            raise ValueError('B6j fixture evidence differs')
        source = Source(blobs['B23.bin'], clock.guard)
        r = json.loads(blobs['B23.json'])
        if (source.sums[source.root] != tuple(r['summary'][k] for k in ('chars', 'bits', 'ones'))
                or r['snapshot_payload_reads'] != 0 or r['snapshot_payload_writes'] != 0
                or r['independent_snapshot_payload_equality_claim'] is not False):
            raise ValueError('Independent retained source receipt differs')
        last = [0.]
        def progress(phase, d, t):
            now = time.monotonic()
            if now >= last[0]:
                print(f'[independent {phase}] {d:,}/{t:,} | {clock.elapsed/60:.1f} cumulative active min | '
                      f'RAM {clock.sample()/2**20:.0f} MiB | workers 1', flush=True)
                last[0] = now+10
        replay = Replay(run/'shared.sqlite', source, work, clock.guard, progress)
        nav = oracle.Navigation(source, clock.guard)
        try:
            if nav.measures[source.root] != tuple(r['summary'][k] for k in ('delta', 'low', 'high')):
                raise ValueError('Independent source balance receipt differs')
            if replay.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone() != (digest(value),):
                raise ValueError('B6j shared store binding differs')
            if replay.db.execute('SELECT COUNT(*) FROM modules').fetchone() != (0,):
                raise ValueError('Unrelated dyadic modules in B6j store')
            for table in ('anchors', 'grammar_modules'):
                if any(k not in LEVELS for (k,) in replay.db.execute('SELECT DISTINCT level FROM '+table)):
                    raise ValueError('Unregistered grammar band')
            bands = []
            for k in LEVELS:
                if not checkpoint(run/('band-'+str(k)), value):
                    raise ValueError('Missing B6j band checkpoint')
                bands.append(oracle.verify_band(replay, nav, run/('band-'+str(k)), k))
            counts = replay.proofs()
        finally:
            replay.close()
            atomic(work/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        expected = dict(outcome='descriptive-grammar-module-census-completed', bands=[read(run/('band-'+str(k))/'summary.json') for k in LEVELS],
            shared_store=counts, source_files=hashes, source_delta=nav.measures[source.root][0],
            source_low=nav.measures[source.root][1], raw_snapshot_reads=0, B24_source_reads=0,
            counterfactuals_computed=0, descriptive_only=True)
        if read(run/'summary.json') != expected or m['outcome'] != expected['outcome']:
            raise ValueError('B6j overall summary differs')
        result = dict(status='verified', manifest_sha256=args.manifest_sha256, bands=bands, shared_store=counts,
                      modules=sum(b['modules'] for b in bands), descriptive_only=True, counterfactuals_computed=0)
        if report.exists() and read(report) != result:
            raise ValueError('Existing B6j review differs')
        if not report.exists():
            atomic(report, result)
    print(f'Independent review: verified; {len(bands)} bands; {result["modules"]:,} modules\nReport: {report}\n'
          'STOP: no B24 intervention or next stage starts automatically.', flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('fixtures', 'run', 'verify'), required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--source-inputs', type=Path, default=DEFAULT_INPUTS)
    p.add_argument('--fixtures-manifest', type=Path)
    p.add_argument('--fixtures-manifest-sha256')
    p.add_argument('--manifest-sha256')
    p.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if not args.execute:
        print('Dry run; no source opened. B6j fixed matched macro-subexpression census.')
        return 0
    try:
        if args.stage == 'fixtures':
            from v2.predictive_growth.grammar_module_bank import run_bank
            return run_bank(args.run_dir.resolve())
        return run(args) if args.stage == 'run' else verify(args)
    except BaseException:
        print(f'[stopped] Preserve {args.run_dir}. Resolve the cause, then repeat the complete command; '
              'no silent budget enlargement.', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
