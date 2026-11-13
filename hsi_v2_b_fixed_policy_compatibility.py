"""B6l: bounded synthetic fixtures, retained-census diagnostic, separate oracle."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import hsi_v2_b_module_mobility_census as runtime
from v2.predictive_growth import fixed_policy as core
from v2.predictive_growth import fixed_policy_io as io
from v2.predictive_growth.runtime import atomic, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
PLAN = ROOT.parent/'docs/HSI_v2_B6k_Closure_And_B6l_Fixed_Policy_Compatibility_Proposal_v0.1.md'
PLAN_SHA = '6780D35F1AB3D4152C0B6D711CC42F6A7C9D86BCCE32F5BBE78A8711E887367C'
AUTH = ROOT.parent/'msgs/20261019T1728_iban_to-ariadna_b6l-implementation-go.md'
SOURCE = ROOT/'results/hsi_v2/grammar_modules/B23_census_20261019'
CODE = ('hsi_v2_b_fixed_policy_compatibility.py', 'tests/test_fixed_policy.py',
        'hsi_v2_b_module_mobility_census.py', *('v2/predictive_growth/'+n+'.py' for n in
        ('fixed_policy', 'fixed_policy_io', 'fixed_policy_oracle', 'fixed_policy_bank',
         'grammar_module_bank', 'module_mobility_disk', 'module_mobility',
         'operation_state_graph', 'operation_state', 'runtime')))


def code():
    return {n: sha(ROOT/n) for n in CODE}


class Progress:
    def __init__(self, folder):
        self.folder = folder
        self.clock = runtime.Clock(folder/'runtime', runtime.telemetry(folder/'runtime/clock.json').get('active_seconds', 0.))
        self.phase, self.last, self.done, self.total = '', 0., 0, 0

    def guard(self):
        self.clock.guard()
        if shutil.disk_usage(self.folder).free < 2 << 30:
            raise RuntimeError('Less than 2 GiB free disk; preserve checkpoints')
        if self.phase and time.monotonic() >= self.last:
            self.emit()

    def show(self, phase, done, total, force=False):
        now = time.monotonic()
        if phase != self.phase:
            self.phase, self.start, self.first, self.last = phase, now, done, 0.
        self.done, self.total = done, total
        previous = self.last
        self.guard()
        if force and previous == self.last:
            self.emit()

    def emit(self):
        now, done, total, phase = time.monotonic(), self.done, self.total, self.phase
        rate = (done-self.first)/max(.001, now-self.start)
        amount = f'{done:,}/{total:,}' if total else f'{done:,} terms; total not pre-counted'
        eta = f'{(total-done)/rate/60:.1f} min' if rate > 0 and total else 'unavailable: comparison reuse differs by class'
        print(f'[{phase}] {amount} | {self.clock.elapsed/60:.1f} active min | '
              f'{rate:.2f} items/s | ETA {eta} | RAM {self.clock.sample()/2**20:.0f} MiB '
              f'(peak {self.clock.peak/2**20:.0f}) | workers 1', flush=True)
        atomic(self.folder/'runtime/progress.json', dict(phase=phase, completed=done, total=total,
            active_seconds=self.clock.elapsed, peak_rss_bytes=self.clock.peak, status='running'))
        self.last = now+10

    def finish(self):
        self.guard()
        atomic(self.folder/'runtime/progress.json', dict(phase='completed', status='completed',
               active_seconds=self.clock.elapsed, peak_rss_bytes=self.clock.peak))


def fixture_check(path, expected, guard):
    raw = io.small(path, expected); m = json.loads(raw)
    if m['schema'] != 'b6l-synthetic-v1' or m['code'] != code():
        raise ValueError('B6l synthetic code identity differs')
    for n, h in m['artifacts'].items():
        if Path(n).is_absolute() or '..' in Path(n).parts:
            raise ValueError('Unsafe synthetic artifact path')
        guard(); io.small(path.parent/n, h)
        if n.endswith('/checkpoint.json'):
            c = read(path.parent/n)
            for name, checksum in c['artifacts'].items():
                if Path(name).name != name:
                    raise ValueError('Unsafe synthetic case path')
                if sha((path.parent/n).parent/name) != checksum:
                    raise ValueError('Synthetic case artifact differs')
    r = read(path.parent/'report.json')
    if not r['passed'] or r['model_types'] != 253 or len(r['cases']) != 49:
        raise ValueError('Synthetic capability gate failed')
    return raw


def identity(source, db_sha, fixture_sha):
    if sha(PLAN) != PLAN_SHA:
        raise ValueError('Authorized B6l proposal identity differs')
    return dict(schema='b6l-source-v1', code=code(), plan_sha256=PLAN_SHA, authorization_sha256=sha(AUTH),
        parent_manifest_sha256=io.SOURCE_SHA, parent_review_sha256=io.REVIEW_SHA,
        source_database=str((source/'shared.sqlite').resolve()), source_database_sha256=db_sha,
        fixtures_manifest_sha256=fixture_sha, depth=21, threshold_chars=100_000_000,
        seed=0, absolute_suffix=1, levels=list(io.LEVELS), classes=668, occurrences=5900,
        limits=dict(runtime.LIMITS, worker_rss_policy='one-shared-writer', free_disk_min_bytes=2 << 30),
        raw_snapshot_reads=0, B24_reads=0, retrospective=True, descriptive_only=True,
        python=sys.version, platform=platform.platform())


def saved_inputs(run, source, progress):
    blobs, db_sha = io.inputs(source, progress.guard)
    for name, raw in blobs.items():
        p = run/'inputs'/name
        if p.exists() and p.read_bytes() != raw:
            raise ValueError('Saved source input differs: '+name)
        if not p.exists():
            atomic(p, raw)
    classes, rows = io.corpus(run/'inputs')
    return db_sha, classes, rows


def manifest_names(classes):
    return ['identity.json', 'model.json', 'summary.json', 'occurrences.csv', 'classes.json', 'mask_freeze.json',
        'inputs/parent_manifest', 'inputs/parent_review', 'inputs/fixtures_manifest.json',
        *(f'inputs/band-{ell}/{n}' for ell in io.LEVELS for n in ('classes.json', 'modules.csv')),
        *(f'{phase}/{c["key"]}/{n}' for phase in ('mask', 'content') for c in classes
          for n in ('result.json', 'checkpoint.json'))]


def inventory(run, expected, classes, progress):
    io.small(run/'manifest.json', expected); m = read(run/'manifest.json')
    if set(m['artifacts']) != set(manifest_names(classes)):
        raise ValueError('Completed manifest domain differs')
    if io.artifacts(run, m['artifacts'], progress.guard) != m['artifacts']:
        raise ValueError('Completed run artifact identity differs')
    return m


def execute(args):
    run = args.run_dir.resolve(); source = args.source_run.resolve()
    if run == source or source in run.parents or run in source.parents:
        raise ValueError('New run must be separate from the immutable source')
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Nonempty unidentified directory; preserve it and choose a new one')
    if not (run/'identity.json').exists() and (not args.fixtures_manifest or not args.fixtures_manifest_sha256):
        raise ValueError('Supply --fixtures-manifest and --fixtures-manifest-sha256')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        p = Progress(run)
        if (run/'identity.json').exists():
            value = read(run/'identity.json')
            if value['source_database'] != str(source/'shared.sqlite'):
                raise ValueError('Resumed source path differs')
            fixture_sha = value['fixtures_manifest_sha256']
            if args.fixtures_manifest_sha256 and args.fixtures_manifest_sha256 != fixture_sha:
                raise ValueError('Resumed fixture identity differs')
            io.small(run/'inputs/fixtures_manifest.json', fixture_sha)
            if read(run/'inputs/fixtures_manifest.json')['code'] != code():
                raise ValueError('Resumed synthetic/code identity differs')
        else:
            fixture = fixture_check(args.fixtures_manifest.resolve(), args.fixtures_manifest_sha256, p.guard)
            # Bind identity before writing resumable work; inputs remain separately checked.
            m = json.loads(io.small(source/'manifest.json', io.SOURCE_SHA))
            fixture_sha = args.fixtures_manifest_sha256
            value = identity(source, m['artifacts']['shared.sqlite'], fixture_sha)
            atomic(run/'identity.json', value)
            atomic(run/'inputs/fixtures_manifest.json', fixture)
        if value != identity(source, value['source_database_sha256'], fixture_sha):
            raise ValueError('B6l code/design/execution identity differs')
        p.show('input integrity / existing census', 0, 1, True)
        db_sha, classes, rows = saved_inputs(run, source, p)
        if db_sha != value['source_database_sha256']:
            raise ValueError('Source dictionary binding differs')
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'), classes, p)
            p.finish()
            print('Already completed; manifest SHA-256: '+sha(run/'manifest.json'), flush=True)
            return 0
        print(f'[start] B6l; 668 complete classes / 5,900 occurrences; 253 fixed model types\n'
              f'Output: {run}\nLimits: 20 GiB RSS / 24 active h; one shared writer; no raw snapshots\n'
              'Completed class checkpoints resume; interrupted comparisons restart.\n'
              f'Resume: & "{sys.executable}" "{Path(__file__).resolve()}" --stage run --run-dir "{run}" --execute', flush=True)
        g, candidates, frozen = core.model()
        model = dict(frozen=frozen, nodes=g.nodes, roots=[dict(n=n, j=j, node=r) for (n, j), r in candidates.items()])
        if (run/'model.json').exists() and read(run/'model.json') != json.loads(json.dumps(model)):
            raise ValueError('Frozen model differs')
        if not (run/'model.json').exists():
            atomic(run/'model.json', model)
        bind = digest(dict(identity=digest(value), model_sha256=sha(run/'model.json')))
        s = core.Source(source/'shared.sqlite', run/'work.sqlite', p.guard)
        try:
            p.show('mask metadata / read-only dictionary', 0, 0, True)
            s.shapes(lambda n: p.show('mask metadata / read-only dictionary', n, 0))
            compare = core.Compare(s, g)
            masks = {}
            for i, c in enumerate(classes):
                folder = run/'mask'/c['key']
                desc = io.committed(folder, bind)
                if desc is None:
                    f = s.features(c['masks'], c['chars'])
                    desc = core.descriptor(f, frozen, c['masks'], compare, candidates)
                    s.work.commit(); io.save(folder, desc, bind)
                masks[c['key']] = desc
                p.show('complete-mask comparisons', i+1, len(classes))
            freeze = dict(identity=bind, descriptors_sha256=digest(masks), phase='masks-only-complete')
            if (run/'mask_freeze.json').exists() and read(run/'mask_freeze.json') != freeze:
                raise ValueError('Mask-only freeze differs')
            if not (run/'mask_freeze.json').exists():
                atomic(run/'mask_freeze.json', freeze)
            answers = {}
            content_bind = digest(dict(identity=bind, mask_freeze=freeze))
            for i, c in enumerate(classes):
                folder = run/'content'/c['key']; result = io.committed(folder, content_bind)
                if result is None:
                    result = core.content_result(masks[c['key']], c['contents'], compare, candidates)
                    s.work.commit(); io.save(folder, result, content_bind)
                answers[c['key']] = result
                p.show('complete-word comparisons / residuals', i+1, len(classes))
        finally:
            s.close()
        compatible = sum(a['state'] in core.STATES[2:4] for a in answers.values())
        if compatible > 253:
            raise ValueError('Finite-library class bound violated')
        summary, output = io.readout(classes, rows, answers)
        atomic(run/'classes.json', [dict(key=c['key'], ell=c['ell'], **answers[c['key']]) for c in classes])
        atomic(run/'occurrences.csv', io.csv_bytes(output)); atomic(run/'summary.json', summary)
        atomic(run/'manifest.json', dict(schema='b6l-manifest-v1', identity_sha256=sha(run/'identity.json'),
            outcome=summary['outcome'], artifacts=io.artifacts(run, manifest_names(classes), p.guard),
            cache_note='work.sqlite is an expendable acceleration cache, not result evidence',
            active_seconds=p.clock.elapsed, peak_rss_bytes=p.clock.peak,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]))
        p.finish()
        h = sha(run/'manifest.json')
        print(f'Outcome: {summary["outcome"]}\nManifest SHA-256: {h}\nSTOP: verify separately; no B24 stage follows.\n'
              f'Next PowerShell command: & "{sys.executable}" "{Path(__file__).resolve()}" --stage verify '
              f'--run-dir "{run}" --manifest-sha256 {h} --execute', flush=True)
    return 0


def verify(args):
    from v2.predictive_growth import fixed_policy_oracle as oracle
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256')
    run = args.run_dir.resolve(); review = run.with_name(run.name+'_verification')
    review.mkdir(parents=True, exist_ok=True)
    with lock(review):
        p = Progress(review); value = read(run/'identity.json')
        source = Path(value['source_database']).parent
        if value != identity(source, value['source_database_sha256'], value['fixtures_manifest_sha256']):
            raise ValueError('Independent B6l execution identity differs')
        classes, rows = io.corpus(run/'inputs')
        m = inventory(run, args.manifest_sha256, classes, p)
        blobs, db_sha = io.inputs(source, p.guard)
        if db_sha != value['source_database_sha256']:
            raise ValueError('Independent source database binding differs')
        for n, raw in blobs.items():
            if (run/'inputs'/n).read_bytes() != raw:
                raise ValueError('Independent source-copy binding differs')
        review_identity = dict(manifest=args.manifest_sha256, code=code())
        if (review/'identity.json').exists() and read(review/'identity.json') != review_identity:
            raise ValueError('Independent review identity differs; preserve it and use matching code')
        atomic(review/'identity.json', review_identity)
        g, candidates, frozen = oracle.reference()
        if read(run/'model.json')['frozen'] != frozen:
            raise ValueError('Whole-word P model differs from frozen model')
        bind = digest(dict(identity=digest(value), model_sha256=sha(run/'model.json')))
        masks = {c['key']: io.committed(run/'mask'/c['key'], bind) for c in classes}
        freeze = dict(identity=bind, descriptors_sha256=digest(masks), phase='masks-only-complete')
        if read(run/'mask_freeze.json') != freeze:
            raise ValueError('Independent mask freeze differs')
        content_bind = digest(dict(identity=bind, mask_freeze=freeze))
        ref = oracle.Oracle(source/'shared.sqlite', review/'oracle.sqlite', g, p.guard)
        answers = {}
        try:
            for i, c in enumerate(classes):
                folder = review/c['key']; expected = io.committed(folder, digest(review_identity))
                if expected is None:
                    expected = ref.classify(c['masks'], c['contents'], c['chars'], frozen, candidates)
                    ref.work.commit(); io.save(folder, expected, digest(review_identity))
                actual = io.committed(run/'content'/c['key'], content_bind, expected)
                mask_expected = {k: v for k, v in expected.items() if k != 'content_difference'}
                if expected['state'] in ('model-compatible-identical-word', 'same-mask-content-mismatch'):
                    mask_expected['state'] = 'mask-compatible'
                if masks[c['key']] != mask_expected:
                    raise ValueError('Independent mask decision differs: '+c['key'])
                answers[c['key']] = actual
                p.show('independent P / paired exact comparison', i+1, len(classes))
        finally:
            ref.close()
        summary, output = io.readout(classes, rows, answers)
        expected_classes = [dict(key=c['key'], ell=c['ell'], **answers[c['key']]) for c in classes]
        if (read(run/'summary.json') != summary or read(run/'classes.json') != expected_classes
                or (run/'occurrences.csv').read_bytes() != io.csv_bytes(output)):
            raise ValueError('Complete independent readout/accounting differs')
        if sha(run/'manifest.json') != args.manifest_sha256:
            raise ValueError('Result manifest changed during verification')
        p.finish()
        report = run.with_name(run.name+'_review.json')
        atomic(report, dict(status='verified', manifest_sha256=args.manifest_sha256, classes=len(classes),
            occurrences=len(rows), bands=len(io.LEVELS), code=code(),
            method='whole-word simultaneous P / paired source-model bisimulation / independent inverse',
            kernel_reuse='audited Graph/P and canonical source format; not a second provenance replay',
            active_seconds=p.clock.elapsed, peak_rss_bytes=p.clock.peak,
            result_artifacts=m['artifacts'], scope='finite fixed-policy compatibility only'))
        print(f'Independent review: verified; {len(classes):,} classes; {len(rows):,} occurrences\nReport: {report}\n'
              'STOP: no B24 intervention or scientific interpretation starts automatically.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('fixtures', 'run', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, default=SOURCE)
    parser.add_argument('--fixtures-manifest', type=Path)
    parser.add_argument('--fixtures-manifest-sha256')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: no inputs opened or outputs written. Add --execute.'); return 0
    if args.stage == 'fixtures':
        from v2.predictive_growth import fixed_policy_bank as bank
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with lock(args.run_dir):
            p = Progress(args.run_dir)
            report = bank.run(args.run_dir, code(), p.guard, lambda d, t: p.show('synthetic ONLY', d, t))
            p.finish()
            print(f'Synthetic capability gate: {report["passed"]}; {len(report["cases"])} literal/compressed cases\n'
                  f'Manifest SHA-256: {sha(args.run_dir/"manifest.json")}\nNo HSI stage starts automatically.', flush=True)
        return 0
    return execute(args) if args.stage == 'run' else verify(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f'[stopped] {error}\nPreserve the run; resolve the cause and repeat the same command. No budget expansion.', flush=True)
        raise
