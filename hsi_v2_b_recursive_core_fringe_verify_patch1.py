"""B6m verifier-only Patch 1; original prepare/analyse artifacts stay immutable."""
import argparse
from datetime import datetime, timezone
import itertools
from pathlib import Path
import sys
import time

import hsi_v2_b_recursive_core_fringe as legacy
from v2.predictive_growth import fixed_policy_oracle as model_oracle
from v2.predictive_growth import recursive_core_fringe_oracle as original
from v2.predictive_growth import recursive_core_fringe_verify_patch1 as patch
from v2.predictive_growth.runtime import atomic, digest, lock, read, sha


ROOT = legacy.ROOT
NEW_CODE = ('hsi_v2_b_recursive_core_fringe_verify_patch1.py',
            'v2/predictive_growth/recursive_core_fringe_verify_patch1.py',
            'tests/test_recursive_core_fringe_verify_patch1.py')


def code():
    return {name: sha(ROOT/name) for name in (*legacy.CODE, *NEW_CODE)}


class Progress(legacy.Progress):
    def __init__(self, folder):
        super().__init__(folder)
        self.reader, self.item, self.phase_start = None, '', self.clock.elapsed

    def show(self, phase, done, total, force=False):
        if phase != self.phase:
            self.phase_start = self.clock.elapsed
        super().show(phase, done, total, force)

    def emit(self):
        seconds = max(.001, self.clock.elapsed-self.phase_start)
        rate = (self.done-self.first)/seconds
        words = self.reader.words if self.reader is not None else None
        work = dict(calls=words.calls, new_words=words.created, rebased_ranges=words.normalized) if words else {}
        detail = f' | {self.item}' if self.item else ''
        if work:
            detail += f' | {work["calls"]:,} canonical calls; {work["new_words"]:,} new words'
        print(f'[{self.phase}] {self.done:,}/{self.total:,} | {self.clock.elapsed/60:.1f} active min | '
              f'{rate:.4f} items/s | ETA unavailable: compressed proof costs differ by item | '
              f'RAM {self.clock.sample()/2**20:.0f} MiB (peak {self.clock.peak/2**20:.0f}) | workers 1'+detail,
              flush=True)
        atomic(self.folder/'runtime/progress.json', dict(status='running', phase=self.phase,
            completed=self.done, total=self.total, item=self.item, canonical_work=work,
            active_seconds=self.clock.elapsed, peak_rss_bytes=self.clock.peak))
        self.last = time.monotonic()+10


def prepared(args, guard):
    """Same frozen checks; reuse the just-verified plan digest, not a second scan."""
    parent = args.prepared_run.resolve()
    manifest = legacy.inventory(parent, args.prepared_manifest_sha256, guard, 'prepare')
    v = read(parent/'identity.json'); source = Path(v['source_database']).parent
    if manifest['code'] != legacy.code() or v != legacy.identity(source, Path(v['compatibility_run']),
            v['source_database_sha256'], v['fixtures_manifest_sha256']):
        raise ValueError('Frozen prepare identity differs')
    blobs, checksum = legacy.prior_inputs(source, Path(v['compatibility_run']), guard)
    if checksum != v['source_database_sha256']:
        raise ValueError('Bound source dictionary changed')
    if any((parent/'inputs'/n).read_bytes() != raw for n, raw in blobs.items()):
        raise ValueError('Frozen input copies differ from pinned predecessors')
    if sha(parent/'inputs/fixtures_manifest.json') != v['fixtures_manifest_sha256']:
        raise ValueError('Frozen synthetic capability identity differs')
    if read(parent/'mask_freeze.json') != dict(identity=digest(v),
            classes_sha256=manifest['artifacts']['classes.json'], costs_sha256=manifest['artifacts']['costs.json'],
            plan_database_sha256=manifest['artifacts']['plan.sqlite'], content_comparisons_performed=0,
            supports='ordered grammar DAG with cumulative char/bit offsets'):
        raise ValueError('Complete mask freeze differs')
    return parent, v


def check_tables(reader, frozen, candidates, progress):
    check = original.Check(reader, frozen, candidates)
    # Only committed checks in this version-bound private workspace may resume.
    for label, action in (('auxiliary definitions', reader.auxiliaries), ('grammar definitions', check.grammars)):
        progress.show(label, 0, 1, True)
        if not reader.work.execute('SELECT 1 FROM checked WHERE kind=? AND id=0', (label,)).fetchone():
            action()
            reader.work.execute('INSERT INTO checked VALUES(?,0)', (label,))
            reader.work.commit()
        progress.show(label, 1, 1, True)
    return check


def replay(run, parent, pv, value, review, progress, classes, rows):
    io, output = legacy.io, legacy.output
    g, candidates, frozen = model_oracle.reference(); costs = read(parent/'costs.json')
    if read(parent/'model.json')['frozen'] != frozen:
        raise ValueError('Independent whole-word library differs')
    plans, descs = read(parent/'classes.json'), {}
    reader = patch.Reader(Path(pv['source_database']), parent/'plan.sqlite', review/'mask.sqlite', g, progress.guard)
    progress.reader = reader
    try:
        check = check_tables(reader, frozen, candidates, progress)
        progress.show('independent maximality / ordered coverage', 0, len(classes), True)
        for i, c in enumerate(classes):
            progress.item = c['key']; d = plans[c['key']]
            roots, gid = check.plan(d['plan_id'])
            expected = output.descriptor(check.grammar(gid), d['plan_id'], gid)
            if not reader.same(roots, c['masks']) or expected != d or gid != d['grammar_root']:
                raise ValueError('Independent complete mask/root accounting differs')
            descs[c['key']] = expected; reader.work.commit()
            progress.show('independent maximality / ordered coverage', i+1, len(classes))
        reader.codec_candidates = candidates
        progress.show('independent codec decoding / cost', 0, len(io.LEVELS)*3, True)
        for i, ell in enumerate(io.LEVELS):
            for j, mode in enumerate(output.MODES):
                ordinal = 3*i+j; progress.item = f'band {ell} / {mode}'
                if not reader.work.execute("SELECT 1 FROM checked WHERE kind='complete-codec' AND id=?", (ordinal,)).fetchone():
                    original.verify_codec(reader, mode, f'band-{ell}', output.ordered(classes, rows, ell),
                        costs[str(ell)][mode], 8*(parent/'model.json').stat().st_size, ordinal)
                    reader.work.execute("INSERT INTO checked VALUES('complete-codec',?)", (ordinal,))
                    reader.work.commit()
                progress.show('independent codec decoding / cost', ordinal+1, len(io.LEVELS)*3)
    finally:
        progress.reader = None; reader.close()
    reader = patch.Reader(Path(pv['source_database']), run/'analysis.sqlite', review/'content.sqlite', g, progress.guard)
    progress.reader = reader; answers = {}
    try:
        check = check_tables(reader, frozen, candidates, progress)
        frozen_db = original.readonly(parent/'plan.sqlite')
        try:
            for a, b in itertools.zip_longest(frozen_db.execute('SELECT * FROM grammar ORDER BY id'),
                                             reader.certificate.execute('SELECT * FROM grammar ORDER BY id')):
                progress.guard()
                if a != b:
                    raise ValueError('Frozen grammar changed between stages')
        finally:
            frozen_db.close()
        progress.show('independent full-core content / residuals', 0, len(classes), True)
        for i, c in enumerate(classes):
            progress.item = c['key']; actual = io.committed(run/'content'/c['key'], digest(value))
            roots, gid = check.score(actual['score_id'])
            if gid != descs[c['key']]['grammar_root'] or not reader.same(roots, c['contents']):
                raise ValueError('Independent core content/root binding differs')
            counts = reader.certificate.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?',
                                                (actual['score_id'],)).fetchone()
            expected = output.answer(descs[c['key']], actual['score_id'], counts)
            if expected != actual:
                raise ValueError('Independent content/multiplicity accounting differs')
            answers[c['key']] = expected; reader.work.commit()
            progress.show('independent full-core content / residuals', i+1, len(classes))
    finally:
        progress.reader = None; reader.close()
    summary, flat = output.readout(classes, rows, answers, costs, io.LEVELS)
    if (read(run/'summary.json') != summary or (run/'occurrences.csv').read_bytes() != io.csv_bytes(flat)
            or read(run/'classes.json') != [dict(key=c['key'], ell=c['ell'], **answers[c['key']]) for c in classes]):
        raise ValueError('Independent complete readout differs')


def verify(args):
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256')
    run = args.run_dir.resolve(); value = read(run/'identity.json')
    if value['code'] != legacy.code():
        raise ValueError('Frozen producer code identity differs')
    args.prepared_run = Path(value['prepared_run']); args.prepared_manifest_sha256 = value['prepared_manifest_sha256']
    review = run.with_name(run.name+'_verification_patch1')
    report = run.with_name(run.name+'_review_patch1.json')
    review.mkdir(parents=True, exist_ok=True)
    verifier = code()
    with lock(review):
        legacy.bind(review, dict(schema='b6m-verifier-patch1-v1', verifier_code=verifier,
            producer_code=legacy.code(), manifest_sha256=args.manifest_sha256,
            prepared_manifest_sha256=args.prepared_manifest_sha256))
        p = Progress(review)
        try:
            print(f'[start] B6m verifier Patch 1; exact compressed ranges; original stages unchanged\n'
                  f'Review workspace: {review}\nResume: committed proof checks only; original verifier cache is not reused.\n'
                  'Limits: one worker, 20 GiB sampled RSS, 24 cumulative active hours, 2 GiB free disk.', flush=True)
            p.show('immutable result / prepare inventory', 0, 1, True)
            manifest = legacy.inventory(run, args.manifest_sha256, p.guard, 'analyse')
            if manifest['code'] != legacy.code():
                raise ValueError('Analysis manifest producer identity differs')
            parent, pv = prepared(args, p.guard); classes, rows = legacy.corpus(parent)
            replay(run, parent, pv, value, review, p, classes, rows)
            if (sha(run/'manifest.json') != args.manifest_sha256
                    or sha(parent/'manifest.json') != args.prepared_manifest_sha256 or code() != verifier):
                raise ValueError('Manifest or verifier code changed during verification')
            p.item = ''; p.show('completed', len(classes), len(classes), True); p.finish()
            atomic(report, dict(status='verified', manifest_sha256=args.manifest_sha256,
                prepared_manifest_sha256=args.prepared_manifest_sha256, classes=len(classes), occurrences=len(rows),
                bands=len(legacy.io.LEVELS), producer_code=legacy.code(), verifier_code=verifier,
                result_artifacts=manifest['artifacts'], verification_workspace=str(review),
                method='original independent proof rules and codecs; exact canonical range equality with persistent memoization',
                shared_kernels='audited source dictionary, Graph/P and table formatter; not producer decomposition',
                original_verification_cache_reused=False, active_seconds=p.clock.elapsed, peak_rss_bytes=p.clock.peak,
                completed_utc=datetime.now(timezone.utc).isoformat(),
                scope='retrospective B23 selected masks; no new analysis, intervention or B24'))
        except (Exception, KeyboardInterrupt):
            atomic(review/'runtime/progress.json', dict(status='stopped', phase=p.phase, item=p.item,
                completed=p.done, total=p.total, active_seconds=p.clock.elapsed, peak_rss_bytes=p.clock.peak))
            raise
    print(f'Independent review: verified; {len(classes):,} classes; {len(rows):,} occurrences\nReport: {report}\n'
          'STOP: no intervention or B24 stage follows.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('verify',), default='verify')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: no inputs opened or outputs written. Add --execute.'); return 0
    return verify(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f'[stopped] {error}\nPreserve both original runs and the Patch 1 workspace; resume with the SAME command. '
              'No budget expansion.', flush=True)
        raise
