"""B6m: fixed-library maximal cores and complete connective fringe, no interventions."""
import argparse
from datetime import datetime, timezone
import json
import itertools
from pathlib import Path
import sys

from hsi_v2_b_fixed_policy_compatibility import Progress
from v2.predictive_growth import fixed_policy as fixed
from v2.predictive_growth import fixed_policy_io as io
from v2.predictive_growth import recursive_core_fringe as core
from v2.predictive_growth import recursive_core_fringe_codec as codec
from v2.predictive_growth import recursive_core_fringe_io as output
from v2.predictive_growth.runtime import atomic, digest, lock, read, sha


ROOT = Path(__file__).resolve().parent
PLAN = ROOT.parent/'docs/HSI_v2_B6l_Closure_And_B6m_Core_Fringe_Proposal_v0.1.md'
PLAN_SHA = '8DA278D053521D15924CEBB6900FB4B3CD10AF5285D8FBD5FB124ED2ABED2474'
AUTH = ROOT.parent/'msgs/20261019T2240_iban_to-ariadna_b6m-complete-package-go.md'
SOURCE = ROOT/'results/hsi_v2/grammar_modules/B23_census_20261019'
COMPATIBLE = ROOT/'results/hsi_v2/fixed_policy/B23_compatibility_20261019'
COMPAT_SHA = 'DFB74D28CBD349EAC67E6352CDA0980B3274A110FDC4D9E0E644249D43902162'
COMPAT_REVIEW_SHA = '2776B543AD5CBBE9B409257937B32C1868CE0682A9B29E59A12B99B2BD9183AE'
EXPECTED = (5900, 668)
ROOT_CONTROLS = 34
CODE = ('hsi_v2_b_recursive_core_fringe.py', 'tests/test_recursive_core_fringe.py',
        'hsi_v2_b_fixed_policy_compatibility.py', 'hsi_v2_b_module_mobility_census.py',
        *('v2/predictive_growth/'+n+'.py' for n in ('recursive_core_fringe',
        'recursive_core_fringe_codec', 'recursive_core_fringe_io', 'recursive_core_fringe_oracle',
        'recursive_core_fringe_bank', 'fixed_policy', 'fixed_policy_io', 'fixed_policy_oracle',
        'fixed_policy_bank', 'grammar_module_bank', 'module_mobility_disk', 'module_mobility',
        'operation_state_graph', 'operation_state', 'runtime')))


def code():
    return {name: sha(ROOT/name) for name in CODE}


def inventory(run, expected, guard, stage):
    m = json.loads(io.small(run/'manifest.json', expected))
    if m['schema'] != 'b6m-'+stage+'-v1' or io.artifacts(run, m['artifacts'], guard) != m['artifacts']:
        raise ValueError('B6m result artifact identity differs')
    required = {'identity.json', 'model.json', 'classes.json', 'mask_freeze.json', 'costs.json',
                'plan.sqlite'} if stage == 'prepare' else {'identity.json', 'classes.json', 'occurrences.csv',
                'summary.json', 'analysis.sqlite'}
    if not required <= set(m['artifacts']):
        raise ValueError('B6m result inventory omits required evidence')
    return m


def save_manifest(run, names, stage, outcome, p):
    atomic(run/'manifest.json', dict(schema='b6m-'+stage+'-v1', outcome=outcome, code=code(),
        artifacts=io.artifacts(run, names, p.guard), active_seconds=p.clock.elapsed,
        peak_rss_bytes=p.clock.peak, completed_utc=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]))
    p.finish()
    return sha(run/'manifest.json')


def fixture_check(path, expected, guard):
    raw = io.small(path, expected); m = json.loads(raw)
    if m['schema'] != 'b6m-synthetic-v1' or m['code'] != code():
        raise ValueError('Synthetic B6m code identity differs')
    if io.artifacts(path.parent, m['artifacts'], guard) != m['artifacts']:
        raise ValueError('Synthetic B6m artifact identity differs')
    r = read(path.parent/'report.json')
    if not r['passed'] or len(r['cases']) != 49 or not all(c['independently_verified'] for c in r['cases']):
        raise ValueError('Synthetic B6m capability gate failed')
    return raw


def prior_inputs(source, compatibility, guard):
    blobs, db_sha = io.inputs(source, guard)
    m = json.loads(io.small(compatibility/'manifest.json', COMPAT_SHA))
    review = io.small(compatibility.with_name(compatibility.name+'_review.json'), COMPAT_REVIEW_SHA)
    if json.loads(review)['status'] != 'verified' or json.loads(review)['manifest_sha256'] != COMPAT_SHA:
        raise ValueError('B6l independent review binding differs')
    blobs.update(compatibility_manifest=(compatibility/'manifest.json').read_bytes(), compatibility_review=review)
    for name in ('model.json', 'classes.json'):
        blobs['compatibility/'+name] = io.small(compatibility/name, m['artifacts'][name])
    return blobs, db_sha


def corpus(run):
    return io.corpus(run/'inputs', io.LEVELS, EXPECTED)


def identity(source, compatibility, db_sha, fixture_sha):
    if sha(PLAN) != PLAN_SHA:
        raise ValueError('Authorized B6m design identity differs')
    return dict(schema='b6m-source-v1', code=code(), plan_sha256=PLAN_SHA, authorization_sha256=sha(AUTH),
        source_database=str((source/'shared.sqlite').resolve()), source_database_sha256=db_sha,
        compatibility_run=str(compatibility.resolve()), parent_manifest_sha256=io.SOURCE_SHA,
        compatibility_manifest_sha256=COMPAT_SHA, fixtures_manifest_sha256=fixture_sha,
        levels=list(io.LEVELS), classes=EXPECTED[1], occurrences=EXPECTED[0],
        limits=dict(sampled_rss_bytes=20 << 30, active_hours=24, workers=1, free_disk_min_bytes=2 << 30),
        retrospective=True, descriptive_only=True, raw_snapshot_reads=0, B24_reads=0)


def bind(run, value):
    if (run/'identity.json').exists() and read(run/'identity.json') != value:
        raise ValueError('B6m execution identity differs; preserve this directory')
    if not (run/'identity.json').exists():
        if any(run.iterdir()):
            raise ValueError('Nonempty unidentified directory; use a new run')
        atomic(run/'identity.json', value)


def next_command(stage, run, **args):
    command = f'& "{sys.executable}" "{Path(__file__).resolve()}" --stage {stage} --run-dir "{run}"'
    return command+''.join(f' --{k.replace("_", "-")} "{v}"' for k, v in args.items())+' --execute'


def prepare(args):
    run, source, compatible = args.run_dir.resolve(), args.source_run.resolve(), args.compatibility_run.resolve()
    if not args.fixtures_manifest or not args.fixtures_manifest_sha256:
        raise ValueError('Supply --fixtures-manifest and --fixtures-manifest-sha256')
    if any(run == old or run in old.parents or old in run.parents for old in (source, compatible)):
        raise ValueError('Prepare directory must be separate from immutable inputs')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        # Resource telemetry starts after identity binding so interrupted runs remain identifiable.
        m = json.loads(io.small(source/'manifest.json', io.SOURCE_SHA))
        value = identity(source, compatible, m['artifacts']['shared.sqlite'], args.fixtures_manifest_sha256)
        bind(run, value); p = Progress(run)
        p.show('synthetic capability / input integrity', 0, 1, True)
        fixture = fixture_check(args.fixtures_manifest.resolve(), args.fixtures_manifest_sha256, p.guard)
        blobs, db_sha = prior_inputs(source, compatible, p.guard)
        if db_sha != value['source_database_sha256']:
            raise ValueError('Source database binding differs')
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'), p.guard, 'prepare'); p.finish()
            print('Already frozen; manifest SHA-256: '+sha(run/'manifest.json'), flush=True)
            return 0
        blobs['fixtures_manifest.json'] = fixture
        for name, raw in blobs.items():
            path = run/'inputs'/name
            if path.exists() and path.read_bytes() != raw:
                raise ValueError('Saved input differs: '+name)
            if not path.exists():
                atomic(path, raw)
        classes, rows = corpus(run)
        g, candidates, frozen = fixed.model()
        model = dict(frozen=frozen, nodes=g.nodes, roots=[dict(n=n, j=j, node=i) for (n, j), i in candidates.items()])
        if read(run/'inputs/compatibility/model.json') != json.loads(json.dumps(model)):
            raise ValueError('Fixed B6l library differs')
        atomic(run/'model.json', (run/'inputs/compatibility/model.json').read_bytes())
        binding = digest(value); plans = {}; previous = {r['key']: r for r in read(run/'inputs/compatibility/classes.json')}
        print(f'[start] B6m mask-only plans; {len(classes):,} classes / {len(rows):,} outer occurrences\n'
              f'Output: {run}\nOne shared writer; 20 GiB / 24 active h. No gzip, new census or B24.\n'
              'Committed classes resume; interrupted class restarts.', flush=True)
        s = core.Source(source/'shared.sqlite', run/'plan.sqlite', p.guard)
        try:
            p.show('mask summaries / shared dictionary', 0, 0, True)
            s.shapes(lambda n: p.show('mask summaries / shared dictionary', n, 0))
            planner = core.Decompose(s, g, candidates, frozen)
            for i, c in enumerate(classes):
                folder = run/'mask'/c['key']; d = io.committed(folder, binding)
                if d is None:
                    pid, gid = planner.plan(c['masks'])
                    d = output.descriptor(planner.grammar.node(gid), pid, gid)
                    s.work.commit(); io.save(folder, d, binding)
                if d['chars'] != c['chars']:
                    raise ValueError('Macro mask length differs')
                if previous[c['key']]['state'] == 'model-compatible-identical-word':
                    prev = previous[c['key']]
                    if not (d['cores'] == 1 and d['core_chars'] == d['chars'] and d['fringe_chars'] == 0
                            and d['types'] == {f'{prev["n"]},{prev["j"]}': 1}):
                        raise ValueError('B6l complete-root control failed')
                plans[c['key']] = d; p.show('maximal cores / complete fringe', i+1, len(classes))
            if sum(r['state'] == 'model-compatible-identical-word' for r in previous.values()) != ROOT_CONTROLS:
                raise ValueError('B6l root-control domain differs')
            costs = {}
            for i, ell in enumerate(io.LEVELS):
                group = output.ordered(classes, rows, ell)
                costs[str(ell)] = {mode: codec.Codec(s.work, mode, f'band-{ell}').compile(
                    s, planner.grammar, g, candidates, group,
                    {k: dict(gid=d['grammar_root']) for k, d in plans.items()},
                    8*(run/'model.json').stat().st_size) for mode in output.MODES}
                s.work.commit(); p.show('three complete mask codecs / bands', i+1, len(io.LEVELS))
            s.work.commit()
        finally:
            s.close()
        atomic(run/'classes.json', plans); atomic(run/'costs.json', costs)
        atomic(run/'mask_freeze.json', dict(identity=binding, classes_sha256=sha(run/'classes.json'),
            costs_sha256=sha(run/'costs.json'), plan_database_sha256=sha(run/'plan.sqlite'),
            content_comparisons_performed=0, supports='ordered grammar DAG with cumulative char/bit offsets'))
        names = ['identity.json', 'model.json', 'classes.json', 'costs.json', 'mask_freeze.json', 'plan.sqlite',
            *(str(f.relative_to(run)).replace('\\', '/') for f in (run/'inputs').rglob('*') if f.is_file()),
            *(f'mask/{c["key"]}/{n}' for c in classes for n in ('result.json', 'checkpoint.json'))]
        h = save_manifest(run, names, 'prepare', 'recursive-core-fringe-mask-plans-frozen', p)
        print(f'Outcome: recursive-core-fringe-mask-plans-frozen\nManifest SHA-256: {h}\n'
              'STOP: analyse separately; no retuning after content comparisons.\nNext PowerShell command: '+
              next_command('analyse', run.with_name(run.name+'_analyse'), prepared_run=run,
                           prepared_manifest_sha256=h), flush=True)
    return 0


def prepared(args, guard):
    if not args.prepared_run or not args.prepared_manifest_sha256:
        raise ValueError('Supply --prepared-run and --prepared-manifest-sha256')
    parent = args.prepared_run.resolve()
    inventory(parent, args.prepared_manifest_sha256, guard, 'prepare')
    v = read(parent/'identity.json')
    source = Path(v['source_database']).parent
    if v != identity(source, Path(v['compatibility_run']), v['source_database_sha256'], v['fixtures_manifest_sha256']):
        raise ValueError('Frozen prepare identity differs')
    blobs, checksum = prior_inputs(source, Path(v['compatibility_run']), guard)
    if checksum != v['source_database_sha256']:
        raise ValueError('Bound source dictionary changed')
    if any((parent/'inputs'/n).read_bytes() != raw for n, raw in blobs.items()):
        raise ValueError('Frozen input copies differ from their pinned predecessors')
    if sha(parent/'inputs/fixtures_manifest.json') != v['fixtures_manifest_sha256']:
        raise ValueError('Frozen synthetic capability identity differs')
    freeze = read(parent/'mask_freeze.json')
    if freeze != dict(identity=digest(v), classes_sha256=sha(parent/'classes.json'),
        costs_sha256=sha(parent/'costs.json'), plan_database_sha256=sha(parent/'plan.sqlite'),
        content_comparisons_performed=0, supports='ordered grammar DAG with cumulative char/bit offsets'):
        raise ValueError('Complete mask freeze differs')
    return parent, v


def analyse(args):
    from v2.predictive_growth.recursive_core_fringe_oracle import readonly
    if not args.prepared_run or not args.prepared_manifest_sha256:
        raise ValueError('Supply --prepared-run and --prepared-manifest-sha256')
    run, parent = args.run_dir.resolve(), args.prepared_run.resolve()
    if run == parent or parent in run.parents or run in parent.parents:
        raise ValueError('Analysis must use a separate directory')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        value = dict(schema='b6m-analysis-identity-v1', code=code(), prepared_run=str(parent),
                     prepared_manifest_sha256=args.prepared_manifest_sha256)
        bind(run, value); p = Progress(run); p.show('frozen prepare / source integrity', 0, 1, True)
        parent, pv = prepared(args, p.guard); classes, rows = corpus(parent)
        if (run/'manifest.json').exists():
            inventory(run, sha(run/'manifest.json'), p.guard, 'analyse'); p.finish()
            print('Already completed; manifest SHA-256: '+sha(run/'manifest.json')); return 0
        plans = read(parent/'classes.json'); g, candidates, _ = fixed.model()
        source = core.Source(Path(pv['source_database']), run/'analysis.sqlite', p.guard)
        plan = readonly(parent/'plan.sqlite'); answers = {}
        try:
            p.show('content mask summaries', 0, 0, True)
            source.shapes(lambda n: p.show('content mask summaries', n, 0))
            scorer = core.Analyse(source, plan, g, candidates)
            for i, c in enumerate(classes):
                folder = run/'content'/c['key']; a = io.committed(folder, digest(value))
                if a is None:
                    d = plans[c['key']]; sid = scorer.score(d['grammar_root'], c['contents'])
                    row = source.work.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?', (sid,)).fetchone()
                    a = output.answer(d, sid, row); source.work.commit(); io.save(folder, a, digest(value))
                answers[c['key']] = a; p.show('complete core equality / fringe retained', i+1, len(classes))
            source.work.commit()
        finally:
            source.close(); plan.close()
        result = output.tables(run, classes, rows, answers, read(parent/'costs.json'), io.LEVELS)
        names = ['identity.json', 'classes.json', 'summary.json', 'occurrences.csv', 'analysis.sqlite',
            *(f'content/{c["key"]}/{n}' for c in classes for n in ('result.json', 'checkpoint.json'))]
        h = save_manifest(run, names, 'analyse', result['outcome'], p)
        print(f'Outcome: {result["outcome"]}\nManifest SHA-256: {h}\nSTOP: verify separately.\nNext PowerShell command: '+
              next_command('verify', run, manifest_sha256=h), flush=True)
    return 0


def verify(args):
    from v2.predictive_growth import recursive_core_fringe_oracle as oracle
    from v2.predictive_growth import fixed_policy_oracle as model_oracle
    if not args.manifest_sha256:
        raise ValueError('Supply --manifest-sha256')
    run = args.run_dir.resolve(); value = read(run/'identity.json')
    if value['code'] != code():
        raise ValueError('Independent B6m code identity differs')
    args.prepared_run = Path(value['prepared_run']); args.prepared_manifest_sha256 = value['prepared_manifest_sha256']
    review = run.with_name(run.name+'_verification'); review.mkdir(parents=True, exist_ok=True)
    with lock(review):
        bind(review, dict(code=code(), manifest_sha256=args.manifest_sha256)); p = Progress(review)
        p.show('immutable run / prepare inventory', 0, 1, True)
        m = inventory(run, args.manifest_sha256, p.guard, 'analyse')
        parent, pv = prepared(args, p.guard); classes, rows = corpus(parent)
        g, candidates, frozen = model_oracle.reference(); costs = read(parent/'costs.json')
        if read(parent/'model.json')['frozen'] != frozen:
            raise ValueError('Independent whole-word library differs')
        plans = read(parent/'classes.json'); descs = {}
        r = oracle.Reader(Path(pv['source_database']), parent/'plan.sqlite', review/'mask.sqlite', g, p.guard)
        try:
            r.auxiliaries(); check = oracle.Check(r, frozen, candidates); check.grammars()
            for i, c in enumerate(classes):
                d = plans[c['key']]; roots, gid = check.plan(d['plan_id'])
                expected = output.descriptor(check.grammar(gid), d['plan_id'], gid)
                if not r.same(roots, c['masks']) or expected != d or gid != d['grammar_root']:
                    raise ValueError('Independent complete mask/root accounting differs')
                descs[c['key']] = expected; r.work.commit()
                p.show('independent maximality / ordered coverage', i+1, len(classes))
            r.codec_candidates = candidates
            for i, ell in enumerate(io.LEVELS):
                for j, mode in enumerate(output.MODES):
                    oracle.verify_codec(r, mode, f'band-{ell}', output.ordered(classes, rows, ell),
                        costs[str(ell)][mode], 8*(parent/'model.json').stat().st_size, 3*i+j)
                r.work.commit(); p.show('independent codec decoding / cost', i+1, len(io.LEVELS))
        finally:
            r.close()
        r = oracle.Reader(Path(pv['source_database']), run/'analysis.sqlite', review/'content.sqlite', g, p.guard)
        answers = {}
        try:
            r.auxiliaries(); check = oracle.Check(r, frozen, candidates); check.grammars()
            # IDs are a transport convenience, not a semantic equality argument.
            frozen_db = oracle.readonly(parent/'plan.sqlite')
            try:
                if any(a != b for a, b in itertools.zip_longest(frozen_db.execute('SELECT * FROM grammar ORDER BY id'),
                        r.certificate.execute('SELECT * FROM grammar ORDER BY id'))):
                    raise ValueError('Frozen grammar changed between stages')
            finally:
                frozen_db.close()
            for i, c in enumerate(classes):
                actual = io.committed(run/'content'/c['key'], digest(value))
                roots, gid = check.score(actual['score_id'])
                if gid != descs[c['key']]['grammar_root'] or not r.same(roots, c['contents']):
                    raise ValueError('Independent core content/root binding differs')
                counts = r.certificate.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?', (actual['score_id'],)).fetchone()
                expected = output.answer(descs[c['key']], actual['score_id'], counts)
                if expected != actual:
                    raise ValueError('Independent content/multiplicity accounting differs')
                answers[c['key']] = expected; r.work.commit()
                p.show('independent full-core content / residuals', i+1, len(classes))
        finally:
            r.close()
        summary, flat = output.readout(classes, rows, answers, costs, io.LEVELS)
        if (read(run/'summary.json') != summary or (run/'occurrences.csv').read_bytes() != io.csv_bytes(flat)
                or read(run/'classes.json') != [dict(key=c['key'], ell=c['ell'], **answers[c['key']]) for c in classes]):
            raise ValueError('Independent complete readout differs')
        if sha(run/'manifest.json') != args.manifest_sha256:
            raise ValueError('Manifest changed during verification')
        p.finish(); report = run.with_name(run.name+'_review.json')
        atomic(report, dict(status='verified', manifest_sha256=args.manifest_sha256,
            prepared_manifest_sha256=args.prepared_manifest_sha256, classes=len(classes), occurrences=len(rows),
            bands=len(io.LEVELS), code=code(), result_artifacts=m['artifacts'],
            method='independent proof rules, ordered coverage, whole-word P and paired equality, virtual codec decoder',
            shared_kernels='audited Graph/P, source term format and table formatter; not producer decomposition',
            active_seconds=p.clock.elapsed, peak_rss_bytes=p.clock.peak,
            scope='retrospective B23 selected masks; no intervention or B24'))
        print(f'Independent review: verified; {len(classes):,} classes; {len(rows):,} occurrences\nReport: {report}\n'
              'STOP: no intervention or B24 stage follows.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('fixtures', 'prepare', 'analyse', 'verify'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, default=SOURCE)
    parser.add_argument('--compatibility-run', type=Path, default=COMPATIBLE)
    parser.add_argument('--fixtures-manifest', type=Path)
    parser.add_argument('--fixtures-manifest-sha256')
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--prepared-manifest-sha256')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: no inputs opened or outputs written. Add --execute.'); return 0
    if args.stage == 'fixtures':
        from v2.predictive_growth import recursive_core_fringe_bank as bank
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with lock(args.run_dir):
            p = Progress(args.run_dir)
            report = bank.run(args.run_dir, code(), p.guard, lambda d, t: p.show('synthetic ONLY / literal and compressed', d, t))
            p.finish()
            print(f'Synthetic capability gate: {report["passed"]}; {len(report["cases"])} independently checked cases\n'
                  f'Manifest SHA-256: {sha(args.run_dir/"manifest.json")}\nNo HSI stage follows.', flush=True)
        return 0
    return {'prepare': prepare, 'analyse': analyse, 'verify': verify}[args.stage](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f'[stopped] {error}\nPreserve the run; resolve the cause before resuming. No budget expansion.', flush=True)
        raise
