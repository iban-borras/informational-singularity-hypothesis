import ast
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

import hsi_v2_b_transformed_order_source as runner
import hsi_v2_b_transformed_order_verify_patch1 as cli
from v2.predictive_growth import dependency_grammar_source as saved
from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import transformed_order_cases as cases
from v2.predictive_growth import transformed_order_source_verify as original
from v2.predictive_growth import transformed_order_source_verify_patch1 as patch
from v2.predictive_growth.runtime import atomic, canonical, digest, read, sha
from tests.test_transformed_order_pipeline import example


@pytest.mark.parametrize('seed', range(6))
def test_composed_routes_certificates_and_handles_match_literal_oracle(seed):
    p = interval.Demand()
    s = p.source(cases.word(p.g, '(01)(1)((00))'*2), 'S', 2**34+3, 5)
    h = p.hybrid(s, (23, 8, 2), 'H')
    t = p.concat(p.prune(h, 'P-again'), p.literal('1', 'state'))
    u = p.concat(t, p.unknown(s, 'missing'))
    reader = original.codec.Reader(p.encode([s, h, t, u]))
    rng = random.Random(seed)
    for view in (s, h, t, u):
        old, new = original.Queries(reader), patch.Queries(reader)
        n = p.size(view)
        intervals = [(0, 0), (n, n), (0, n)]
        intervals += [tuple(sorted((rng.randrange(n+1), rng.randrange(n+1)))) for _ in range(60)]
        for lo, hi in intervals:
            assert canonical(old.certificate(view, lo, hi)) == canonical(new.certificate(view, lo, hi))
            assert canonical(old.handle(view, lo, hi)) == canonical(new.handle(view, lo, hi))
    for tid, t in enumerate(reader.v['templates']):
        no = reader.a.sums[reader.ids[t['output']]][0]
        for lo in range(no+1):
            for hi in range(lo, no+1):
                old_routes = list(original.Queries(reader).routes(tid, lo, hi, 17))
                new_routes = list(patch.Queries(reader).routes(tid, lo, hi, 17))
                if old_routes:
                    assert all(a[1] == b[0] for a, b in zip(old_routes, old_routes[1:]))
                    assert new_routes == [(old_routes[0][0], old_routes[-1][1],
                                           sum(r[2] for r in old_routes), any(r[3] for r in old_routes))]
                else:
                    assert new_routes == []


def test_nested_large_shared_dag_uses_exact_composition():
    p = interval.Demand()
    node = cases.word(p.g, '(01)')
    for _ in range(36):
        node = p.g.join((cases.word(p.g, '('), node, node, cases.word(p.g, ')')))
    s = p.source(node, 'S')
    t = s
    for k in range(8):
        t = p.prune(t, 'P'+str(k))
    reader = original.codec.Reader(p.encode([s, t]))
    old, new = original.Queries(reader), patch.Queries(reader)
    n = p.size(t)
    assert n > 2**28 and len(reader.v['graph']) < 2000
    for j in range(128):
        lo, hi = n//3+j, 2*n//3+j
        assert canonical(new.certificate(t, lo, hi)) == canonical(old.certificate(t, lo, hi))
        assert canonical(new.handle(t, lo, hi)) == canonical(old.handle(t, lo, hi))
    assert new.work < old.work < 1_000_000


def test_query_ceiling_invalid_domain_and_guard_still_stop(example):
    q = patch.Queries(example['reader'])
    q.work = 1_000_000
    with pytest.raises(ValueError, match='query ceiling'):
        q.certificate(example['views'][1], 0, 1)
    with pytest.raises(ValueError, match='range'):
        list(patch.Queries(example['reader']).routes(0, -1, -1))
    def stop():
        raise RuntimeError('guard stop')
    with pytest.raises(RuntimeError, match='guard stop'):
        patch.Queries(example['reader'], stop).certificate(example['views'][1], 0, 1)


def test_geometry_equivalence_and_tamper_still_fail(example):
    for geometry in example['geo']:
        patch.verify_geometry(example['reader'], geometry)
    changed = json.loads(canonical(example['geo'][1]))
    changed['pieces'][0]['certificate']['physical_class'] = 'U'
    with pytest.raises(ValueError):
        patch.verify_geometry(example['reader'], changed)


def test_new_oracle_has_no_producer_import_or_dynamic_injection():
    tree = ast.parse(Path(patch.__file__).read_text(encoding='utf-8'))
    forbidden = {'transformed_order_source', 'transformed_order_pipeline', 'hsi_v2_b_transformed_order_source'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert all(n.name not in forbidden for n in node.names)
        if isinstance(node, ast.Import):
            assert all(n.name.split('.')[-1] not in forbidden for n in node.names)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {'exec', 'eval'}


def test_cli_dry_run_opens_no_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'verify_run', lambda *args: pytest.fail('dry run read inputs'))
    assert cli.main(['--run-dir', str(tmp_path), '--manifest-sha256', 'NONE']) == 0


@pytest.fixture
def staged_run(example, tmp_path, monkeypatch):
    prov, inputs, models = (tmp_path/n for n in ('provenance', 'inputs', 'models'))
    prov.mkdir()
    inputs.mkdir()
    models.mkdir()
    atomic(prov/'arena.json', example['payload'])
    bindings, model_records = [], {}
    for f in (3, 4):
        panel = dict(horizon=16, phase_quarters=0, ownership='left', ell=1 << f)
        key = saved.panel_key(panel)
        binding = dict(key=key, panel=panel)
        for track, depth in enumerate((23, 24)):
            folder = inputs/f'B{depth}-{key}'
            folder.mkdir()
            events = example['events'][track][0]
            np.save(folder/'events.npy', events)
            lineage = np.full((len(events), 5), -1, np.int64)
            lineage[:, 0] = 0
            np.save(folder/'event_lineage.npy', lineage)
            payload = dict(depth=depth, key=f'B{depth}-{key}', **panel,
                event_fields=saved.EVENT_FIELDS, lineage_fields=saved.LINEAGE_FIELDS, events=len(events),
                source_chars=example['arena'].size(example['views'][track]),
                source_bits=example['arena'].rank(example['views'][track], example['arena'].size(example['views'][track])))
            atomic(folder/'receipt.json', dict(identity='PARENT', payload=payload, payload_sha256=digest(payload),
                artifacts={name: sha(folder/name) for name in ('events.npy', 'event_lineage.npy')}))
            binding[f'B{depth}'] = {name: dict(path=(folder/filename).relative_to(inputs).as_posix(),
                sha256=sha(folder/filename)) for name, filename in
                (('events', 'events.npy'), ('lineage', 'event_lineage.npy'), ('receipt', 'receipt.json'))}
        bindings.append(binding)
        records = {}
        for model in ('F3', 'F4'):
            for budget in (65536, 262144):
                filename = key+f'-{model}-{budget}.json'
                atomic(models/filename, example['models'][f'{"low" if f == 3 else "high"}-{model}-{budget}'])
                records[f'{model}-{budget}'] = dict(path=filename, sha256=sha(models/filename))
        model_records[key] = records
    atomic(prov/'manifest.json', dict(artifacts={'arena.json': sha(prov/'arena.json')}))
    base = dict(code={name: sha(runner.ROOT/name) for name in runner.CODE},
        cells=[example['prepared']['cell']], widths=[64], views=list(example['views']),
        bindings=bindings, model_records=model_records, source_run=str(inputs), parent_identity='PARENT',
        provenance_run=str(prov), arena_sha256=sha(prov/'arena.json'), models_run=str(models),
        model_manifest_sha256='SYNTHETIC', construction_frame_cuts=[], snapshot_payload_reads=0,
        provenance_manifest_sha256=sha(prov/'manifest.json'))
    def identity(args):
        return dict(base, stage=args.stage, prepared_run=str(args.prepared_run) if args.prepared_run else None,
                    prepared_manifest_sha256=args.prepared_manifest_sha256)
    monkeypatch.setattr(runner, 'identity', identity)
    monkeypatch.setattr(runner, 'schedule', lambda fn, tasks, *rest: [fn(task) for task in tasks])
    args = SimpleNamespace(stage='prepare', run_dir=tmp_path/'prepare', workers=1,
                           prepared_run=None, prepared_manifest_sha256=None)
    assert runner.run_stage(args) == 0
    args.stage, args.prepared_run = 'analyse', args.run_dir
    args.run_dir, args.prepared_manifest_sha256 = tmp_path/'analyse', sha(args.run_dir/'manifest.json')
    assert runner.run_stage(args) == 0
    monkeypatch.setattr(original, 'expected_cells', lambda: base['cells'])
    return args.run_dir, sha(args.run_dir/'manifest.json')


def test_separate_identity_complete_replay_resume_and_csv_tamper(staged_run, monkeypatch):
    run, manifest_sha = staged_run
    immutable = {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()}
    old_work = run.with_name(run.name+'_verification')
    old_work.mkdir()
    atomic(old_work/'incident.json', dict(status='aborted-original'))
    assert patch.verify_run(run, manifest_sha) == 0
    report = run.with_name(run.name+'_review_patch1.json')
    result = read(report)
    assert result['status'] == 'verified' and result['score_rows'] == 16384
    assert result['verification_code'] and result['original_execution_code']
    assert immutable == {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()}
    assert read(old_work/'incident.json') == dict(status='aborted-original')
    report_sha = sha(report)
    assert patch.verify_run(run, manifest_sha) == 0
    assert sha(report) == report_sha
    work = run.with_name(run.name+'_verification_patch1')
    value = read(work/'identity.json')
    value['verification_code'][patch.CODE[0]] = 'CHANGED'
    atomic(work/'identity.json', value)
    with pytest.raises(ValueError):
        patch.verify_run(run, manifest_sha)
    with (run/'all_scores.csv').open('a') as out:
        out.write('tamper\n')
    with pytest.raises(ValueError, match='member'):
        patch.verify_run(run, manifest_sha)
