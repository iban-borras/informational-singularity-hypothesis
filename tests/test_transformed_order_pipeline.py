import json
from pathlib import Path

import numpy as np
import pytest

import hsi_v2_b_transformed_order_source as runner
from v2.predictive_growth import finite_memory as memory
from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import transformed_order as core
from v2.predictive_growth import transformed_order_cases as cases
from v2.predictive_growth import transformed_order_pipeline as pipe
from v2.predictive_growth import transformed_order_source as source
from v2.predictive_growth import transformed_order_source_verify as oracle
from v2.predictive_growth.runtime import canonical, digest


def events_for(text):
    rows, depth, bits, start, bit_start, height = [], 0, 0, 0, 0, 0
    previous_char = previous_bit = 0
    for i, c in enumerate(text):
        if c == '(':
            if depth == 0:
                start, bit_start, height = i, bits, 0
            depth += 1
            height = max(height, depth)
        elif c == ')':
            depth -= 1
            if depth == 0:
                rows.append([start, i+1, bit_start, bits, height, int('0' not in text[start:i+1]),
                             1, start-previous_char, bit_start-previous_bit])
                previous_char, previous_bit = i+1, bits
        else:
            bits += 1
    return np.asarray(rows, np.int64).reshape(-1, 9)


@pytest.fixture(scope='module')
def example():
    p = interval.Demand()
    text = ''.join('(('+(('1' if i % 4 == 0 else '0')*8)+'))' for i in range(40))
    s = p.source(cases.word(p.g, text), 'S')
    t = p.concat(p.concat(s, s), p.prune(s, 'P1'))
    payload = p.encode([s, t])
    a = source.Arena(payload)
    r = oracle.codec.Reader(payload)
    literal = core.Queries(p)
    from v2.predictive_growth.interval_provenance_oracle import Reader
    rr = Reader(payload)
    target_text = rr.text(rr.value['views'][t]['content'])
    es, et = events_for(text), events_for(target_text)
    cell = dict(horizon=16, phase_quarters=0, ownership='left', low=3, high=4)
    bindings = [pipe.panel_binding(a, [s, t], [es, et], 1 << f) for f in (3, 4)]
    geo = [pipe.geometry(a, v, 64) for v in (s, t)]
    events = [[es, es], [et, et]]
    tokens = [[pipe.saved.event_tokens(e, 1 << f) for e, f in zip(ee, (3, 4))] for ee in events]
    prepared = pipe.prepare_cell(cell, geo, events, tokens, [b[1]['matches'] for b in bindings])
    models = {}
    for view, ts in zip(('low', 'high'), tokens[0]):
        pool = memory.candidates(ts, lengths=(3, 4))
        for m in ('F3', 'F4'):
            for budget in (65536, 262144):
                models[f'{view}-{m}-{budget}'] = memory.fit(ts, pool, m, budget)[0]
    return dict(p=p, arena=a, reader=r, payload=payload, views=(s, t), events=events,
                prepared=prepared, models=models, geo=geo, bindings=bindings, literal=literal)


def test_compressed_independent_queries_and_handles_match_for_every_small_interval():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '(11)'*8), 'S', 2**32+3, 7)
    h = p.hybrid(s, (23, 8, 2), 'H')
    t = p.concat(p.prune(h, 'P-again'), p.literal('1', 'state'))
    payload = p.encode([s, h, t])
    q = pipe.Handles(source.Arena(payload))
    r = oracle.Queries(oracle.codec.Reader(payload))
    for v in (s, h, t):
        for lo in range(p.size(v)+1):
            for hi in range(lo, p.size(v)+1):
                assert canonical(q.certificate(v, lo, hi)) == canonical(r.certificate(v, lo, hi))
                assert canonical(q.handle(v, lo, hi)) == canonical(r.handle(v, lo, hi))


def test_physical_geometry_and_no_payload_expansion(example):
    r = oracle.Queries(example['reader'])
    for geo in example['geo']:
        for p, h in zip(geo['pieces'], geo['handles']):
            e = p['certificate']['expression']
            assert canonical(r.certificate(e['view'], *e['query_chars'])) == canonical(p['certificate'])
            assert canonical(r.handle(e['view'], *e['query_chars'])) == canonical(h)


def test_family_identity_is_ordered_ancestry_not_equal_vocabulary_or_hull(example):
    prep = example['prepared']
    n = prep['source_piece_count']
    assert len(prep['family_ids']) == len(prep['pieces'])
    for j, c in enumerate(prep['target_piece_counterparts']):
        if c >= 0:
            assert prep['family_ids'][c] == prep['family_ids'][n+j]
    assert prep['expressions'] and prep['family_semantics'].startswith('ordered-closed-query')
    families = dict(prep, family_ids=[0, 1, 0, 1], expressions=['a', 'b'])
    keys, w = pipe._families(families, np.array([[0, 1], [2, 3], [1, 0]], np.int64))
    assert keys.tolist() == [1, 1, 2] and w.tolist() == [.5, .5, 1.]


def test_whole_word_partition_closes_every_native_word(example):
    for _, _, words in example['bindings']:
        for rows, events in zip(words, (example['events'][0][0], example['events'][1][0])):
            for k in (1, 2, 3, 4):
                assert sum(r['total'] for r in rows if r['order'] == k) == max(0, len(events)-k)
                assert all(r['total'] == r['C']+r['A']+r['U'] for r in rows)


def test_source_bundle_maps_have_an_independent_sweep(example):
    p = example['prepared']
    seed = core.seed_for(pipe.old.cell_key(p['cell']), 1)
    assert canonical(oracle.component_maps(p['pieces'], seed)) == canonical(p['bundle'])


@pytest.mark.parametrize('kind', ('exact-copy', 'literal-alias', 'seam', 'unknown', 'overlapping-parents'))
def test_independent_sweep_matches_small_adversarial_bank(kind):
    _, value = cases.build(kind, 1)
    assert canonical(oracle.component_maps(value['pieces'], core.seed_for(kind, 1))) == canonical(value['bundle'])


def test_frozen_scores_both_weightings_and_all_copied_counterparts_replay(example):
    p = example['prepared']
    result = pipe.score_cell(p, example['models'])
    assert oracle.verify_scores(p, example['models'], result) == len(result['rows']) == 16384
    oracle.verify_qualifiers(p, example['models'], result)
    assert any(r['paired_edges'] for r in result['paired'])
    for row in result['paired']:
        for delta in row['reference_and_identity_deltas']:
            assert delta == [None, None] or max(map(abs, delta)) <= 1e-11
        assert row['transformed_domain_status'] == 'no-operational-counterpart'
    for row in result['diagnostics']:
        if row['scored_edges'] == 0:
            assert row['observed'] is None and row['status'] == 'missing' and row['limited']


def test_numeric_score_tampering_is_rejected(example):
    result = pipe.score_cell(example['prepared'], example['models'])
    result['rows'][0]['C'] = .25
    with pytest.raises((ValueError, AssertionError)):
        oracle.verify_scores(example['prepared'], example['models'], result)


def test_checkpoint_requires_all_members_and_identity(tmp_path):
    from v2.predictive_growth.runtime import atomic, sha
    atomic(tmp_path/'one.json', {'one': 1})
    task = dict(kind='cells', key='example')
    runner.seal(tmp_path, 'ID', task, ['one.json'])
    assert runner.checkpoint(tmp_path, 'ID', task)
    with pytest.raises(ValueError):
        runner.checkpoint(tmp_path, 'OTHER', task)
    atomic(tmp_path/'one.json', {'one': 2})
    with pytest.raises(ValueError):
        runner.checkpoint(tmp_path, 'ID', task)


def test_paths_cannot_escape_and_dry_run_never_reads_hsi(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError):
        runner.checked(tmp_path, '../outside', 'X')
    monkeypatch.setattr(runner, 'identity', lambda args: pytest.fail('dry run opened inputs'))
    assert runner.main(['--stage', 'prepare', '--run-dir', str(tmp_path)]) == 0
    assert 'Dry run' in capsys.readouterr().out


def test_commands_use_ordinary_double_quotes_and_separate_stages(tmp_path):
    cmd = runner.command('analyse', tmp_path/'analysis', tmp_path/'prepared', 'SHA')
    assert cmd.startswith('& "') and "'" not in cmd and '\n' not in cmd
    assert '"--stage" "analyse"' in cmd and '"--prepared-manifest-sha256" "SHA"' in cmd


def test_oracle_has_no_import_of_new_producer_or_executor():
    import ast
    tree = ast.parse(Path(oracle.__file__).read_text(encoding='utf-8'))
    forbidden = {'transformed_order_pipeline', 'transformed_order_source', 'hsi_v2_b_transformed_order_source'}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            assert all(a.name not in forbidden for a in n.names)
        if isinstance(n, ast.Import):
            assert all(a.name.split('.')[-1] not in forbidden for a in n.names)


@pytest.mark.parametrize('kind', ('changed-order', 'unknown', 'flat'))
def test_full_weighted_reference_activity_and_domain_fences(kind):
    _, value = cases.build(kind, 1)
    pieces = value['pieces']
    nsource = sum(p['track'] == 0 for p in pieces)
    index, expressions, ids = {}, [], []
    source_index = {}
    for i, p in enumerate(pieces):
        c = p['certificate']
        key = ('source', *c['affine']) if c['affine'] else ('query', canonical(c['expression']).decode())
        if key not in index:
            index[key] = len(expressions); expressions.append(key)
        ids.append(index[key])
        if i < nsource and c['affine']:
            source_index[tuple(c['affine'])] = i
    prep = dict(pieces=pieces, bundle=value['bundle'], expressions=expressions, family_ids=ids,
                source_piece_count=nsource, target_piece_counterparts=[source_index.get(tuple(p['certificate']['affine']), -1)
                    if p['certificate']['affine'] else -1 for p in pieces[nsource:]])
    models = {f'{view}-{m}-{budget}': value['states'][m] for view in ('low', 'high')
              for m in ('F3', 'F4') for budget in (65536, 262144)}
    result = pipe.score_cell(prep, models)
    oracle.verify_scores(prep, models, result)
    oracle.verify_qualifiers(prep, models, result)
    if kind == 'changed-order':
        assert any(d['distinct_scores'] >= 2 and d['distinct_domain_maps'] >= 16 for d in result['diagnostics'])
    elif kind == 'unknown':
        assert all(d['limited'] for d in result['diagnostics'] if d['track'] == 1 and d['domain'] in ('all', 'U'))
    else:
        assert all(d['flat'] for d in result['diagnostics'])


def test_geometry_words_descriptors_workers_and_resume_on_synthetic_files(example, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from v2.predictive_growth.runtime import atomic, read, sha
    from v2.predictive_growth import dependency_grammar_source as saved
    prov, inputs, models = (tmp_path/n for n in ('provenance', 'inputs', 'models'))
    prov.mkdir(); inputs.mkdir(); models.mkdir()
    atomic(prov/'arena.json', example['payload'])
    bindings, model_records = [], {}
    for f in (3, 4):
        panel = dict(horizon=16, phase_quarters=0, ownership='left', ell=1 << f)
        key = saved.panel_key(panel)
        b = dict(key=key, panel=panel)
        for track, depth in enumerate((23, 24)):
            folder = inputs/f'B{depth}-{key}'
            folder.mkdir()
            e = example['events'][track][0]
            np.save(folder/'events.npy', e)
            lineage = np.full((len(e), 5), -1, np.int64); lineage[:, 0] = 0
            np.save(folder/'event_lineage.npy', lineage)
            payload = dict(depth=depth, key=f'B{depth}-{key}', **panel,
                event_fields=saved.EVENT_FIELDS, lineage_fields=saved.LINEAGE_FIELDS, events=len(e),
                source_chars=example['arena'].size(example['views'][track]),
                source_bits=example['arena'].rank(example['views'][track], example['arena'].size(example['views'][track])))
            atomic(folder/'receipt.json', dict(identity='PARENT', payload=payload, payload_sha256=digest(payload),
                artifacts={n: sha(folder/n) for n in ('events.npy', 'event_lineage.npy')}))
            b[f'B{depth}'] = {name: dict(path=(folder/n).relative_to(inputs).as_posix(), sha256=sha(folder/n))
                for name, n in (('events', 'events.npy'), ('lineage', 'event_lineage.npy'), ('receipt', 'receipt.json'))}
        bindings.append(b)
        records = {}
        for m in ('F3', 'F4'):
            for budget in (65536, 262144):
                name = key+f'-{m}-{budget}.json'
                atomic(models/name, example['models'][f'{"low" if f == 3 else "high"}-{m}-{budget}'])
                records[f'{m}-{budget}'] = dict(path=name, sha256=sha(models/name))
        model_records[key] = records
    atomic(prov/'manifest.json', dict(artifacts={'arena.json': sha(prov/'arena.json')}))
    base = dict(code={n: sha(runner.ROOT/n) for n in runner.CODE},
        cells=[example['prepared']['cell']], widths=[64], views=list(example['views']),
        bindings=bindings, model_records=model_records, source_run=str(inputs), parent_identity='PARENT',
        provenance_run=str(prov), arena_sha256=sha(prov/'arena.json'), models_run=str(models),
        model_manifest_sha256='SYNTHETIC', construction_frame_cuts=[], snapshot_payload_reads=0,
        provenance_manifest_sha256=sha(prov/'manifest.json'))
    args = SimpleNamespace(stage='prepare', run_dir=tmp_path/'prepare', workers=1, prepared_run=None,
                           prepared_manifest_sha256=None)
    def identity(a):
        return dict(base, stage=a.stage, prepared_run=str(a.prepared_run) if a.prepared_run else None,
                    prepared_manifest_sha256=a.prepared_manifest_sha256)
    monkeypatch.setattr(runner, 'identity', identity)
    monkeypatch.setattr(runner, 'schedule', lambda fn, tasks, *rest: [fn(t) for t in tasks])
    assert runner.run_stage(args) == 0
    prepare_sha = sha(args.run_dir/'manifest.json')
    assert runner.run_stage(args) == 0
    assert sha(args.run_dir/'manifest.json') == prepare_sha
    q = oracle.codec.Reader(example['payload'])
    response = oracle.Responses(q)
    for b in bindings:
        oracle.verify_panel(q, response, base, b, args.run_dir/'panels'/b['key'])
    p, frozen = oracle.verify_prepared_cell(base, base['cells'][0], args.run_dir)
    args.stage, args.prepared_run = 'analyse', args.run_dir
    args.run_dir, args.prepared_manifest_sha256 = tmp_path/'analyse', prepare_sha
    assert runner.run_stage(args) == 0
    key = pipe.old.cell_key(base['cells'][0])
    rr = read(args.run_dir/'cells'/key/'analysis.json')
    oracle.verify_scores(p, frozen, rr)
    oracle.verify_qualifiers(p, frozen, rr)
    assert read(args.run_dir/'runtime/progress.json')['status'] == 'completed'
    assert read(args.run_dir/'summary.json')['score_rows'] == 16384
    # Exercise the complete independent staged verifier on synthetic files only.
    # No production CLI option relaxes the fixed 208-cell registry.
    monkeypatch.setattr(oracle, 'expected_cells', lambda: base['cells'])
    analysis_sha = sha(args.run_dir/'manifest.json')
    assert oracle.verify_run(args.run_dir, analysis_sha) == 0
    report = args.run_dir.with_name(args.run_dir.name+'_review.json')
    report_sha = sha(report)
    assert read(report)['score_rows'] == 16384 and read(report)['status'] == 'verified'
    assert oracle.verify_run(args.run_dir, analysis_sha) == 0
    assert sha(report) == report_sha
    with (args.run_dir/'all_scores.csv').open('a') as out:
        out.write('tamper\n')
    with pytest.raises(ValueError, match='member'):
        oracle.verify_run(args.run_dir, analysis_sha)


def test_streaming_batches_keep_every_event_and_copy_seam_word():
    p = interval.Demand()
    text = '(11)'*600
    s = p.source(cases.word(p.g, text), 'S')
    t = p.concat(s, s)
    a = source.Arena(p.encode([s, t]))
    es, et = events_for(text), events_for(text*2)
    record, arrays, words = pipe.panel_binding(a, [s, t], [es, et], 8, cuts=[len(text)])
    assert record['events'] == [600, 1200] and record['response_rows_verified'] == 1800
    assert np.array_equal(arrays['matches'], np.tile(np.arange(600, dtype=np.int64), 2))
    for k in (1, 2, 3, 4):
        target = [r for r in words[1] if r['order'] == k]
        assert sum(r['A'] for r in target) == k
        assert sum(r['A_crosses_construction_frame'] for r in target) == k
        assert sum(r['total'] for r in target) == 1200-k
    r = oracle.codec.Reader(p.encode([s, t]))
    q = oracle.Queries(r)
    geometry = pipe.geometry(a, t, 4)
    assert len(geometry['pieces']) == 600
    assert geometry['query_states'] > geometry['max_batch_query_states']
    oracle.verify_geometry(r, geometry)


@pytest.mark.parametrize('field', ('paired', 'diagnostics', 'family'))
def test_new_ledgers_fail_closed_on_tampering(example, field):
    prep = json.loads(canonical(example['prepared']))
    result = pipe.score_cell(prep, example['models'])
    if field == 'paired':
        row = next(r for r in result['paired'] if r['paired_edges'])
        row['reference_and_identity_deltas'][0][0] = .125
    elif field == 'diagnostics':
        result['diagnostics'][0]['limited'] = not result['diagnostics'][0]['limited']
    else:
        prep['family_ids'][0] = len(prep['expressions'])-1
    with pytest.raises(ValueError):
        oracle.verify_families(prep, [h for g in example['geo'] for h in g['handles']])
        oracle.verify_scores(prep, example['models'], result)
        oracle.verify_qualifiers(prep, example['models'], result)


def test_active_clock_resumption_excludes_machine_off_time(tmp_path, monkeypatch):
    now = [1000.]
    monkeypatch.setattr(runner, 'active_seconds', lambda: now[0])
    clock = runner.RunBudget(tmp_path, previous=123., seconds=86400, rss_limit=20 << 30)
    now[0] += 5
    assert clock.elapsed == 128.
    # No elapsed increment is added from the wall clock or a saved timestamp.
    assert clock.previous == 123.
