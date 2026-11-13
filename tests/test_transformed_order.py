import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import hsi_v2_b_transformed_order as runner
from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import transformed_order as core
from v2.predictive_growth import transformed_order_cases as cases
from v2.predictive_growth import transformed_order_verify as oracle
from v2.predictive_growth.ordered_provenance import CapabilityLimit
from v2.predictive_growth.runtime import atomic, canonical, sha


@pytest.fixture(scope='module')
def bank():
    return {k: cases.build(k, 1) for k in cases.KINDS}


@pytest.mark.parametrize('kind', cases.KINDS)
def test_entire_bank_literal_ancestry_maps_probabilities_and_copy_invariance(bank, kind):
    payload, result = bank[kind]
    result = json.loads(canonical(result))
    check = oracle.verify(payload, result)
    assert check['status'] == 'verified' and check['score_rows'] == 2*2*2*4*128


def test_predeclared_activity_and_negative_controls(bank):
    rows = [runner.capability(v) for _, v in bank.values()]
    assert runner.activity(rows)
    assert next(r for r in rows if r['kind'] == 'changed-order')['max_distinct_scores'] >= 2
    assert next(r for r in rows if r['kind'] == 'flat')['flat']
    for k in ('immobile', 'overlapping-parents', 'literal-alias'):
        assert next(r for r in rows if r['kind'] == k)['immobile']


def test_unknown_domain_cannot_borrow_global_support(bank):
    _, result = bank['unknown']
    for d in result['diagnostics'].values():
        assert d['components'] == 41 and d['distinct_maps'] == 128
        for r in d['rows']:
            if r['track'] == 1 and r['domain'] == 'U':
                assert r['limited'] and r['status'] == 'unresolved-provenance'
                assert 'unknown-provenance' in r['limitation_reasons']
                assert r['contributing_bundles'] <= 3
            if r['track'] == 1 and r['domain'] == 'all':
                assert r['limited'] and 'unknown-provenance' in r['limitation_reasons']
            if r['domain'] == 'C':
                assert not r['limited'] and r['unknown_edges'] == 0


def test_empty_domain_is_missing_not_well_supported(bank):
    _, result = bank['exact-copy']
    for d in result['diagnostics'].values():
        for r in d['rows']:
            if r['domain'] in ('A', 'U'):
                assert r['limited'] and r['status'] == 'missing'
                assert r['scored_edges'] == r['contributing_bundles'] == 0
                assert r['distinct_domain_maps'] == 1
                assert 'no-scored-edges' in r['limitation_reasons']


def test_global_mobility_does_not_imply_domain_mobility(bank):
    _, result = bank['exact-copy']
    pieces = json.loads(canonical(result['pieces']))
    for p in pieces:
        p['barrier_before'] = True
    pieces[1]['barrier_before'] = False
    pieces[0]['low']['head'] = [-1]*4
    pieces[1]['low']['tail'] = [-1]*4
    bundle = core.bundle_maps(pieces, 8)
    assert bundle['distinct_maps'] >= 16
    scores = core.score(pieces, bundle['maps'], result['states']['F3'])
    expected = oracle.scores_oracle(pieces, bundle['maps'], result['states']['F3'])
    oracle.equal(expected, scores)
    d = core.diagnostics(pieces, bundle, scores)
    oracle.equal(oracle.diagnostics_oracle(pieces, bundle, expected), d)
    selected = [r for r in d['rows'] if r['track'] == 0 and r['domain'] == 'all']
    assert selected and all(r['immobile'] and r['limited'] and r['scored_edges'] == 1
                            and r['distinct_domain_maps'] == 1 and r['contributing_bundles'] == 2 for r in selected)


def test_activity_gate_rejects_unknown_qualification_omission(bank):
    rows = [runner.capability(v) for _, v in bank.values()]
    assert runner.activity(rows)
    corrupted = json.loads(canonical(rows))
    for row in corrupted:
        if row['kind'] == 'unknown':
            row['unknown_rows_all_limited'] = False
    assert not runner.activity(corrupted)


def test_patch_leaves_all_primary_kernel_definitions_unchanged():
    import ast
    import hashlib
    tree = ast.parse(Path(core.__file__).read_text(encoding='utf-8'))
    unchanged = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name != 'diagnostics']
    payload = ast.dump(ast.Module(body=unchanged, type_ignores=[]), include_attributes=False).encode()
    # Original pre-patch definitions: ancestry, responses, words, maps and scores.
    assert hashlib.sha256(payload).hexdigest().upper() == '6178DDE59CD1BDA1F706734EBB909875D080948818E05954F0B6A045CF829291'


@pytest.mark.parametrize('damage', ('parent', 'map', 'score', 'diagnostic', 'operation', 'rank', 'bit', 'value'))
def test_adversarial_tamper_stops(bank, damage):
    payload, original = bank['nested-collapse']
    result = json.loads(canonical(original))
    if damage == 'parent':
        result['pieces'][-1]['certificate']['ancestor_hulls'][0][2] -= 1
    elif damage == 'operation':
        result['pieces'][-1]['certificate']['operations'] = []
    elif damage == 'map':
        result['bundle']['maps'][1][0] = result['bundle']['maps'][1][1]
    elif damage == 'score':
        result['scores']['F3'][0]['C'] += .1
    elif damage == 'diagnostic':
        result['diagnostics']['F3']['rows'][0]['distinct_scores'] += 1
    else:
        result['response']['event'][dict(rank=4, bit=2, value=5)[damage]] += 1
    with pytest.raises(ValueError, match='B6g independent'):
        oracle.verify(payload, result)


def test_compressed_nested_many_to_one_retains_all_parent_hulls():
    p = interval.Demand()
    root = cases.word(p.g, '((11)(00))')
    s = p.source(root, 'S', 2**32+11, 9)
    x = p.prune(p.prune(s, 'P1'), 'P2')
    c = core.Queries(p).certificate(x, 0, 1)
    assert c['physical_class'] == 'A' and c['flags'] == ('collapse',)
    assert c['ancestor_hulls'] == (('S', 2**32+11, 2**32+21),)
    assert c['operations'] == ('P1', 'P2')
    assert c['expression']['semantics'] == 'complete-ordered-parent-DAG'
    reader = oracle.Reader(p.encode([s, x]))
    oracle.equal(oracle.certificate(reader, c['expression']), c)


def test_active_hybrid_pruning_and_post_trim_queries_keep_all_parents():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '(11)'*10), 'S')
    target = p.hybrid(s, (30, 8, 2), 'H-active')
    assert p.size(target) < p.size(s)
    assert any(row[5] > 0 for row in p.views[target].data[4])
    q = core.Queries(p)
    reader = oracle.Reader(p.encode([s, target]))
    n = p.size(target)
    assert 'collapse' in q.certificate(target, 0, n)['flags']
    for lo in range(n+1):
        for hi in range(lo, n+1):
            cert = q.certificate(target, lo, hi)
            oracle.equal(oracle.certificate(reader, cert['expression']), cert)


def test_conservative_hull_can_overconnect_but_never_erase_alias():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '0'*20), 'S')
    a = p.concat(p.slice(s, 0, 2), p.slice(s, 18, 20))
    b = p.slice(s, 8, 10)
    q = core.Queries(p)
    cs = [q.certificate(v, 0, p.size(v)) for v in (a, b)]
    assert cs[0]['physical_class'] == 'A'
    assert core.bundles([dict(certificate=c) for c in cs]) == [[0, 1]]


def test_event_certificate_is_not_just_ancestry():
    p = interval.Demand()
    v = p.source(cases.word(p.g, '((11)(01))'), 'S')
    assert core.Queries(p).certificate(v, 0, 10)['physical_class'] == 'C'
    assert core.certify_event(p, v, [0, 10, 0, 4, 2, 0])['rank'] == 2
    for bad in ([0, 10, 0, 4, 1, 0], [0, 10, 0, 4, 2, 1], [0, 10, 1, 5, 2, 0]):
        with pytest.raises(ValueError, match='response'):
            core.certify_event(p, v, bad)


@pytest.mark.parametrize('word', ('(1)(1)', '(()1)', '(11', '11)', '()'))
def test_response_rejects_empty_nonprimitive_and_unbalanced_support(word):
    p = interval.Demand()
    v = p.source(cases.word(p.g, word), 'S')
    bits = sum(c in '01' for c in word)
    with pytest.raises(ValueError):
        core.certify_event(p, v, [0, len(word), 0, bits, 2, 1])


def test_word_partition_exact_counts_and_no_reconnection():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '000000'), 'S')
    q = core.Queries(p)
    certs = [q.certificate(s, i, i+1) for i in range(6)]
    a = core.word_partition([1, 2, 3, 4, 5, 6], certs, 2)
    assert a['counts'] == dict(C=4, A=0, U=0)
    b = core.word_partition([1, 2, 3, 4, 5, 6], certs, 2, [0, 0, -1, 1, 1, 1])
    assert b['total'] == 1 and b['rows'][0]['position'] == 5
    certs[2] = dict(certs[2], physical_class='U', affine=None)
    assert core.word_partition([1]*6, certs, 2)['counts'] == dict(C=1, A=0, U=3)


def test_query_budget_stops_without_partial_certificate():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '((11))'), 'S')
    x = p.prune(p.prune(s, 'P1'), 'P2')
    with pytest.raises(CapabilityLimit, match='query-state-ceiling'):
        core.Queries(p, limit=1).certificate(x, 0, 1)


def test_empty_query_is_neutral_not_unknown():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '11'), 'S')
    c = core.Queries(p).certificate(s, 1, 1)
    assert c['chars'] == 0 and c['flags'] == () and c['ancestor_hulls'] == ()


def test_local_view_offsets_must_not_be_mistaken_for_physical_coordinates():
    p = interval.Demand()
    s = p.source(cases.word(p.g, '0000'), 'S')
    q = core.Queries(p)
    cs = [q.certificate(p.slice(s, i, i+1), 0, 1) for i in range(3)]
    with pytest.raises(ValueError, match='physical coordinates'):
        core.word_partition([1, 2, 3], cs, 2)
    assert core.word_partition([1, 2, 3], cs, 2, physical_starts=[100, 101, 102])['counts']['C'] == 1


@pytest.mark.parametrize('symbols', ([0, -1, 1, -1], [0, 72, -1, -1], [0, 1, 2], [True, -1, -1, -1]))
def test_descriptor_validation_precedes_numeric_cast(bank, symbols):
    _, v = bank['exact-copy']
    pieces = json.loads(canonical(v['pieces']))
    pieces[0]['low']['head'] = symbols
    with pytest.raises(ValueError, match='descriptor'):
        core.score(pieces, v['bundle']['maps'], v['states']['F3'])


def test_determinism_and_noncolliding_track_maps(bank):
    _, v = bank['changed-order']
    b = core.bundle_maps(v['pieces'], core.seed_for('changed-order', 1))
    assert b == v['bundle']
    for m in b['maps']:
        assert sorted(m) == list(range(len(m)))
        for i, j in enumerate(m):
            assert v['pieces'][i]['track'] == v['pieces'][j]['track']


def test_barrier_is_not_a_new_edge(bank):
    _, v = bank['exact-copy']
    edges = core.edge_records(v['pieces'])
    assert len([e for e in edges if e['track'] == 0]) == 39
    assert len([e for e in edges if e['track'] == 1]) == 78


def test_independent_module_has_no_producer_or_numeric_imports():
    import ast
    tree = ast.parse(Path(oracle.__file__).read_text(encoding='utf-8'))
    names = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not any(any(x in n for x in ('transformed_order', 'numpy', 'numba', 'finite_memory')) for n in names)


def test_manifest_identity_and_path_safety(tmp_path):
    atomic(tmp_path/'identity.json', dict(a=1))
    atomic(tmp_path/'manifest.json', dict(schema='hsi-b6g-synthetic-manifest-v1',
        identity_sha256=sha(tmp_path/'identity.json'), artifacts={'identity.json': sha(tmp_path/'identity.json')}))
    assert runner.inventory(tmp_path, sha(tmp_path/'manifest.json'))
    with pytest.raises(ValueError, match='member'):
        runner.checked(tmp_path, '../outside', '0'*64)
    atomic(tmp_path/'identity.json', dict(a=2))
    with pytest.raises(ValueError, match='identity'):
        runner.inventory(tmp_path, sha(tmp_path/'manifest.json'))


def test_staged_cli_smoke_resume_and_external_independent_report(tmp_path, monkeypatch, bank):
    run = tmp_path/'synthetic'
    tasks = [dict(kind=k, seed=1, key=k+'-s1') for k in ('exact-copy', 'changed-order')]
    value = dict(runner.identity(), tasks=tasks)
    monkeypatch.setattr(runner, 'identity', lambda: value)
    monkeypatch.setattr(cases, 'build', lambda kind, seed: bank[kind])
    args = SimpleNamespace(run_dir=run, report=None, manifest_sha256=None)
    runner.synthetic(args)
    before = sha(run/'manifest.json')
    args.manifest_sha256 = before
    runner.verify(args)
    assert json.loads((tmp_path/'synthetic_review.json').read_text())['status'] == 'verified'
    monkeypatch.setattr(cases, 'build', lambda *args: pytest.fail('completed cases repeated'))
    runner.synthetic(args)
    assert sha(run/'manifest.json') == before
    args.report = run/'bad-review.json'
    with pytest.raises(ValueError, match='outside'):
        runner.verify(args)
    atomic(run/'extra.json', dict(bad=1))
    with pytest.raises(ValueError, match='inventory'):
        runner.inventory(run, before)
