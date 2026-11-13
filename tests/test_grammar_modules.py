from copy import deepcopy
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
import sqlite3

import pytest

import hsi_v2_b_grammar_module_census as cli
from v2.predictive_growth import grammar_modules as core
from v2.predictive_growth import grammar_modules_oracle as oracle
from v2.predictive_growth.grammar_module_bank import literal_modules, word, cases
from v2.predictive_growth.module_mobility_disk import Store
from v2.predictive_growth.module_mobility_disk_oracle import Replay, Source
from v2.predictive_growth.runtime import atomic, digest, read, sha


@pytest.mark.parametrize('seed', range(24))
def test_intrinsic_domains_against_complete_literal_parser(tmp_path, seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('01()') for _ in range(177))
    for skew in (False, True):
        g = word(text, skew)
        nav = core.Navigator(g)
        for k in range(1, 7):
            actual = sorted({tuple(r['span']) for r in
                (nav.anchor(t, 1 << k) for t in range(0, len(text), 1 << k)) if r['span']})
            # For width greater than the word, both domains are empty.
            assert actual == literal_modules(text, k)
        data = g.encode(16 << 20)
        folder = tmp_path/str(skew); folder.mkdir()
        decoded = cli.io.prior.graph.decode(data, 16 << 20)
        store = Store(folder/'s.sqlite', decoded, cache=16)
        navigator = core.Navigator(decoded)
        try:
            for k in (1, 2, 3, 4, 6):
                values = core.census(store, navigator, k)
                cli.write_band(folder/str(k), values, lambda: None)
                assert [(r['start_char'], r['stop_char']) for r in values[1]] == literal_modules(text, k)
                expected = defaultdict(list)
                for j, r in enumerate(values[1]):
                    part = text[r['start_char']:r['stop_char']]
                    expected[part.translate(str.maketrans('01', '**'))].append((j, part))
                literal_classes = sorted((tuple(j for j, _ in members), sorted(Counter(p for _, p in members).values()))
                                         for members in expected.values())
                assert sorted((tuple(c['modules']), sorted(t['count'] for t in c['contents']))
                              for c in values[2]) == literal_classes
        finally:
            store.close()
        replay = Replay(folder/'s.sqlite', Source(data), folder/'review')
        try:
            reference = oracle.Navigation(replay.source)
            for k in (1, 2, 3, 4, 6):
                oracle.verify_band(replay, reference, folder/str(k), k)
            replay.proofs()
        finally:
            replay.close()


@pytest.mark.parametrize('seed', range(8))
def test_first_last_depth_queries_and_open_fringe_literal(seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('01()') for _ in range(99))
    g = word(text, bool(seed % 2)); nav = core.Navigator(g)
    source = Source(g.encode(16 << 20)); ref = oracle.Navigation(source)
    depths = [0]
    for c in text:
        depths.append(depths[-1]+(1 if c == '(' else -1 if c == ')' else 0))
    for _ in range(100):
        a, b = sorted(rng.sample(range(len(text)+1), 2))
        k = rng.randint(min(depths)-1, max(depths)+1)
        matches = [i for i in range(a, b+1) if depths[i] == k]
        assert nav.find(a, b, k) == ref.find(a, b, k) == (matches[0] if matches else None)
        assert nav.find(a, b, k, True) == ref.find(a, b, k, True) == (matches[-1] if matches else None)
    for t in range(len(text)+1):
        assert nav.prefix(t) == ref.prefix(t) == (depths[t], min(depths[:t+1]))


def tiny(tmp_path):
    g = word('(00)(11)(00)(11)(((0')
    payload = g.encode(16 << 20)
    decoded = cli.io.prior.graph.decode(payload, 16 << 20)
    store = Store(tmp_path/'s.sqlite', decoded)
    values = core.census(store, core.Navigator(decoded), 2)
    cli.write_band(tmp_path/'band', values, lambda: None)
    store.close()
    return payload, values


def test_mobile_flat_singleton_and_fixed_open_fringe(tmp_path):
    _, values = tiny(tmp_path)
    anchors, rows, classes, gaps, summary = values
    assert [r['start_char'] for r in rows] == [0, 4, 8, 12]
    assert classes[0]['status'] == 'mobile' and classes[0]['bit_only'] is False
    assert [c['count'] for c in classes[0]['contents']] == [2, 2]
    assert gaps == [[16, 20]] and summary['structured_mobile_classes'] == 1
    assert summary['fixed_chars'] == 4 and summary['bit_only_mobile_classes'] == 0


@pytest.mark.parametrize('damage', ['omitted', 'interval', 'mask', 'witness', 'gap', 'anchor', 'summary', 'sql'])
def test_independent_oracle_rejects_tampering(tmp_path, damage):
    data, values = tiny(tmp_path)
    if damage == 'omitted':
        p = tmp_path/'band/modules.csv'; lines = p.read_text().splitlines(); p.write_text('\n'.join(lines[:-1])+'\n')
    elif damage in ('interval', 'sql'):
        with sqlite3.connect(tmp_path/'s.sqlite') as d:
            d.execute('UPDATE grammar_modules SET start_char=start_char+1 WHERE module=0')
    elif damage == 'mask':
        with sqlite3.connect(tmp_path/'s.sqlite') as d:
            d.execute('UPDATE terms SET mask=id WHERE code=0')
    elif damage == 'witness':
        p = tmp_path/'band/classes.json'; v = read(p); v[0]['distinguishing_witnesses'][0]['difference'][0] = 0; atomic(p, v)
    elif damage == 'gap':
        atomic(tmp_path/'band/gaps.json', [])
    elif damage == 'anchor':
        p = tmp_path/'band/anchors.jsonl'; p.write_text(p.read_text().replace('"span":[0,4]', '"span":null'))
    else:
        p = tmp_path/'band/summary.json'; v = read(p); v['mobile_chars'] += 1; atomic(p, v)
    replay = Replay(tmp_path/'s.sqlite', Source(data), tmp_path/'review')
    try:
        with pytest.raises((ValueError, IndexError, TypeError)):
            oracle.verify_band(replay, oracle.Navigation(replay.source), tmp_path/'band', 2)
            replay.proofs()
    finally:
        replay.close()


def test_transactional_module_resume(tmp_path):
    data = word('(00)(11)'*3).encode(16 << 20)
    g = cli.io.prior.graph.decode(data, 16 << 20)
    store = Store(tmp_path/'s.sqlite', g)
    nav = core.Navigator(g)
    def interrupt(phase, done, total):
        if phase == 'word proofs' and done == 2:
            raise RuntimeError('interrupt')
    with pytest.raises(RuntimeError, match='interrupt'):
        core.census(store, nav, 2, interrupt)
    store.close()
    store = Store(tmp_path/'s.sqlite', g)
    before = store.next_fragment
    try:
        result = core.census(store, core.Navigator(g), 2)
        assert len(result[1]) == 6 and store.next_fragment >= before
        cli.write_band(tmp_path/'band', result, lambda: None)
    finally:
        store.close()
    replay = Replay(tmp_path/'s.sqlite', Source(data), tmp_path/'review')
    try:
        oracle.verify_band(replay, oracle.Navigation(replay.source), tmp_path/'band', 2)
        replay.proofs()
    finally:
        replay.close()


def test_large_compressed_profiles_are_not_literal_expansions(tmp_path):
    for name, original, levels, text in cases():
        if text is not None:
            continue
        data = original.encode(16 << 20)
        g = cli.io.prior.graph.decode(data, 16 << 20)
        nav = core.Navigator(g)
        reference = oracle.Navigation(Source(data))
        for k in levels:
            width = 1 << k
            spans = sorted({tuple(r['span']) for r in
                (nav.anchor(i*width, width) for i in range(core.anchor_count(nav.size, k))) if r['span']})
            for a, b in spans:
                reference.check_maximal(a, b, width)
        assert nav.visits < 20_000_000
        if name == 'huge-small-groups-only':
            assert not spans and nav.size > 2**32


def test_unknown_source_rejected_and_dry_run_opens_nothing(tmp_path, monkeypatch):
    g = cli.io.prior.graph.Graph(); g.root = g.add(3, (100, 50))
    with pytest.raises(Exception, match='exact symbols'):
        core.Navigator(g)
    monkeypatch.setattr(cli.io, 'inputs', lambda *a: pytest.fail('dry run opened HSI'))
    assert cli.main(['--stage', 'run', '--run-dir', str(tmp_path)]) == 0


def test_matching_oracle_does_not_import_producer():
    import ast
    tree = ast.parse(Path(oracle.__file__).read_text())
    assert {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} <= {'bisect', 'collections', 'functools', 'module_mobility_oracle'}


def test_missing_group_rejected_even_with_consistent_csv_sql_gaps_and_anchors(tmp_path):
    data, _ = tiny(tmp_path)
    p = tmp_path/'band/modules.csv'; lines = p.read_text().splitlines(); p.write_text('\n'.join(lines[:-1])+'\n')
    with sqlite3.connect(tmp_path/'s.sqlite') as d:
        d.execute('DELETE FROM grammar_modules WHERE module=3')
        d.execute('UPDATE anchors SET start_char=NULL,stop_char=NULL WHERE ordinal=3')
    atomic(tmp_path/'band/gaps.json', [[12, 20]])
    p = tmp_path/'band/anchors.jsonl'; p.write_text(p.read_text().replace('"span":[12,16]', '"span":null'))
    replay = Replay(tmp_path/'s.sqlite', Source(data), tmp_path/'review')
    try:
        with pytest.raises(ValueError, match='uncovered eligible'):
            oracle.verify_band(replay, oracle.Navigation(replay.source), tmp_path/'band', 2)
    finally:
        replay.close()


def test_inner_eligible_group_rejected_when_parent_is_eligible():
    source = Source(word('((00)(11))').encode(16 << 20))
    with pytest.raises(ValueError, match='not maximal'):
        oracle.Navigation(source).check_maximal(1, 5, 4)


def pipeline_fixture(tmp_path, monkeypatch):
    """CLI harness only; real 32-case bank is executed separately, never forged as evidence."""
    folder = tmp_path/'input'; folder.mkdir()
    data = word('(00)(11)(00)(11)(((0').encode(16 << 20)
    g = cli.io.prior.graph.decode(data, 16 << 20)
    atomic(folder/'B23.bin', data)
    atomic(folder/'B23.json', dict(summary=asdict(g.summaries[g.root]), snapshot_payload_reads=0,
            snapshot_payload_writes=0, independent_snapshot_payload_equality_claim=False))
    atomic(folder/'parent_manifest.json', dict(artifacts={'sources/'+n: sha(folder/n) for n in ('B23.bin', 'B23.json')}))
    monkeypatch.setattr(cli.io, 'B5_SHA', sha(folder/'parent_manifest.json'))
    monkeypatch.setattr(cli, 'LEVELS', [2, 3, 4, 6])
    bank = tmp_path/'bank'; bank.mkdir()
    atomic(bank/'report.json', dict(passed=True, cases=[{}]*32))
    atomic(bank/'manifest.json', dict(schema='b6j-synthetic-bank-v1', code=cli.code(), artifacts={'report.json': sha(bank/'report.json')}))
    run = tmp_path/'run'
    args = ['--stage', 'run', '--run-dir', str(run), '--source-inputs', str(folder),
            '--fixtures-manifest', str(bank/'manifest.json'), '--fixtures-manifest-sha256', sha(bank/'manifest.json'), '--execute']
    return run, args


def test_cli_roundtrip_resume_and_readonly_verification(tmp_path, monkeypatch):
    run, args = pipeline_fixture(tmp_path, monkeypatch)
    assert cli.main(args) == 0
    before = {n: sha(run/n) for n in cli.names()}
    manifest = sha(run/'manifest.json')
    assert cli.main(args) == 0
    assert not run.with_name('run_review.json').exists()
    assert cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', manifest, '--execute']) == 0
    assert read(run.with_name('run_review.json'))['modules'] == 4
    assert before == {n: sha(run/n) for n in cli.names()} and sha(run/'manifest.json') == manifest


def test_cli_resume_after_interruption_and_reject_changed_identity(tmp_path, monkeypatch):
    run, args = pipeline_fixture(tmp_path, monkeypatch)
    original = cli.write_band
    def stop(folder, *a):
        if folder.name == 'band-3':
            raise RuntimeError('deliberate band stop')
        return original(folder, *a)
    monkeypatch.setattr(cli, 'write_band', stop)
    with pytest.raises(RuntimeError, match='band stop'):
        cli.main(args)
    first = sha(run/'band-2/checkpoint.json')
    monkeypatch.setattr(cli, 'write_band', original)
    assert cli.main(args) == 0 and sha(run/'band-2/checkpoint.json') == first
    monkeypatch.setattr(cli, 'LEVELS', [2, 3])
    with pytest.raises(ValueError, match='identity'):
        cli.main(args)


def test_verify_requires_explicit_manifest_binding_without_touching_results(tmp_path):
    with pytest.raises(ValueError, match='manifest-sha256'):
        cli.main(['--stage', 'verify', '--run-dir', str(tmp_path), '--execute'])
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize('text', ['', '00110', '((((0', '))))0', '()()'])
def test_empty_and_unmatched_domains(text):
    nav = core.Navigator(word(text))
    for k in (1, 2, 4):
        found = sorted({tuple(r['span']) for r in (nav.anchor(i*(1 << k), 1 << k)
            for i in range(core.anchor_count(nav.size, k))) if r['span']})
        assert found == literal_modules(text, k)


def test_anchor_in_final_short_cell_is_not_omitted():
    nav = core.Navigator(word('0(000000)'))
    assert nav.size == 9 and core.anchor_count(nav.size, 3) == 2
    assert nav.anchor(0, 8)['span'] is None
    assert nav.anchor(8, 8)['span'] == [1, 9]


def test_completed_bank_is_idempotent_and_does_not_recompute(tmp_path, monkeypatch):
    from v2.predictive_growth import grammar_module_bank as bank
    atomic(tmp_path/'identity.json', dict(schema='b6j-synthetic-identity-v1', code=cli.code(),
           plan_sha256=sha(cli.PLAN), authorization_sha256=sha(cli.AUTH)))
    atomic(tmp_path/'report.json', dict(passed=True, cases=[{}]*32))
    atomic(tmp_path/'manifest.json', dict(schema='b6j-synthetic-bank-v1', code=cli.code(),
           artifacts={n: sha(tmp_path/n) for n in ('identity.json', 'report.json')}))
    before = sha(tmp_path/'manifest.json')
    monkeypatch.setattr(bank, 'cases', lambda: pytest.fail('completed bank recomputed'))
    assert bank.run_bank(tmp_path) == 0 and sha(tmp_path/'manifest.json') == before


def test_word_proof_phase_is_announced_before_computing_components(tmp_path):
    g = word('(00)(11)')
    store = Store(tmp_path/'s.sqlite', g)
    events, build = [], store.build
    def checked(*args):
        assert events[-1][0] == 'word proofs'
        return build(*args)
    store.build = checked
    try:
        core.census(store, core.Navigator(g), 2, lambda *event: events.append(event))
    finally:
        store.close()
