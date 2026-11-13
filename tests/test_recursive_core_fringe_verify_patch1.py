import json
import random
import sqlite3

import pytest

from v2.predictive_growth import fixed_policy as model
from v2.predictive_growth import fixed_policy_oracle as reference
from v2.predictive_growth import recursive_core_fringe as producer
from v2.predictive_growth import recursive_core_fringe_bank as bank
from v2.predictive_growth import recursive_core_fringe_oracle as old
from v2.predictive_growth.recursive_core_fringe_verify_patch1 import Reader
from v2.predictive_growth import fixed_policy_bank
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_disk import Store
from v2.predictive_growth.runtime import sha


def certificate(folder, graph):
    folder.mkdir()
    store = Store(folder/'source.sqlite', graph)
    contents = fixed_policy_bank.forest(store, graph.root)
    masks = [store.term(i)[7] for i in contents]
    store.db.commit(); store.close()
    g, keys, frozen = model.model(4)
    source = producer.Source(folder/'source.sqlite', folder/'plan.sqlite')
    try:
        source.shapes(); planner = producer.Decompose(source, g, keys, frozen)
        pid, gid = planner.plan(masks); source.work.commit()
    finally:
        source.close()
    plan = old.readonly(folder/'plan.sqlite')
    source = producer.Source(folder/'source.sqlite', folder/'content.sqlite')
    try:
        source.shapes(); scorer = producer.Analyse(source, plan, g, keys)
        sid = scorer.score(gid, contents) if gid else None
        source.work.commit()
    finally:
        source.close(); plan.close()
    return masks, contents, pid, gid, sid


def reader(folder, stage='plan', guard=lambda: None):
    g, keys, frozen = reference.reference(4)
    r = Reader(folder/'source.sqlite', folder/(stage+'.sqlite'), folder/(stage+'_review.sqlite'), g, guard)
    return r, keys, frozen


@pytest.mark.parametrize('seed', range(12))
def test_exact_alignment_against_literal_substrings(tmp_path, seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('01()') for _ in range(65))
    graph = word(text); folder = tmp_path/'case'; folder.mkdir()
    store = Store(folder/'source.sqlite', graph)
    roots = fixed_policy_bank.forest(store, graph.root); store.db.commit(); store.close()
    source = producer.Source(folder/'source.sqlite', folder/'plan.sqlite')
    source.shapes()
    pairs = []
    for _ in range(80):
        a, b = sorted(rng.sample(range(len(text)+1), 2)); size = b-a
        c = rng.randrange(len(text)-size+1)
        x = list(source.sub(roots, a, b)); y = list(source.sub(roots, c, c+size))
        pairs.append((x, y, text[a:b] == text[c:c+size]))
    source.work.commit(); source.close()
    r, _, _ = reader(folder)
    try:
        r.auxiliaries()
        for x, y, expected in pairs:
            assert r.same(x, y) == expected
            assert r.same(x, r.pieces(x, 0, r.length(x)))
        assert r.same([], []) and not r.same(roots, [])
        r.work.commit()
    finally:
        r.close()
    # The canonical namespace and memo tables survive a genuine reopen.
    r, _, _ = reader(folder)
    try:
        for x, y, expected in pairs:
            assert r.same(x, y) == expected
    finally:
        r.close()


@pytest.mark.parametrize('index', range(47))
def test_existing_small_bank_proofs_and_codecs_are_unchanged(tmp_path, index):
    name, text = bank.cases()[index]; folder = tmp_path/name
    saved = bank.one(folder, text, skew=bool(index % 2), relabel=bool(index % 3 == 0))
    before = {n: sha(folder/n) for n in ('source.sqlite', 'plan.sqlite', 'analysis.sqlite')}
    r, keys, frozen = reader(folder)
    try:
        r.auxiliaries(); check = old.Check(r, frozen, keys); check.grammars()
        last = r.certificate.execute('SELECT MAX(id) FROM plans').fetchone()[0]
        masks, gid = check.plan(last)
        r.codec_candidates = keys
        for i, (mode, costs) in enumerate(saved['costs'].items()):
            old.verify_codec(r, mode, 'bank', [dict(key='x', masks=masks)], costs,
                             saved['library_payload_bits'], i)
    finally:
        r.close()
    r, keys, frozen = reader(folder, 'analysis')
    try:
        r.auxiliaries(); check = old.Check(r, frozen, keys); check.grammars()
        sid = r.certificate.execute('SELECT MAX(id) FROM scores').fetchone()[0]
        if sid:
            check.score(sid)
    finally:
        r.close()
    assert {n: sha(folder/n) for n in before} == before


@pytest.mark.parametrize('power', [12, 25, 33])
def test_one_character_shifted_giant_wrapper_stays_compressed(tmp_path, power):
    g = word('((0)(0010100))')
    for _ in range(power):
        g.root = g.cat(g.root, g.root)
    # A single giant primitive wrapper, unlike the original aligned repeat.
    g.root = g.join([g.add(1), g.root, g.add(2)])
    folder = tmp_path/'large'; masks, contents, pid, gid, sid = certificate(folder, g)
    calls = 0
    def guard():
        nonlocal calls
        calls += 1
        if calls > 1000:
            raise RuntimeError('Compressed replay work exceeded the predeclared test ceiling')
    r, keys, frozen = reader(folder, guard=guard)
    try:
        r.auxiliaries(); check = old.Check(r, frozen, keys); check.grammars()
        got, checked = check.plan(pid)
        assert checked == gid and r.same(got, masks)
        assert r.words.created < 10000 and r.words.normalized < 10000
        assert r.calls < 1_000_000
    finally:
        r.close()
    r, keys, frozen = reader(folder, 'content', guard)
    try:
        r.auxiliaries(); check = old.Check(r, frozen, keys); check.grammars()
        got, checked = check.score(sid)
        assert checked == gid and r.same(got, contents)
        assert r.calls < 1_000_000
    finally:
        r.close()


def test_uniform_virtual_children_and_far_bit_difference(tmp_path):
    g = word('0'); g.root = g.add(3, (2**40, 0))
    folder = tmp_path/'uniform'; folder.mkdir()
    store = Store(folder/'source.sqlite', g)
    roots = fixed_policy_bank.forest(store, g.root); store.db.commit(); store.close()
    source = producer.Source(folder/'source.sqlite', folder/'plan.sqlite'); source.shapes(); source.work.commit(); source.close()
    r, _, _ = reader(folder)
    try:
        same = [r.virtual(k, 0) for k in reversed(range(40))]+[r.virtual(0, 0)]
        other = same[:-1]+[r.virtual(0, 1)]
        assert r.same(roots, same)
        assert not r.same(roots, other)
        assert not r.same(roots, [r.virtual(40, 4)])
        assert r.words.normalized < 5000
    finally:
        r.close()


@pytest.mark.parametrize('damage', ['cut', 'candidate', 'grammar', 'aux', 'content'])
def test_patch_does_not_weaken_original_rejection_rules(tmp_path, damage):
    folder = tmp_path/'bad'; masks, contents, pid, gid, sid = certificate(folder, word('((0)1(0010100))'))
    name = 'content' if damage == 'content' else 'plan'
    with sqlite3.connect(folder/(name+'.sqlite')) as db:
        if damage == 'cut':
            db.execute("UPDATE plans SET cut=1 WHERE kind='split'")
        elif damage == 'candidate':
            db.execute("UPDATE plans SET candidate='[4,4]' WHERE kind='hit'")
        elif damage == 'grammar':
            db.execute('UPDATE grammar SET cores=cores+1')
        elif damage == 'aux':
            db.execute('UPDATE aux SET bits=bits+1')
        else:
            db.execute('UPDATE scores SET matched=matched+1')
    r, keys, frozen = reader(folder, name)
    try:
        with pytest.raises(ValueError):
            r.auxiliaries(); check = old.Check(r, frozen, keys); check.grammars()
            (check.score(sid) if damage == 'content' else check.plan(pid))
    finally:
        r.close()
def test_patch_cli_three_stages_identity_resume_and_immutable_inputs(tmp_path, monkeypatch):
    import hsi_v2_b_recursive_core_fringe as producer
    import hsi_v2_b_recursive_core_fringe_verify_patch1 as cli
    from tests import test_recursive_core_fringe as fixtures
    from v2.predictive_growth import fixed_policy_io as census_io
    from v2.predictive_growth.runtime import atomic, read, sha

    source, compatible = fixtures.fake_inputs(tmp_path)
    monkeypatch.setattr(census_io, 'SOURCE_SHA', sha(source/'manifest.json'))
    monkeypatch.setattr(census_io, 'REVIEW_SHA', sha(source.with_name(source.name+'_review.json')))
    monkeypatch.setattr(census_io, 'LEVELS', (2, 4))
    monkeypatch.setattr(producer, 'EXPECTED', (2, 2)); monkeypatch.setattr(producer, 'ROOT_CONTROLS', 1)
    monkeypatch.setattr(producer, 'COMPAT_SHA', sha(compatible/'manifest.json'))
    monkeypatch.setattr(producer, 'COMPAT_REVIEW_SHA', sha(compatible.with_name(compatible.name+'_review.json')))
    fixture = tmp_path/'fixture.json'; atomic(fixture, dict(code=producer.code()))
    monkeypatch.setattr(producer, 'fixture_check', lambda *a: fixture.read_bytes())
    prep, run = tmp_path/'prepare', tmp_path/'analyse'
    assert producer.main(['--stage', 'prepare', '--run-dir', str(prep), '--source-run', str(source),
        '--compatibility-run', str(compatible), '--fixtures-manifest', str(fixture),
        '--fixtures-manifest-sha256', sha(fixture), '--execute']) == 0
    assert producer.main(['--stage', 'analyse', '--run-dir', str(run), '--prepared-run', str(prep),
        '--prepared-manifest-sha256', sha(prep/'manifest.json'), '--execute']) == 0
    def snapshot(folder):
        return {str(p.relative_to(folder)): sha(p) for p in folder.rglob('*') if p.is_file()}
    originals = [snapshot(p) for p in (prep, run, source)]
    # An old stopped review is not adopted or touched by the new verifier.
    old = run.with_name(run.name+'_verification'); old.mkdir(); atomic(old/'keep.json', dict(old=True))
    before_old = snapshot(old)
    call = ['--run-dir', str(run), '--manifest-sha256', sha(run/'manifest.json'), '--execute']
    real = cli.original.Check.plan
    def interrupted(self, i):
        if self.r.work.execute("SELECT COUNT(*) FROM checked WHERE kind='plan'").fetchone()[0]:
            raise RuntimeError('test interruption')
        return real(self, i)
    monkeypatch.setattr(cli.original.Check, 'plan', interrupted)
    with pytest.raises(RuntimeError, match='test interruption'):
        cli.main(call)
    review = run.with_name(run.name+'_verification_patch1')
    assert read(review/'runtime/progress.json')['status'] == 'stopped'
    monkeypatch.setattr(cli.original.Check, 'plan', real)
    assert cli.main(call) == 0
    assert cli.main(call) == 0
    report = read(run.with_name(run.name+'_review_patch1.json'))
    assert report['status'] == 'verified' and report['classes'] == report['occurrences'] == 2
    assert report['producer_code'] == producer.code()
    assert set(report['verifier_code']) == set(producer.CODE) | set(cli.NEW_CODE)
    assert not report['original_verification_cache_reused']
    assert read(review/'runtime/progress.json')['status'] == 'completed'
    assert [snapshot(p) for p in (prep, run, source)] == originals
    assert snapshot(old) == before_old
    # A changed verifier cannot inherit committed successful proof flags.
    original_identity = (review/'identity.json').read_bytes()
    value = read(review/'identity.json'); value['verifier_code']['changed'] = 'different'
    atomic(review/'identity.json', value)
    with pytest.raises(ValueError, match='execution identity differs'):
        cli.main(call)
    atomic(review/'identity.json', original_identity)
    atomic(run/'summary.json', dict(tampered=True))
    with pytest.raises(ValueError, match='artifact identity'):
        cli.main(call)


def test_patch_cli_dry_run_and_missing_hash(tmp_path, monkeypatch):
    import hsi_v2_b_recursive_core_fringe_verify_patch1 as cli
    monkeypatch.setattr(cli, 'code', lambda: pytest.fail('dry run opened code'))
    assert cli.main(['--run-dir', str(tmp_path/'none')]) == 0
    with pytest.raises(ValueError, match='manifest-sha256'):
        cli.main(['--run-dir', str(tmp_path/'none'), '--execute'])
    assert not any(tmp_path.iterdir())

