import itertools
import json
import random
import sqlite3

import pytest

from v2.predictive_growth import fixed_policy as fixed
from v2.predictive_growth import fixed_policy_oracle as model_oracle
from v2.predictive_growth import fixed_policy_bank as old_bank
from v2.predictive_growth import recursive_core_fringe as core
from v2.predictive_growth import recursive_core_fringe_bank as bank
from v2.predictive_growth import recursive_core_fringe_codec as codec
from v2.predictive_growth import recursive_core_fringe_oracle as oracle
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_disk import Store
from v2.predictive_growth.runtime import read, sha
from v2.predictive_growth.runtime import atomic
from v2.predictive_growth import fixed_policy_io as census_io
from v2.predictive_growth import recursive_core_fringe_io as outputs
import hsi_v2_b_recursive_core_fringe as cli


@pytest.mark.parametrize('index', range(47))
def test_literal_stack_core_content_and_codec(tmp_path, index):
    name, text = bank.cases()[index]
    result = bank.one(tmp_path/name, text, skew=bool(index % 2))
    assert result['independently_verified']
    assert result['matched']+result['mismatched'] == result['core_count']
    if name.startswith('ideal-'):
        assert result['core_count'] == 1 and result['core_bits'] == result['bits']
    if name == 'wrong-bits':
        assert result['mismatched'] == 1 and result['witness']['offset_char'] == 1
    if name == 'heterotypic':
        assert len(result['type_counts']) == 2


@pytest.mark.parametrize('power', [16, 33])
def test_exponential_occurrences_remain_compressed(tmp_path, power):
    result = bank.one(tmp_path/'repeat', '((0)(0010100))', repeats=power)
    assert result['core_count'] == 2*(2**power)
    assert result['chars'] == len('((0)(0010100))')*(2**power)
    with sqlite3.connect(tmp_path/'repeat/plan.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM plans').fetchone()[0] < 1000
        assert db.execute('SELECT COUNT(*) FROM grammar').fetchone()[0] < 1000


@pytest.mark.parametrize('seed', range(8))
def test_virtual_views_all_substrings_and_boundaries(tmp_path, seed):
    rng = random.Random(seed); text = ''.join(rng.choice('01()') for _ in range(51))
    g = word(text, bool(seed % 2)); store = Store(tmp_path/'s.sqlite', g)
    roots = old_bank.forest(store, g.root); mask = [store.term(i)[7] for i in roots]
    store.db.commit(); store.close(); original = sha(tmp_path/'s.sqlite')
    s = core.Source(tmp_path/'s.sqlite', tmp_path/'work.sqlite')
    try:
        s.shapes()
        for _ in range(60):
            a, b = sorted(rng.sample(range(len(text)+1), 2))
            parts = s.sub(mask, a, b)
            assert ''.join(s.at(parts, j) for j in range(b-a)) == text[a:b].translate(str.maketrans('01', '**'))
            content = s.sub(roots, a, b)
            assert ''.join(s.at(content, j) for j in range(b-a)) == text[a:b]
            expected = [0]
            for c in text[a:b]:
                expected.append(expected[-1]+(c == '(')-(c == ')'))
            for depth in range(min(expected)-1, max(expected)+2):
                positions = [j for j, d in enumerate(expected) if d == depth]
                assert s.find(parts, 0, b-a, depth) == (positions[0] if positions else None)
                assert s.find(parts, 0, b-a, depth, True) == (positions[-1] if positions else None)
        s.work.commit()
    finally:
        s.close()
    assert sha(tmp_path/'s.sqlite') == original


@pytest.mark.parametrize('damage', ['cut', 'child', 'candidate', 'summary', 'score', 'aux'])
def test_independent_proof_checker_rejects_corruption(tmp_path, damage):
    folder = tmp_path/'case'; bank.one(folder, '((0)1(0010100))')
    target = folder/'analysis.sqlite' if damage == 'score' else folder/'plan.sqlite'
    with sqlite3.connect(target) as db:
        if damage == 'cut':
            db.execute("UPDATE plans SET cut=1 WHERE kind='split'")
        elif damage == 'child':
            db.execute("UPDATE plans SET children='[]' WHERE kind='miss'")
        elif damage == 'candidate':
            db.execute("UPDATE plans SET candidate='[4,4]' WHERE kind='hit'")
        elif damage == 'summary':
            db.execute('UPDATE grammar SET cores=cores+1')
        elif damage == 'score':
            db.execute('UPDATE scores SET matched=matched+1')
        else:
            db.execute('UPDATE aux SET bits=bits+1')
    g, candidates, frozen = model_oracle.reference(4)
    ref = oracle.Reader(folder/'source.sqlite', target, folder/'tamper.sqlite', g)
    try:
        with pytest.raises((ValueError, IndexError, KeyError)):
            ref.auxiliaries(); check = oracle.Check(ref, frozen, candidates); check.grammars()
            table = 'scores' if damage == 'score' else 'plans'
            for row in ref.certificate.execute('SELECT id FROM '+table):
                (check.score if damage == 'score' else check.plan)(row[0])
    finally:
        ref.close()


def test_mask_plan_and_costs_ignore_bit_values_and_concat_bracketing(tmp_path):
    a = '((0)1(0010100))'
    b = a.translate(str.maketrans('01', '10'))
    bank.one(tmp_path/'left', a, skew=False)
    bank.one(tmp_path/'right', b, skew=True, relabel=True)
    results = [read(tmp_path/name/'result.json') for name in ('left', 'right')]
    for field in ('core_count', 'type_counts', 'core_bits', 'costs'):
        assert results[0][field] == results[1][field]
    assert results[0]['matched'] > results[1]['matched']


def test_prefix_free_activity_is_word_not_label_count():
    words = old_bank.literal(2, (2, 2))
    for a, b in itertools.combinations(words.values(), 2):
        assert not a.startswith(b) and not b.startswith(a)
        assert '('+a+b+')' != '('+b+a+')'
    a, b = words[0, 0], words[1, 1]
    assert len({''.join(p) for p in itertools.permutations((a, a, b))}) == 3
    assert len({''.join(p) for p in itertools.permutations((a, a, a))}) == 1


def test_dynamic_aux_namespace_invalidates_missing_bridge_keys(tmp_path):
    g = word('('*8+'0'+')'*8); store = Store(tmp_path/'source.sqlite', g)
    roots = old_bank.forest(store, g.root); store.db.commit(); store.close()
    s = core.Source(tmp_path/'source.sqlite', tmp_path/'work.sqlite')
    try:
        s.shapes()
        # A missing virtual level need not remain missing after a range proof.
        old = s.lookup(2, 4, -1, -1)
        added = s.intern(2, 4)
        s.fresh()
        assert s.lookup(2, 4, -1, -1) == added
        assert old is None or old == added
    finally:
        s.close()


def fake_inputs(folder):
    """Closed two-class corpus, with real dictionary and separately bound model."""
    source, compatible = folder/'source', folder/'compatible'
    source.mkdir(); compatible.mkdir()
    texts = ['(0)', '((0)1(0010100))']
    g = word(''.join(texts)); store = Store(source/'shared.sqlite', g)
    rows, entries, pos, bit = [], [], 0, 0
    for index, text in enumerate(texts):
        parts = []
        at = pos
        for k in reversed(range(len(text).bit_length())):
            if len(text) & (1 << k):
                proof, t = store.build(g.root, at, k); at += 1 << k
                parts.append(dict(level=k, proof=proof, content_root=t, mask_root=store.term(t)[7]))
        bits = text.count('0')+text.count('1')
        rows.append(dict(module=index, start_char=pos, stop_char=pos+len(text), start_bit=bit,
                         stop_bit=bit+bits, ones=text.count('1'), components=parts))
        entries.append(dict(chars=len(text), mask_roots=[p['mask_root'] for p in parts], modules=[index],
            contents=[dict(roots=[p['content_root'] for p in parts], count=1, representative_module=index)]))
        pos += len(text); bit += bits
    store.db.commit(); store.close()
    atomic(source/'band-2/classes.json', entries)
    atomic(source/'band-2/modules.csv', census_io.csv_bytes([
        dict(r, components=json.dumps(r['components'])) for r in rows]))
    atomic(source/'band-4/classes.json', [])
    atomic(source/'band-4/modules.csv', census_io.csv_bytes([
        dict(r, components=json.dumps(r['components'])) for r in rows]).splitlines(keepends=True)[0])
    names = ['shared.sqlite', *(f'band-{k}/{n}' for k in (2, 4) for n in ('classes.json', 'modules.csv'))]
    atomic(source/'manifest.json', dict(artifacts={n: sha(source/n) for n in names}))
    atomic(source.with_name(source.name+'_review.json'), dict(status='verified'))
    mg, roots, frozen = fixed.model()
    atomic(compatible/'model.json', dict(frozen=frozen, nodes=mg.nodes,
        roots=[dict(n=n, j=j, node=i) for (n, j), i in roots.items()]))
    atomic(compatible/'classes.json', [dict(key=f'b2-c{i:04d}', n=0, j=0,
        state='model-compatible-identical-word' if i == 0 else 'outside-model-mask') for i in range(2)])
    atomic(compatible/'manifest.json', dict(artifacts={n: sha(compatible/n) for n in ('model.json', 'classes.json')}))
    atomic(compatible.with_name(compatible.name+'_review.json'),
           dict(status='verified', manifest_sha256=sha(compatible/'manifest.json')))
    return source, compatible


def test_source_cli_three_stages_resume_and_independent_complete_readout(tmp_path, monkeypatch):
    source, compatible = fake_inputs(tmp_path)
    monkeypatch.setattr(census_io, 'SOURCE_SHA', sha(source/'manifest.json'))
    monkeypatch.setattr(census_io, 'REVIEW_SHA', sha(source.with_name(source.name+'_review.json')))
    monkeypatch.setattr(census_io, 'LEVELS', (2, 4))
    monkeypatch.setattr(cli, 'EXPECTED', (2, 2)); monkeypatch.setattr(cli, 'ROOT_CONTROLS', 1)
    monkeypatch.setattr(cli, 'COMPAT_SHA', sha(compatible/'manifest.json'))
    monkeypatch.setattr(cli, 'COMPAT_REVIEW_SHA', sha(compatible.with_name(compatible.name+'_review.json')))
    f = tmp_path/'fixture.json'; atomic(f, dict(code=cli.code()))
    monkeypatch.setattr(cli, 'fixture_check', lambda *a: f.read_bytes())
    before_source = sha(source/'shared.sqlite')
    prep, run = tmp_path/'prepare', tmp_path/'analyse'
    call = ['--stage', 'prepare', '--run-dir', str(prep), '--source-run', str(source),
            '--compatibility-run', str(compatible), '--fixtures-manifest', str(f),
            '--fixtures-manifest-sha256', sha(f), '--execute']
    prepare_call = list(call)
    real = core.Decompose.plan
    def interrupted(self, roots):
        if self.s.work.execute('SELECT COUNT(*) FROM plans').fetchone()[0]:
            raise RuntimeError('test interruption')
        return real(self, roots)
    monkeypatch.setattr(core.Decompose, 'plan', interrupted)
    with pytest.raises(RuntimeError, match='test interruption'):
        cli.main(call)
    first = sha(prep/'mask/b2-c0000/result.json')
    monkeypatch.setattr(core.Decompose, 'plan', real)
    assert cli.main(call) == 0
    assert sha(prep/'mask/b2-c0000/result.json') == first
    h = sha(prep/'manifest.json'); assert cli.main(call) == 0 and sha(prep/'manifest.json') == h
    frozen = {str(p.relative_to(prep)): sha(p) for p in prep.rglob('*') if p.is_file() and 'runtime' not in p.parts}
    call = ['--stage', 'analyse', '--run-dir', str(run), '--prepared-run', str(prep),
            '--prepared-manifest-sha256', h, '--execute']
    assert cli.main(call) == 0
    assert read(run/'summary.json')['occurrences'] == 2
    rows = read(run/'classes.json'); assert rows[1]['activity_eligible']
    assert read(run/'runtime/progress.json')['status'] == 'completed'
    manifest = sha(run/'manifest.json')
    previous = {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()}
    verify = ['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', manifest, '--execute']
    assert cli.main(verify) == 0
    assert cli.main(verify) == 0
    assert read(run.with_name(run.name+'_review.json'))['status'] == 'verified'
    assert {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()} == previous
    assert {str(p.relative_to(prep)): sha(p) for p in prep.rglob('*') if p.is_file() and 'runtime' not in p.parts} == frozen
    assert sha(source/'shared.sqlite') == before_source
    missing = prep/'inputs/band-2/modules.csv'; original = missing.read_bytes(); missing.unlink()
    with pytest.raises(FileNotFoundError):
        cli.main(prepare_call)
    assert not missing.exists(), 'A frozen stage must not silently reconstruct a missing artifact'
    atomic(missing, original)
    atomic(run/'summary.json', dict(incorrect=True))
    with pytest.raises(ValueError, match='artifact identity'):
        cli.main(verify)


def test_source_cli_permission_arguments_and_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'code', lambda: pytest.fail('read code during dry run'))
    assert cli.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'none')]) == 0
    assert not any(tmp_path.iterdir())
    with pytest.raises(ValueError, match='manifest-sha256'):
        cli.main(['--stage', 'verify', '--run-dir', str(tmp_path/'none'), '--execute'])
    with pytest.raises(ValueError, match='prepared-run'):
        cli.main(['--stage', 'analyse', '--run-dir', str(tmp_path/'none'), '--execute'])
    with pytest.raises(ValueError, match='fixtures-manifest'):
        cli.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'none'), '--execute'])
    assert not any(tmp_path.iterdir())


def test_source_readout_rejects_missing_classes_and_wrong_denominators():
    with pytest.raises(ValueError, match='class domain'):
        outputs.readout([dict(key='a')], [], {}, {}, ())
    node = dict(chars=10, bits=6, core_chars=6, core_bits=4, cores=2, types={'0,0': 2})
    d = outputs.answer(outputs.descriptor(node, 1, 1), 1, (2, 0, 'null'))
    r = dict(class_key='a', ell=2, start_char=0, stop_char=10, start_bit=0, stop_bit=7)
    with pytest.raises(ValueError, match='character/bit domain'):
        outputs.readout([dict(key='a', ell=2)], [r], dict(a=d), {'2': {}}, (2,))


@pytest.mark.parametrize('mode', outputs.MODES)
@pytest.mark.parametrize('damage', ['cost', 'symbol'])
def test_independent_codec_rejects_cost_and_symbol_corruption(tmp_path, mode, damage):
    folder = tmp_path/'case'; result = bank.one(folder, '((0)(0010100))')
    with sqlite3.connect(folder/'plan.sqlite') as db:
        roots = json.loads(db.execute('SELECT roots FROM plans ORDER BY id DESC LIMIT 1').fetchone()[0])
        if damage == 'cost':
            db.execute("UPDATE codec SET bits=bits+1 WHERE name=? AND id=0", ('bank/'+mode,))
        else:
            row = db.execute("SELECT id,value FROM codec WHERE name=? AND kind='run' LIMIT 1", ('bank/'+mode,)).fetchone()
            value = json.loads(row[1]); value[0] = '(' if value[0] == '*' else '*'
            db.execute('UPDATE codec SET value=? WHERE name=? AND id=?', (json.dumps(value), 'bank/'+mode, row[0]))
    g, candidates, _ = model_oracle.reference(4)
    ref = oracle.Reader(folder/'source.sqlite', folder/'plan.sqlite', folder/'corrupt.sqlite', g)
    ref.codec_candidates = candidates
    try:
        with pytest.raises(ValueError):
            oracle.verify_codec(ref, mode, 'bank', [dict(key='x', masks=roots)], result['costs'][mode], result['library_payload_bits'], 0)
    finally:
        ref.close()


@pytest.mark.parametrize('key', [(16, 16), (17, 17), (17, 16), (21, 20)])
def test_full_library_tail_policy_boundary_is_not_small_bank_assumption(tmp_path, key):
    g, candidates, frozen = fixed.model()
    text = old_bank.expand(g, candidates[key])
    w = word(text); store = Store(tmp_path/'source.sqlite', w)
    contents = old_bank.forest(store, w.root); masks = [store.term(i)[7] for i in contents]
    store.db.commit(); store.close()
    s = core.Source(tmp_path/'source.sqlite', tmp_path/'plan.sqlite')
    try:
        s.shapes(); planner = core.Decompose(s, g, candidates, frozen)
        pid, gid = planner.plan(masks)
        assert planner.grammar.node(gid)['types'] == {','.join(map(str, key)): 1}
        s.work.commit()
    finally:
        s.close()
    og, oc, of = model_oracle.reference()
    ref = oracle.Reader(tmp_path/'source.sqlite', tmp_path/'plan.sqlite', tmp_path/'review.sqlite', og)
    try:
        ref.auxiliaries(); check = oracle.Check(ref, of, oc); check.grammars()
        roots, answer = check.plan(pid)
        assert ref.same(roots, masks) and answer == gid
        assert ref.difference(contents, oc[key], False) is None
    finally:
        ref.close()
