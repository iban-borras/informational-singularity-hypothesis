import csv
import json
import random
import sqlite3

import pytest

import hsi_v2_b_fixed_policy_compatibility as cli
from v2.predictive_growth import fixed_policy as core
from v2.predictive_growth import fixed_policy_oracle as oracle
from v2.predictive_growth import fixed_policy_bank as bank
from v2.predictive_growth import fixed_policy_io as io
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_disk import Store
from v2.predictive_growth.runtime import atomic, digest, read, sha


@pytest.mark.parametrize('policy', [(2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 2, 1), (1, 1, 1, 1)])
def test_model_against_literal_and_whole_word_pruning(policy):
    g, roots, frozen = core.model(4, policy=policy)
    og, o_roots, of = oracle.reference(4, policy=policy)
    assert frozen == of
    for key, text in bank.literal(4, policy).items():
        assert bank.expand(g, roots[key]) == bank.expand(og, o_roots[key]) == text
        depth, height = 0, 0
        for c in text:
            depth += (c == '(')-(c == ')'); height = max(height, depth)
        q = len(text[:-1])-len(text[:-1].rstrip('01'))
        assert core.infer(height, q, frozen) == (key, None)


@pytest.mark.parametrize('threshold', [1, 4, 100, 100_000_000])
def test_policy_transition_and_full_library(threshold):
    g, roots, frozen = core.model(threshold=threshold)
    og, oroots, of = oracle.reference(threshold=threshold)
    assert of == frozen and len(roots) == 253
    assert frozen['leaf_lengths'] == [1+n*n+3*n+sum(frozen['policy'][:n]) for n in range(22)]
    for key in roots:
        assert g.summaries[roots[key]] == og.summaries[oroots[key]]
    n, j = 21, 3; q = 2*j+3+frozen['policy'][20]
    assert core.infer(n-j+1, q, frozen) == ((n, j), None)
    assert core.infer(23, 5, frozen)[0] is None


@pytest.mark.parametrize('index', range(49))
def test_complete_synthetic_partition_and_witnesses(tmp_path, index):
    name, text, frozen, state = bank.cases()[index]
    g, roots, _ = core.model(frozen['depth'], policy=frozen['policy'])
    result = bank.one(tmp_path/name, text, frozen, g, roots, skew=bool(index % 2))
    assert result['state'] == state
    saved = read(tmp_path/name/'result.json')
    for field, masked in [('mask_difference', True), ('content_difference', False)]:
        w = saved[field]
        if w and w['kind'] == 'symbol':
            actual = text.translate(str.maketrans('01', '**')) if masked else text
            model = bank.expand(g, roots[saved['n'], saved['j']])
            if masked:
                model = model.translate(str.maketrans('01', '**'))
            assert actual[w['offset_char']] == w['source_symbol'] != w['model_symbol'] == model[w['offset_char']]
            assert actual[:w['offset_char']] == model[:w['offset_char']]
    if name == 'cross-policy':
        assert saved['content_difference']['offset_char'] == 8
    if name == 'same-H-q-different-mask':
        assert saved['n'] == 2 and saved['j'] == 0


@pytest.mark.parametrize('seed', range(8))
def test_exact_forests_against_all_literal_slices(tmp_path, seed):
    rng = random.Random(seed)
    text = ''.join(rng.choice('01()') for _ in range(41))
    g = word(text, bool(seed % 2)); store = Store(tmp_path/'s.sqlite', g)
    roots = bank.forest(store, g.root); masks = [store.term(i)[7] for i in roots]
    store.db.commit(); store.close()
    before = sha(tmp_path/'s.sqlite')
    s = core.Source(tmp_path/'s.sqlite', tmp_path/'w.sqlite')
    try:
        s.shapes(); compare = core.Compare(s, g)
        assert compare.difference(roots, g.root, False) is None
        assert compare.difference(masks, g.root, True) is None
        for change in range(len(text)):
            new = text[:change]+('0' if text[change] != '0' else '1')+text[change+1:]
            other = word(new, bool(1-seed % 2))
            cmp = core.Compare(s, other)
            w = cmp.difference(roots, other.root, False)
            assert w['offset_char'] == change
        with pytest.raises(sqlite3.OperationalError):
            s.db.execute('DELETE FROM terms')
    finally:
        s.close()
    assert sha(tmp_path/'s.sqlite') == before


def test_virtual_uniform_children_and_large_coordinates(tmp_path):
    g = graph.Graph(); zero = g.add(graph.RUN, (2**33, 0)); g.root = zero
    store = Store(tmp_path/'s.sqlite', g)
    _, term = store.build(zero, 0, 33); store.db.commit(); store.close()
    s = core.Source(tmp_path/'s.sqlite', tmp_path/'w.sqlite')
    # Deliberately no stored level-32 uniform children.
    other = graph.Graph(); a = other.add(graph.RUN, (2**33-1, 0)); b = other.add(graph.RUN, (1, 1)); node = other.cat(a, b)
    try:
        cmp = core.Compare(s, other)
        assert cmp.difference([term], node, False) == dict(kind='symbol', offset_char=2**33-1,
                                                           source_symbol='0', model_symbol='1')
        masks = [s.term(term)[7]]
        assert cmp.difference(masks, node, True) is None
        ref = oracle.Oracle(tmp_path/'s.sqlite', tmp_path/'o.sqlite', other)
        try:
            assert ref.difference([term], node, False) == cmp.difference([term], node, False)
            assert ref.difference(masks, node, True) is None
        finally:
            ref.close()
    finally:
        s.close()


def test_metadata_resume_and_checkpoint_tamper(tmp_path):
    g = word('(001(010)1)'*7); store = Store(tmp_path/'s.sqlite', g)
    roots = bank.forest(store, g.root); store.db.commit(); store.close()
    s = core.Source(tmp_path/'s.sqlite', tmp_path/'w.sqlite'); s.shapes()
    expected = s.prefix([s.term(i)[7] for i in roots], g.summaries[g.root].chars)
    count = s.work.execute('SELECT COUNT(*) FROM shapes').fetchone()[0]; s.close()
    s = core.Source(tmp_path/'s.sqlite', tmp_path/'w.sqlite')
    assert s.shapes() == count
    assert s.prefix([s.term(i)[7] for i in roots], g.summaries[g.root].chars) == expected
    s.close()
    io.save(tmp_path/'class', dict(state='outside-model-index'), 'identity')
    assert io.committed(tmp_path/'class', 'identity') == dict(state='outside-model-index')
    with pytest.raises(ValueError, match='checkpoint'):
        io.committed(tmp_path/'class', 'other')
    atomic(tmp_path/'class/result.json', dict(state='unresolved'))
    with pytest.raises(ValueError, match='checkpoint'):
        io.committed(tmp_path/'class', 'identity')


def test_readout_repeated_classes_and_empty_bands():
    classes = [dict(key='a', ell=24), dict(key='b', ell=24)]
    rows = [dict(ell=24, module=i, class_key='a' if i < 3 else 'b', start_char=100*i,
                 stop_char=100*i+20, start_bit=80*i, stop_bit=80*i+16) for i in range(4)]
    base = dict(mask_difference=None, content_difference=None)
    answers = dict(a=dict(base, state='model-compatible-identical-word'),
                   b=dict(base, state='outside-model-mask'))
    summary, out = io.readout(classes, rows, answers, (24, 26))
    assert len(out) == 4 and summary['bands'][0]['states']['model-compatible-identical-word'] == dict(
        classes=1, occurrences=3, chars=60, observable_bits=48)
    assert summary['bands'][1]['occurrences'] == 0
    assert io.csv_bytes(out).count(b'\n') == 5
    with pytest.raises(ValueError, match='partition'):
        io.readout(classes, rows, dict(a=answers['a']))


def test_dry_run_has_no_filesystem_access(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'code', lambda: pytest.fail('opened inputs'))
    assert cli.main(['--stage', 'run', '--run-dir', str(tmp_path/'absent')]) == 0
    assert not (tmp_path/'absent').exists()


def test_fixture_bank_and_tamper(tmp_path):
    report = bank.run(tmp_path/'bank', cli.code())
    assert report['passed'] and len(report['cases']) == 49
    assert bank.run(tmp_path/'bank', cli.code()) == report
    manifest = tmp_path/'bank/manifest.json'
    cli.fixture_check(manifest, sha(manifest), lambda: None)
    atomic(tmp_path/'bank/report.json', dict(passed=False))
    with pytest.raises(ValueError, match='identity'):
        cli.fixture_check(manifest, sha(manifest), lambda: None)


def fake_census(folder):
    folder.mkdir(); (folder/'band-2').mkdir(); (folder/'band-4').mkdir()
    text = bank.literal(2, (2, 2))[2, 0]
    g = word(text*2); store = Store(folder/'shared.sqlite', g)
    parts = []
    pos = 0
    for k in range(len(text).bit_length()-1, -1, -1):
        if len(text) & 2**k:
            proof, term = store.build(g.root, pos, k)
            parts.append(dict(level=k, proof=proof, content_root=term, mask_root=store.term(term)[7])); pos += 2**k
    store.db.commit(); store.close()
    rows = [dict(module=i, start_char=i*len(text), stop_char=(i+1)*len(text), start_bit=i*text.count('0')+i*text.count('1'),
                 stop_bit=(i+1)*(text.count('0')+text.count('1')), ones=text.count('1'),
                 components=json.dumps(parts)) for i in range(2)]
    with (folder/'band-2/modules.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    atomic(folder/'band-2/classes.json', [dict(chars=len(text), mask_roots=[p['mask_root'] for p in parts],
        modules=[0, 1], contents=[dict(roots=[p['content_root'] for p in parts], count=2, representative_module=0)])])
    atomic(folder/'band-4/classes.json', [])
    (folder/'band-4/modules.csv').write_bytes((folder/'band-2/modules.csv').read_bytes().splitlines(keepends=True)[0])
    names = ['shared.sqlite', *(f'band-{k}/{n}' for k in (2, 4) for n in ('classes.json', 'modules.csv'))]
    atomic(folder/'manifest.json', dict(artifacts={n: sha(folder/n) for n in names}))
    atomic(folder.with_name(folder.name+'_review.json'), dict(status='verified'))


def test_complete_cli_resume_and_external_verifier(tmp_path, monkeypatch):
    source = tmp_path/'source'; fake_census(source)
    monkeypatch.setattr(io, 'LEVELS', (2, 4))
    monkeypatch.setattr(io, 'SOURCE_SHA', sha(source/'manifest.json'))
    monkeypatch.setattr(io, 'REVIEW_SHA', sha(source.with_name(source.name+'_review.json')))
    original = io.corpus
    monkeypatch.setattr(io, 'corpus', lambda folder: original(folder, (2, 4), (2, 1)))
    run = tmp_path/'run'
    fixture = tmp_path/'f.json'; atomic(fixture, dict(code=cli.code()))
    monkeypatch.setattr(cli, 'fixture_check', lambda *args: fixture.read_bytes())
    call = ['--stage', 'run', '--run-dir', str(run), '--source-run', str(source),
            '--fixtures-manifest', str(fixture), '--fixtures-manifest-sha256', sha(fixture), '--execute']
    real = core.content_result
    def interrupted(*args):
        raise RuntimeError('synthetic interruption')
    monkeypatch.setattr(core, 'content_result', interrupted)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        cli.main(call)
    assert (run/'mask_freeze.json').exists() and not (run/'manifest.json').exists()
    mask = sha(run/'mask/b2-c0000/result.json')
    monkeypatch.setattr(core, 'content_result', real)
    before_source = sha(source/'shared.sqlite')
    assert cli.main(call) == 0
    assert read(run/'runtime/progress.json')['status'] == 'completed'
    assert sha(run/'mask/b2-c0000/result.json') == mask
    before = {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()}
    h = sha(run/'manifest.json')
    verify = ['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', h, '--execute']
    assert cli.main(verify) == 0
    assert read(run.with_name(run.name+'_review.json'))['status'] == 'verified'
    assert {str(p.relative_to(run)): sha(p) for p in run.rglob('*') if p.is_file()} == before
    assert sha(source/'shared.sqlite') == before_source
    assert cli.main(call) == 0 and sha(run/'manifest.json') == h
    atomic(run/'summary.json', dict(incorrect=True))
    with pytest.raises(ValueError, match='artifact identity'):
        cli.main(verify)


def test_explicit_verification_binding_required(tmp_path):
    with pytest.raises(ValueError, match='manifest-sha256'):
        cli.main(['--stage', 'verify', '--run-dir', str(tmp_path), '--execute'])
    assert not any(tmp_path.iterdir())


def test_source_partition_omission_is_integrity_stop(tmp_path):
    source = tmp_path/'source'; fake_census(source)
    c = read(source/'band-2/classes.json'); c[0]['modules'] = [0]; c[0]['contents'][0]['count'] = 1
    atomic(source/'band-2/classes.json', c)
    with pytest.raises(ValueError, match='omitted'):
        io.corpus(source, (2, 4), (2, 1))
