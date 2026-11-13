import importlib.util

import pytest

import hsi_v2_b_ordered_composition_source as cli
from v2.predictive_growth import ordered_composition as core
from v2.predictive_growth import ordered_composition_production as prod
from v2.predictive_growth import ordered_composition_source as source
from v2.predictive_growth.runtime import atomic, canonical, check_manifest, digest, read, sha


@pytest.fixture(scope='module')
def predecessor():
    path = cli.REPO.parent/'docs/patches/b5_memory_20261007/pre_patch/ordered_composition_production.py'
    assert sha(path) == cli.MEMORY_PATCH_FROM['v2/predictive_growth/ordered_composition_production.py']
    spec = importlib.util.spec_from_file_location('v2.predictive_growth._b5_memory_predecessor', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('geometry', [(300, 71, 3), (73, 31, 5), (1000, 500, 2)])
def test_chunk_workspace_is_byte_equivalent_to_predecessor(predecessor, geometry):
    texts = ['((01)(111))0'*80, ')00((01)1'*60, '('*65+'01'+')'*65, '()'*200]
    for text in texts:
        a, b = core.Trace(), core.Trace()
        ra, rb = a.from_text(text), b.from_text(text)
        other = b.prune(rb, 1)
        before = source.encode_trace(b, [rb, other])
        nodes, interned = tuple(b.nodes), dict(b.interned)
        for cuts in ([], [1], list(range(2, len(text), 7))):
            old = predecessor.hybrid_rows(a, ra, cuts, geometry)
            new = prod.hybrid_rows(b, rb, cuts, geometry)
            assert canonical(new) == canonical(old)
            assert tuple(b.nodes) == nodes
            assert b.interned == interned
            assert not b.slices and not b.pruned
            assert source.encode_trace(b, [rb, other]) == before


def test_chunk_scratch_does_not_grow_with_completed_chunks(predecessor):
    text = '((01)(111))0'*250
    cuts, geometry = list(range(3, len(text), 13)), (300, 71, 3)
    old, new = core.Trace(), core.Trace()
    a, b = old.from_text(text), new.from_text(text)
    baseline = len(new.nodes)
    old.node_limit = new.node_limit = baseline+256
    with pytest.raises(RuntimeError, match='Trace node ceiling'):
        predecessor.hybrid_rows(old, a, cuts, geometry)
    peaks = []
    result = prod.hybrid_rows(new, b, cuts, geometry, lambda: peaks.append(len(new.nodes)))
    assert len(result['chunks']) == 50
    assert len(new.nodes) == baseline
    assert max(peaks) < new.node_limit


def test_chunk_workspace_releases_scratch_on_exception():
    t = core.Trace()
    root = t.from_text('((01)(111))0'*15)
    nodes, interned = tuple(t.nodes), dict(t.interned)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        with prod.chunk_workspace(t):
            t.prune(t.sub(root, 1, t.nodes[root].summary.chars-1), 1)
            raise RuntimeError('synthetic interruption')
    assert tuple(t.nodes) == nodes
    assert t.interned == interned
    assert not t.slices and not t.pruned


def resume_fixture(tmp_path, monkeypatch):
    run = tmp_path/'run'
    run.mkdir()
    old = dict(code=cli.MEMORY_PATCH_FROM | {'unchanged.py': 'same'}, geometry=[30, 18, 2],
               aggregate_rss_bytes=cli.RSS_LIMIT)
    new = old | {'code': {k: 'patched-'+k for k in cli.MEMORY_PATCH_FROM} | {'unchanged.py': 'same'}}
    spec = tmp_path/'patch.json'
    atomic(spec, dict(from_code=cli.MEMORY_PATCH_FROM, to_code={k: new['code'][k] for k in cli.MEMORY_PATCH_FROM}))
    monkeypatch.setattr(cli, 'MEMORY_PATCH', spec)
    atomic(run/'identity.json', old)
    atomic(run/'progress.json', dict(status='stopped', reason='synthetic resource stop'))
    return run, old, new


def test_resume_requires_explicit_patch_and_preserves_old_identity(tmp_path, monkeypatch):
    run, old, new = resume_fixture(tmp_path, monkeypatch)
    original = (run/'identity.json').read_bytes()
    with pytest.raises(ValueError, match='code/configuration changed'):
        cli.bind_execution(run, new)
    assert cli.bind_execution(run, new, True) == old
    record = read(run/'memory_patch_20261007.json')
    assert record['predecessor_identity_sha256'] == digest(old)
    assert record['execution_identity'] == new
    assert record['previous_progress']['status'] == 'stopped'
    assert (run/'identity.json').read_bytes() == original
    assert cli.bind_execution(run, new) == old
    with pytest.raises(ValueError, match='existing predecessor'):
        cli.bind_execution(tmp_path/'new-run', new, True)


def test_resume_rejects_changes_to_science_limits_or_other_code(tmp_path, monkeypatch):
    run, old, new = resume_fixture(tmp_path, monkeypatch)
    for changed in (new | {'geometry': [31, 18, 2]},
                    new | {'aggregate_rss_bytes': 2*cli.RSS_LIMIT},
                    new | {'code': new['code'] | {'unchanged.py': 'changed'}}):
        with pytest.raises(ValueError, match='beyond the two'):
            cli.bind_execution(run, changed, True)
    changed = new | {'code': new['code'] | {next(iter(cli.MEMORY_PATCH_FROM)): 'unrecorded'}}
    with pytest.raises(ValueError, match='tested identity'):
        cli.bind_execution(run, changed, True)
    atomic(run/'manifest.json', {})
    with pytest.raises(ValueError, match='already completed'):
        cli.bind_execution(run, new, True)
    assert read(run/'identity.json') == old


def test_resume_rejects_changed_patch_record(tmp_path, monkeypatch):
    run, old, new = resume_fixture(tmp_path, monkeypatch)
    cli.bind_execution(run, new, True)
    path = run/'memory_patch_20261007.json'
    record = read(path)
    atomic(path, record | {'predecessor_identity_sha256': 'wrong'})
    with pytest.raises(ValueError, match='execution identity changed'):
        cli.bind_execution(run, new)


def test_patch_resumes_miniature_interrupted_run_without_rewriting_checkpoints(tmp_path, monkeypatch, predecessor):
    from tests.test_ordered_composition_source import tiny_binding
    monkeypatch.setattr(cli, 'BINDING', tiny_binding(tmp_path))
    monkeypatch.setattr(prod, 'ELL', (8,))
    monkeypatch.setattr(prod, 'PHASES', (0,))
    monkeypatch.setattr(source, 'HORIZONS', (1,))
    current = cli.identity()
    old = current | {'code': current['code'] | cli.MEMORY_PATCH_FROM}
    patched_hybrid = prod.hybrid_rows
    monkeypatch.setattr(cli, 'identity', lambda: old)
    monkeypatch.setattr(prod, 'hybrid_rows', predecessor.hybrid_rows)
    stop = True
    def schedule(function, tasks, workers, clock, phase):
        results = []
        for task in tasks:
            if stop and task['kind'] == 'hybrid' and task['depth'] == 24:
                raise RuntimeError('synthetic resource stop')
            results.append(function(task))
        return results
    monkeypatch.setattr(cli, 'schedule', schedule)
    run = tmp_path/'run'
    run.mkdir()
    with pytest.raises(RuntimeError, match='synthetic resource stop'):
        cli.execute(run, 1, 'run')
    preserved = {p.relative_to(run).as_posix(): sha(p)
                 for p in run.rglob('*') if p.is_file() and
                 (p.parts[-3] in ('rows', 'hybrid') or p.name in ('identity.json', 'preparation.json'))}
    spec = tmp_path/'patch.json'
    atomic(spec, dict(from_code=cli.MEMORY_PATCH_FROM,
                     to_code={k: current['code'][k] for k in cli.MEMORY_PATCH_FROM}))
    monkeypatch.setattr(cli, 'MEMORY_PATCH', spec)
    monkeypatch.setattr(cli, 'identity', lambda: current)
    monkeypatch.setattr(prod, 'hybrid_rows', patched_hybrid)
    stop = False
    monkeypatch.setattr(cli, 'schedule', schedule)
    cli.execute(run, 1, 'run', True)
    for name, expected in preserved.items():
        assert sha(run/name) == expected
    manifest = check_manifest(run)
    assert manifest['identity_sha256'] == digest(old)
    assert manifest['execution_identity_sha256'] == digest(current)
    before = sha(run/'manifest.json')
    cli.execute(run, 1, 'run', True)
    assert sha(run/'manifest.json') == before
