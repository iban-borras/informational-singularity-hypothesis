from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import random
import sqlite3

import pytest

import hsi_v2_b_module_mobility_census_disk as cli
from v2.predictive_growth import module_mobility as old
from v2.predictive_growth import module_mobility_disk as core
from v2.predictive_growth import module_mobility_disk_oracle as oracle
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.runtime import atomic, digest, sha


def payload(text):
    g = graph.Graph()
    g.root = g.join(g.add(3, (1, int(c))) if c in '01' else g.add(1 if c == '(' else 2) for c in text)
    return g.encode(16 << 20)


def semantic(groups):
    return sorted((tuple(c['modules']), c['status'], c['bit_only'],
                   sorted(x['count'] for x in c['contents'])) for c in groups)


@pytest.mark.parametrize('seed', range(12))
def test_shared_all_scales_equal_original_and_independent_replay(tmp_path, seed):
    rng = random.Random(seed)
    data = payload(''.join(rng.choice('01()') for _ in range(93)))
    g = graph.decode(data, 16 << 20)
    store = core.Store(tmp_path/'shared.sqlite', g, cache=8)
    for k in range(6):
        rows, groups, summary = core.scale(store, k)
        _, old_rows, old_groups, old_summary = old.census(g, k)
        assert semantic(groups) == semantic(old_groups)
        assert summary == {key: old_summary[key] for key in summary}
        assert [(r['start_char'], r['stop_char'], r['ones']) for r in rows] == [
                (r['start_char'], r['stop_char'], r['ones']) for r in old_rows]
        folder = tmp_path/str(k); folder.mkdir()
        import csv
        with (folder/'modules.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, core.MODULE_COLUMNS); w.writeheader(); w.writerows(rows)
        atomic(folder/'classes.json', groups); atomic(folder/'summary.json', summary)
    store.close()
    replay = oracle.Replay(tmp_path/'shared.sqlite', oracle.Source(data), tmp_path/'review')
    try:
        for k in range(6):
            replay.scale(tmp_path/str(k), k)
        replay.proofs()
    finally:
        replay.close()


def parent(tmp_path, monkeypatch, data=None, levels=None):
    folder = tmp_path/'input'; folder.mkdir()
    data = data or payload('(00)(11)(00)(11)01')
    g = graph.decode(data, 16 << 20)
    atomic(folder/'B23.bin', data)
    atomic(folder/'B23.json', dict(summary=asdict(g.summaries[g.root]), snapshot_payload_reads=0,
        snapshot_payload_writes=0, independent_snapshot_payload_equality_claim=False))
    atomic(folder/'parent_manifest.json', dict(artifacts={'sources/'+n: sha(folder/n) for n in ('B23.bin', 'B23.json')}))
    monkeypatch.setattr(cli, 'B5_SHA', sha(folder/'parent_manifest.json'))
    monkeypatch.setattr(cli, 'LEVELS', levels or [1, 2, 3, 5])
    return folder


def launch(tmp_path, monkeypatch, data=None, levels=None):
    source = parent(tmp_path, monkeypatch, data, levels)
    run = tmp_path/'run'
    args = ['--stage', 'run', '--run-dir', str(run), '--source-inputs', str(source), '--workers', '4', '--execute']
    assert cli.main(args) == 0
    return run, args


def verify(run):
    return cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', sha(run/'manifest.json'), '--execute'])


def test_pipeline_final_manifest_immutable_and_verify_separate(tmp_path, monkeypatch):
    run, args = launch(tmp_path, monkeypatch)
    before = {n: sha(run/n) for n in cli.names()}
    manifest = sha(run/'manifest.json')
    assert not run.with_name('run_review.json').exists()
    assert cli.main(args) == 0 and verify(run) == 0 and verify(run) == 0
    assert {n: sha(run/n) for n in cli.names()} == before
    assert sha(run/'manifest.json') == manifest
    assert json.loads(run.with_name('run_review.json').read_text())['modules'] == 15


def test_module_transaction_resume_without_repeating_committed_modules(tmp_path, monkeypatch):
    source = parent(tmp_path, monkeypatch)
    run = tmp_path/'run'
    args = ['--stage', 'run', '--run-dir', str(run), '--source-inputs', str(source), '--execute']
    module = core.Store.module
    calls = []
    def stop(self, k, j):
        calls.append((k, j))
        if len(calls) == 3:
            self.build(self.g.root, j << k, k)
            raise RuntimeError('deliberate mid-module stop')
        return module(self, k, j)
    monkeypatch.setattr(core.Store, 'module', stop)
    with pytest.raises(RuntimeError, match='mid-module'):
        cli.main(args)
    assert not (run/'manifest.json').exists()
    with sqlite3.connect(run/'shared.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM modules').fetchone() == (2,)
    calls.clear()
    def resumed(self, k, j):
        calls.append((k, j)); return module(self, k, j)
    monkeypatch.setattr(core.Store, 'module', resumed)
    assert cli.main(args) == 0
    assert (1, 0) not in calls and (1, 1) not in calls
    assert verify(run) == 0


@pytest.mark.parametrize('damage', ['term-count', 'mask', 'proof-span', 'orphan', 'sql-module', 'csv-module', 'class', 'summary'])
def test_independent_oracle_rejects_corruption_even_if_outer_hashes_recomputed(tmp_path, monkeypatch, damage):
    run, _ = launch(tmp_path, monkeypatch)
    db = sqlite3.connect(run/'shared.sqlite')
    if damage == 'term-count':
        db.execute('UPDATE terms SET ones=ones+1 WHERE id=0')
    elif damage == 'mask':
        db.execute('UPDATE terms SET mask=id WHERE code=0')
    elif damage == 'proof-span':
        db.execute('UPDATE fragments SET lo=lo+999 WHERE id=0')
    elif damage == 'orphan':
        i = db.execute('SELECT MAX(id)+1 FROM terms').fetchone()[0]
        db.execute('INSERT INTO terms VALUES(?,60,0,-1,-1,?,?,?)', (i, 2**60, 0, i))
    elif damage == 'sql-module':
        db.execute('UPDATE modules SET ones=ones+1 WHERE level=1 AND module=0')
    elif damage == 'csv-module':
        p = run/'scale-1/modules.csv'; p.write_text(p.read_text().replace('0,0,2,', '0,1,2,', 1))
    elif damage == 'class':
        p = run/'scale-1/classes.json'; v = json.loads(p.read_text()); v[0]['status'] = 'wrong'; atomic(p, v)
    else:
        p = run/'scale-1/summary.json'; v = json.loads(p.read_text()); v['mobile_bits'] += 1; atomic(p, v)
    db.commit(); db.close()
    value = json.loads((run/'identity.json').read_text())
    for k in cli.LEVELS:
        p = run/('scale-'+str(k))
        atomic(p/'checkpoint.json', dict(identity_sha256=digest(value), artifacts={n: sha(p/n) for n in cli.SCALE_NAMES}))
    m = json.loads((run/'manifest.json').read_text()); m['artifacts'] = {n: sha(run/n) for n in cli.names()}
    atomic(run/'manifest.json', m)
    with pytest.raises((ValueError, IndexError, TypeError)):
        verify(run)


@pytest.mark.parametrize('kind', ['mixed', 'opaque', 'empty', 'huge'])
def test_unresolved_empty_and_large_coordinate_source(tmp_path, monkeypatch, kind):
    from v2.predictive_growth import operation_state as op
    g = graph.Graph()
    if kind == 'mixed':
        g.root = g.add(3, (64, 32))
    elif kind == 'opaque':
        g.root = g.add(4, op.summarize_text('(01)'))
    elif kind == 'huge':
        g.root = g.add(3, (2**40+17, 0))
    run, _ = launch(tmp_path, monkeypatch, g.encode(16 << 20), [32, 34, 36] if kind == 'huge' else [1, 2, 3])
    assert verify(run) == 0


def test_cross_scale_shared_fragments_and_bounded_caches(tmp_path):
    g = graph.decode(payload('(00)(11)'*64), 16 << 20)
    store = core.Store(tmp_path/'s.sqlite', g, cache=4)
    core.scale(store, 2)
    first = store.next_fragment
    core.scale(store, 3)
    assert store.hits and store.next_fragment < 2*first
    for f in (store.term, store.find, store.intern):
        assert f.cache_info().currsize <= 4
    store.close()


def test_dry_run_and_identity_change_are_not_waived(tmp_path, monkeypatch):
    assert cli.main(['--stage', 'run', '--run-dir', str(tmp_path)]) == 0
    run, args = launch(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, 'LEVELS', [1, 2])
    with pytest.raises(ValueError, match='identity'):
        cli.main(args)


def test_oracle_has_no_producer_imports():
    import ast
    tree = ast.parse(Path(oracle.__file__).read_text())
    allowed = {'collections', 'functools', 'module_mobility_oracle'}
    assert {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} <= allowed
