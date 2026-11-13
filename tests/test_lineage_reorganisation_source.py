"""New source bridge only; the completed original bank is not regenerated."""
import ast
from pathlib import Path

import numpy as np
import pytest

from v2.predictive_growth import lineage_reorganisation_source as source
from v2.predictive_growth import lineage_reorganisation_source_verify as oracle
from v2.predictive_growth.runtime import atomic, read, sha


def models(folder):
    return {f'{v}-{m}-{b}': read(folder/f'{v}-{m}-{b}.json')
            for v in ('low', 'high') for m in source.MODELS for b in source.BUDGETS}


@pytest.mark.parametrize('kind', source.FIXTURES)
def test_bridge_fixture_has_complete_independent_replay(tmp_path, kind):
    source.fixture(tmp_path, kind)
    s, t, a, meta, cell = source.synthetic_inputs(kind)
    checked = oracle.verify_analysis(tmp_path, tmp_path, s, t, a, meta, cell, models(tmp_path))
    assert checked['verified'] and checked['order_rows'] == 16
    result = read(tmp_path/'result.json')
    assert all(len(d['weights']) == 3 for d in result['drift'].values())
    assert all(sum(result['partition_counts'][f'{v}-{k}']) == max(0, len(t[v])-k)
               for v in range(2) for k in (1, 2, 3, 4))
    if kind == 'immobile':
        assert all(r['channels']['C']['immobile'] for r in result['order_rows'])
    if kind == 'empty-target':
        assert all(r['channels']['C']['status'] == 'missing' for r in result['order_rows'])
    if kind == 'heterogeneous-availability':
        assert any(d['class_censored_images'] > 0 for d in result['order_ledgers'].values())
    if kind == 'partial-crossing':
        with np.load(tmp_path/'frozen.npz') as f:
            assert np.any(f['piece0-assignment'] < 0)


def test_complete_registry_and_scale_pairs():
    assert len(source.PAIRS) == 13
    assert len(source.cells()) == 208
    assert len({source.cell_key(c) for c in source.cells()}) == 208
    assert (24, 36) in source.PAIRS and (34, 36) in source.PAIRS


def test_family_weights_do_not_double_count_identical_view_origins():
    s, _, _, meta, cell = source.synthetic_inputs('native-copy')
    _, f = source.prepare_arrays(s, meta, cell)
    for k in (1, 2, 3, 4):
        w = f[f'weights-{k}']
        assert np.all(w[:, 1] <= w[:, 0])
        assert np.allclose(w[:, 1]*2, w[:, 0])
        assert np.all(w[:, 2] >= w[:, 0])


def test_class_censoring_does_not_regroup_by_target_values():
    good = np.asarray([[True, False, True], [True, True, True]])
    groups = [[0, 1], [2]]
    result, count = source.censor_classes(good, groups)
    assert groups == [[0, 1], [2]] and count == 2
    assert result.tolist() == [[False, False, True], [True, True, True]]


@pytest.mark.parametrize('width', (1 << 22, 1 << 26, 1 << 30, 1 << 32))
def test_piece_lengths_above_int32_range_are_exact(monkeypatch, width):
    arange = np.arange
    def windows_arange(*args, **kwargs):
        kwargs.setdefault('dtype', np.int32)
        return arange(*args, **kwargs)
    monkeypatch.setattr(source.np, 'arange', windows_arange)
    nbits = (1 << 31)+13
    events = np.empty((0, 9), np.int64)
    actual = source.geometry(events, width, nbits)['lengths']
    expected = oracle.descriptions(events, [], width, nbits)['lengths']
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.dtype('int64') and sum(map(int, actual)) == nbits
    assert np.all((actual > 0) & (actual <= width))


def test_large_coordinate_partial_piece_stays_in_its_frozen_class(tmp_path):
    width, nbits = 1 << 30, (1 << 31)+13
    events = np.zeros((12, 9), np.int64)
    for i in range(12):
        bit = (i//4)*width+i % 4
        events[i, :6] = [bit+2*i, bit+2*i+3, bit, bit+1, 1, i % 2]
    events[1:, 7] = events[1:, 0]-events[:-1, 1]
    events[1:, 8] = events[1:, 2]-events[:-1, 3]
    sources = [events.copy(), events.copy()]
    meta = [dict(source_bits=nbits, source_chars=nbits+24)]*2
    cell = dict(horizon=16, phase_quarters=0, ownership='left', low=26, high=28)
    frozen, arrays = source.prepare_arrays(sources, meta, cell)
    assert frozen['groups'] == [[0, 1], [2]]
    assert frozen['replicas'] == 2
    assert arrays['piece0-lengths'].tolist() == [width, width, 13]
    assert np.all(arrays['maps'][:, 2] == 2)
    atomic(tmp_path/'frozen.json', frozen)
    source.save_arrays(tmp_path/'frozen.npz', arrays)
    oracle.verify_prepare(tmp_path, sources, meta, cell)
    frozen['groups'] = [[0, 1, 2]]
    atomic(tmp_path/'frozen.json', frozen)
    with pytest.raises(ValueError, match='groups'):
        oracle.verify_prepare(tmp_path, sources, meta, cell)


def test_known_copy_rank_value_mismatch_is_an_integrity_failure():
    s, t, a, _, cell = source.synthetic_inputs('native-copy')
    t[0][0, 5] ^= 1
    with pytest.raises(ValueError, match='rank/value'):
        source.copy_matches(s[0], t[0], a[0])
    with pytest.raises(ValueError, match='rank/value'):
        oracle.matches_for(s[0], t[0], a[0])


def test_filtered_words_never_join_across_an_omitted_event():
    table = source.select_table(np.asarray([0, 1, 2, 3, 4], np.uint8), 1,
                                np.asarray([True, True, False, True, True]))
    assert table['positions'].tolist() == [1, 4]
    assert table['keys'].tolist() == [1, 3*72+4]


@pytest.mark.parametrize('field', ('contexts-2', 'weights-2', 'piece0-heads', 'maps'))
def test_independent_prepare_detects_frozen_array_tamper(tmp_path, field):
    s, _, _, meta, cell = source.synthetic_inputs('native-copy')
    frozen, arrays = source.prepare_arrays(s, meta, cell)
    atomic(tmp_path/'frozen.json', frozen)
    arrays[field].flat[0] += 1
    source.save_arrays(tmp_path/'frozen.npz', arrays)
    with pytest.raises(ValueError, match='Independent'):
        oracle.verify_prepare(tmp_path, s, meta, cell)


def test_independent_analysis_detects_score_tamper(tmp_path):
    source.fixture(tmp_path, 'native-copy')
    s, t, a, meta, cell = source.synthetic_inputs('native-copy')
    result = read(tmp_path/'result.json')
    result['order_rows'][0]['channels']['C']['double_contrast'] += .1
    atomic(tmp_path/'result.json', result)
    with pytest.raises(ValueError):
        oracle.verify_analysis(tmp_path, tmp_path, s, t, a, meta, cell, models(tmp_path))


def test_new_verifier_imports_only_independent_oracle():
    tree = ast.parse(Path(oracle.__file__).read_text())
    imported = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any('lineage_reorganisation_source' in name for name in imported)
    assert 'lineage_reorganisation' not in imported


def test_dry_run_and_real_stage_gates(tmp_path, capsys):
    import hsi_v2_b_lineage_reorganisation_source as runner
    assert runner.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'new')]) == 0
    assert '& "' in capsys.readouterr().out and not (tmp_path/'new').exists()
    with pytest.raises(ValueError, match='fixtures'):
        runner.main(['--stage', 'prepare', '--run-dir', str(tmp_path/'new'), '--execute'])
    assert not (tmp_path/'new').exists()


def test_checkpoint_is_immutable_and_tamper_stops(tmp_path):
    atomic(tmp_path/'data.json', dict(example=1))
    source.seal(tmp_path, 'identity', 'fixtures', 'key', dict(order_rows=0))
    before = sha(tmp_path/'checkpoint.json')
    assert source.checkpoint(tmp_path, 'identity', 'fixtures', 'key')['order_rows'] == 0
    assert sha(tmp_path/'checkpoint.json') == before
    atomic(tmp_path/'data.json', dict(example=2))
    with pytest.raises(ValueError, match='member'):
        source.checkpoint(tmp_path, 'identity', 'fixtures', 'key')


def test_overlap_is_not_forced_into_an_occurrence_bijection():
    a = np.asarray([[0, 8, 0, 6, 1, 0], [8, 14, 6, 10, 1, 1]], np.int64)
    b = np.asarray([[0, 10, 0, 8, 2, 0]], np.int64)
    matrix, stats = source.overlap(a, b)
    expected, other = oracle.overlaps(a, b)
    np.testing.assert_array_equal(matrix, expected)
    assert stats == other and stats['exact_occurrences'] == 0
    assert matrix.tolist() == [[0, 0, 6], [1, 0, 2]]
    assert stats['left_uncovered_bits'] == 2 and stats['right_uncovered_bits'] == 0


def test_physical_copy_translation_is_not_inferred_from_equal_tokens():
    s, t, a, meta, _ = source.synthetic_inputs('native-copy')
    t[0][len(s[0]):, 0:2] += 1
    with pytest.raises(ValueError, match='translation'):
        oracle.validate_copy_geometry(s, t, a, meta)


def test_new_oracle_checks_full_domain_before_replay():
    with pytest.raises(ValueError, match='domain'):
        oracle.domain(dict(stage='fixtures', tasks=[dict(key='native-copy', kind='native-copy')]))
    with pytest.raises(ValueError, match='domain'):
        oracle.domain(dict(stage='analyse', tasks=[dict(key=source.cell_key(c), cell=c) for c in source.cells()[:-1]]))


def test_target_piece_accounting_does_not_rescan_every_event_per_piece(monkeypatch):
    s, t, a, meta, cell = source.synthetic_inputs('native-copy')
    frozen, arrays = source.prepare_arrays(s, meta, cell)
    matches = source.copy_matches(s[0], t[0], a[0])
    def forbidden(*args, **kwargs):
        raise AssertionError('Per-piece full-array scan is forbidden')
    monkeypatch.setattr(source.np, 'flatnonzero', forbidden)
    occurrence, available = source.target_pieces(a[0], matches, arrays['piece0-assignment'],
                                                 frozen['pieces'], frozen['width_bits'])
    assert len(occurrence) and available.shape == (2, frozen['pieces'])


def test_paired_reference_union_is_built_once_not_repeatedly(monkeypatch):
    from v2.predictive_growth import finite_memory
    def forbidden(*args, **kwargs):
        raise AssertionError('Repeated growing-set union is forbidden')
    monkeypatch.setattr(source.np, 'union1d', forbidden)
    h = np.asarray([[0, -1, -1, -1], [1, -1, -1, -1]], np.int16)
    edges = np.asarray([[0, 1]], np.int64)
    state = finite_memory.base([0, 1]*10)
    scores = source.paired_scores(h, h, (edges, edges), np.asarray([[1, 0]], np.int64), state)
    assert scores.shape == (2, 2, 2, 8)


def test_paired_guards_sample_score_batches_not_each_reference():
    from v2.predictive_growth import finite_memory
    sequence = [0, 1]*10
    state = finite_memory.base(sequence)
    h = np.asarray([[0, -1, -1, -1], [1, -1, -1, -1]], np.int16)
    edges = np.asarray([[0, 1]], np.int64)
    maps = np.tile(np.asarray([[1, 0]], np.int64), (127, 1))
    calls = []
    actual = source.paired_scores(h, h, (edges, edges), maps, state, lambda: calls.append(1))
    assert len(calls) == 1
    calls.clear()
    expected = oracle.paired(h, h, (edges, edges), maps, oracle.predictor(state, sequence),
                             lambda: calls.append(1))
    assert len(calls) == 1
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_throttled_progress_does_not_enumerate_processes(tmp_path, monkeypatch):
    import hsi_v2_b_lineage_reorganisation_source as runner
    clock = runner.RunBudget(tmp_path, seconds=60)
    clock.last = 100.
    monkeypatch.setattr(runner.time, 'monotonic', lambda: 101.)
    calls = []
    monkeypatch.setattr(clock, 'sample', lambda: calls.append(1) or 0)
    clock.show('test', 0, 1, 1, 100.)
    assert not calls and not (tmp_path/'progress.json').exists()
    clock.show('test', 1, 1, 0, 100., force=True)
    assert len(calls) == 1 and (tmp_path/'progress.json').exists()
    monkeypatch.setattr(runner.time, 'monotonic', lambda: 116.)
    clock.show('test', 1, 1, 0, 100.)
    assert len(calls) == 2


def test_worker_fixture_checkpoint_and_independent_activity(tmp_path):
    task = dict(stage='fixtures', key='native-copy', kind='native-copy', folder=str(tmp_path),
                identity='test', seconds=60)
    source.worker(task)
    checkpoint = sha(tmp_path/'checkpoint.json')
    source.worker(task)
    assert sha(tmp_path/'checkpoint.json') == checkpoint
    checked = oracle.verify_cell(tmp_path, dict(stage='fixtures'), dict(kind='native-copy'))
    assert checked['activity_passed'] and checked['order_rows'] == 16


def test_interrupted_atomic_file_is_preserved_without_blocking_final_inventory(tmp_path):
    folder = tmp_path/'run'/'cells'/'native-copy'
    folder.mkdir(parents=True)
    atomic(folder/'old.partial', b'preserved interrupted bytes')
    source.worker(dict(stage='fixtures', key='native-copy', kind='native-copy', folder=str(folder),
                       identity='test', seconds=60))
    preserved = tmp_path/'run'/'interrupted'/'native-copy'/'old.partial.interrupted'
    assert preserved.read_bytes() == b'preserved interrupted bytes'
    assert not any(p.name.endswith('.partial') for p in (tmp_path/'run').rglob('*'))
    assert source.checkpoint(folder, 'test', 'fixtures', 'native-copy')['passed']
