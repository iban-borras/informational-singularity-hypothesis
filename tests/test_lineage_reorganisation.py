import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from v2.predictive_growth import lineage_reorganisation as core
from v2.predictive_growth import lineage_reorganisation_bench as bench
from v2.predictive_growth import lineage_reorganisation_verify as oracle
from v2.predictive_growth.runtime import atomic, digest, read, sha


@pytest.mark.parametrize('k', (1, 2, 3, 4))
def test_compiled_packed_counts_equal_literal_suffix(k):
    a = np.random.Generator(np.random.PCG64(29)).integers(0, 72, 311, dtype=np.uint8)
    segments = np.arange(len(a), dtype=np.int64)//19
    segments[12:15] = -1
    actual = core.counts(a, k, segments)
    counts, pos = oracle.literal_words(a.tolist(), k, segments.tolist())
    oracle.check_counts(actual, counts, pos)
    assert core._word_keys.signatures


def test_uint32_largest_word_is_exact():
    t = core.counts([71]*9, 4)
    assert t['keys'].dtype == np.uint32
    assert t['keys'].tolist() == [72**5-1]
    assert t['counts'].tolist() == [5]


@pytest.mark.parametrize('a', ([72], [-1], [1.5], [[0, 1]]))
def test_invalid_symbols_stop(a):
    with pytest.raises(ValueError):
        core.counts(a, 3)


def test_empty_and_segment_gaps_never_create_words():
    assert not len(core.counts([], 4)['keys'])
    assert not len(core.counts([0, 1, 2], 2, [0, -1, 0])['keys'])
    with pytest.raises(ValueError):
        core.counts([0, 1], 2, [0])


def test_residual_batch_is_bounded_and_zero_mass_is_not_imputed():
    source = core.counts([0, 1]*30, 2)
    base = core.counts([0, 1]*30, 1)
    empty = core.counts([], 2)
    result = core.cartography([source, source, empty, empty], [base]*4)
    assert result['rows'] and result['available_weight'] == 0
    assert all(r['interaction'] is None for r in result['rows'])
    with pytest.raises(ValueError):
        core.rows(source, list(range(257)))


def test_copy_matching_needs_coordinates_rank_and_value():
    s = np.asarray([[0, 4, 0, 2, 1, 0], [4, 8, 2, 4, 1, 1]])
    t = s.copy()
    a = np.column_stack(([1, 1], s[:, :4]))
    assert core.match_preimages(s, t, a).tolist() == [0, 1]
    t[1, 5] = 0
    assert core.match_preimages(s, t, a).tolist() == [0, -1]


def test_partition_keeps_unknown_separate_from_certified_other():
    a = np.asarray([[1, 0, 1, 0, 1], [2, 0, 1, 0, 1], [0, -1, -1, -1, -1], [0, -1, -1, -1, -1]])
    result = core.partition([0, 1, 0, 1], a, [0, 0, -1, -1], 1)
    assert result['counts'] == [0, 1, 0, 2]
    assert core.partition([0, 1, 0, 1], a, [0, 0, -1, -1], 1,
                          certified_other=[False, False, True, True])['counts'] == [0, 1, 1, 1]


def test_unknown_edges_are_barriers_not_reconnections():
    assert core.edges([[0, -1, 1, 2]]).tolist() == [[1, 2]]
    assert not core.edge_ledger([[0, -1, 1, 2]], [[1, 2]])['inherited_certificate']


def test_compiled_kernel_indices_and_descriptor_types_are_checked():
    with pytest.raises(ValueError):
        core.order_score(np.zeros((1, 4), np.int16), np.zeros((1, 4), np.int16), [[0, 3]], None)
    with pytest.raises(ValueError):
        core.edges([[0, -2, 1]])
    with pytest.raises(ValueError):
        core.descriptors([dict(low=[1.5])], 'low')


def test_seed_and_transform_certificate_are_real_inputs():
    first, second = bench.input_case('active_order', 1), bench.input_case('active_order', 2)
    assert first['sequences'][0] != second['sequences'][0]
    transformed = bench.input_case('certified_other', 1)
    assert transformed['other_certificate']['output_raw'] == transformed['source_raw'].translate(str.maketrans('01', '10'))


def test_compensated_changes_are_not_a_certificate():
    case = bench.analytic_controls()['balanced']
    assert case['observed'] == 0
    assert abs(sum(case['reference'])) < 1e-12
    assert len(set(case['reference'])) > 1
    assert case['ledger']['n_edges_changed_known'] == 3
    assert case['status'] == 'zero-net-contrast-unresolved'
    assert core.classify_change(.2, [.2, .2]) == 'zero-net-contrast-unresolved'
    with pytest.raises(AssertionError):
        core.classify_change(.2, [.2], certificate=True)


def test_coupled_maps_exhaust_small_orbits_and_preserve_copy_multiplicity():
    maps = list(core.permutation_maps([[0, 1, 2], [3]], 1))
    assert len(maps) == 6 and len({tuple(m) for m in maps}) == 6
    for p in maps:
        assert p[3] == 3
        assert core.remap([[0, 1, 2], [0, 1, 2]], p)[0] == core.remap([[0, 1, 2], [0, 1, 2]], p)[1]
    with pytest.raises(ValueError):
        list(core.permutation_maps([[0, 0]], 1))


@pytest.mark.parametrize('kind', bench.KINDS)
def test_each_capability_case_has_full_independent_replay(tmp_path, kind):
    folder = tmp_path/kind
    result = bench.run_case(folder, bench.input_case(kind, 1), replicas=7)
    assert result['passed'], result['checks']
    review = oracle.verify_case(folder)
    assert review['order_rows'] == 16
    assert review['reference_pairs'] == 112


def test_full_127_reference_path_replayed(tmp_path):
    result = bench.run_case(tmp_path/'full', bench.input_case('active_order', 2))
    assert result['passed']
    assert oracle.verify_case(tmp_path/'full')['reference_pairs'] == 16*127


def test_resource_profile_independent_replay(tmp_path):
    result = bench.run_profile(tmp_path, 8192, 1)
    assert result['passed']
    assert oracle.verify_profile(tmp_path) == dict(tokens=8192, orders=4)


def test_npz_count_comparison_loads_each_array_once(tmp_path, monkeypatch):
    a = np.arange(96, dtype=np.uint8) % 72
    counter, positions = oracle.literal_words(a.tolist(), 4, [0]*len(a))
    data = core.counts(a, 4)
    path = tmp_path/'counts.npz'
    np.savez(path, **{name: data[name] for name in ('keys', 'counts', 'positions')})
    with np.load(path, allow_pickle=False) as saved:
        calls, original = Counter(), type(saved).__getitem__

        def getitem(self, name):
            calls[name] += 1
            return original(self, name)

        monkeypatch.setattr(type(saved), '__getitem__', getitem)
        oracle.check_counts(saved, counter, positions)
    assert calls == Counter(keys=1, counts=1, positions=1)


@pytest.mark.parametrize('field', ('keys', 'counts', 'positions'))
def test_cached_count_comparison_still_detects_tamper(field):
    a = np.arange(30, dtype=np.uint8)
    data = core.counts(a, 4)
    counter, positions = oracle.literal_words(a.tolist(), 4, [0]*len(a))
    data[field][0] += 1
    with pytest.raises(ValueError, match='Literal'):
        oracle.check_counts(data, counter, positions)


def test_verification_patch_accepts_only_named_predecessor():
    import copy
    import hsi_v2_b_lineage_reorganisation as runner
    current = runner.identity()
    assert runner.verification_identity(current)['current_identity_sha256'] == digest(current)
    old = copy.deepcopy(current)
    old['code'].update(runner.VERIFY_PATCH1_PREDECESSOR)
    receipt = runner.verification_identity(old)
    assert receipt['source_identity_sha256'] == digest(old)
    assert receipt['verifier_code'] == current['code']
    for field in ('v2/predictive_growth/lineage_reorganisation.py',
                  'v2/predictive_growth/lineage_reorganisation_bench.py',
                  'v2/predictive_growth/lineage_reorganisation_verify.py'):
        changed = copy.deepcopy(old)
        changed['code'][field] = '0'*64
        with pytest.raises(ValueError, match='identity'):
            runner.verification_identity(changed)
    for field in ('replicas', 'active_seconds_ceiling', 'alphabet'):
        changed = copy.deepcopy(old)
        changed[field] += 1
        with pytest.raises(ValueError, match='identity'):
            runner.verification_identity(changed)


def test_oracle_detects_manipulated_probability_output(tmp_path):
    bench.run_case(tmp_path, bench.input_case('literal_copy', 1), replicas=7)
    result = read(tmp_path/'result.json')
    result['order_rows'][0]['observed'][0]['C'] += .1
    atomic(tmp_path/'result.json', result)
    with pytest.raises(ValueError, match='numeric mismatch'):
        oracle.verify_case(tmp_path)


def test_checkpoint_resume_preserves_bytes_and_stops_on_tamper(tmp_path):
    task = dict(folder=str(tmp_path), identity='test-identity', key='profile-test', kind='profile', n=4096, seed=1, seconds=60)
    bench.worker(task)
    before = sha(tmp_path/'checkpoint.json')
    bench.worker(task)
    assert sha(tmp_path/'checkpoint.json') == before
    atomic(tmp_path/'result.json', {'modified': True})
    with pytest.raises(ValueError, match='member differs'):
        bench.worker(task)


def test_interrupted_temporary_is_preserved_outside_case(tmp_path):
    folder = tmp_path/'run'/'cases'/'profile-test'
    folder.mkdir(parents=True)
    atomic(folder/'incomplete.partial', b'old interrupted bytes')
    task = dict(folder=str(folder), identity='test-identity', key='profile-test', kind='profile', n=4096, seed=1, seconds=60)
    bench.worker(task)
    receipt = read(folder/'restart_receipt.json')
    preserved = tmp_path/'run'/receipt['preserved_temporaries'][0]
    assert preserved.read_bytes() == b'old interrupted bytes'
    assert not (folder/'incomplete.partial').exists()
    assert bench.checkpoint(folder, task['identity'], task['key'])['passed']


def test_verifier_imports_no_executor_or_scientific_helper():
    tree = ast.parse(Path(oracle.__file__).read_text())
    imports = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any('predictive_growth' in n or 'lineage_reorganisation' in n for n in imports)


def test_runner_dry_run_and_hsi_gate(tmp_path, capsys):
    import hsi_v2_b_lineage_reorganisation as runner
    assert runner.main(['--stage', 'synthetic', '--run-dir', str(tmp_path/'new')]) == 0
    output = capsys.readouterr().out
    assert 'No files written' in output and '& "' in output
    assert not (tmp_path/'new').exists()
    with pytest.raises(SystemExit):
        runner.main(['--stage', 'prepare', '--run-dir', str(tmp_path), '--execute'])
    value = runner.identity()
    assert value['synthetic_only'] and len(value['tasks']) == 54
