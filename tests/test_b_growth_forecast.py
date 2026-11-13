import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from v2.growth_forecast import model, oracle, scan, spec, synthetic, execution
from v2.predictive_growth.runtime import atomic, digest, read, sha


def test_all_packed_symbols_and_padding_widths():
    for value in range(256):
        for valid in range(1, 5):
            data = bytes([value])
            actual = scan.decode(np.frombuffer(data, dtype=np.uint8), valid, scan.BITS, scan.SIZES)
            assert actual.tobytes() == oracle.project(data, valid)
            assert np.array_equal(actual, scan.decode.py_func(
                np.frombuffer(data, dtype=np.uint8), valid, scan.BITS, scan.SIZES))


@pytest.mark.parametrize('length', [1, 2, 3, 4, 257, 4099])
def test_decoder_matches_independent_random_projection(length):
    rng = np.random.default_rng(length)
    codes = rng.integers(0, 4, length, dtype=np.uint8)
    raw = synthetic.pack(codes)
    result = scan.decode(np.frombuffer(raw, dtype=np.uint8), length, scan.BITS, scan.SIZES)
    assert result.tobytes() == oracle.project(raw, length)


@pytest.mark.parametrize('k', spec.SCALES)
def test_coarse_partitions_are_exactly_nested(k):
    fine = spec.partition(19, 686779035011, 4096)
    assert fine[::4096//k] == spec.partition(19, 686779035011, k)


@pytest.mark.parametrize('name', spec.MODELS)
def test_piecewise_model_against_rational_oracle_at_four_horizons(name):
    n, z = 127, np.linspace(.1, .9, 16)
    for _ in range(4):
        total = 4*n+9
        curve, _ = model.compose(n, total, z, name, dict(a=.1, b=.8))
        assert curve[0][0] == 0 and curve[0][-1] == total
        for a, b in spec.domains(n, total).values():
            queries = spec.partition(a, b, 16)
            np.testing.assert_allclose(model.integrate(curve, queries),
                                       oracle.integrals(curve, queries), rtol=0, atol=spec.NUMERIC_ATOL)
        z = model.integrate(curve, spec.partition(0, total, 16))
        n = total


def test_huge_coordinates_preserve_local_literals_and_mass():
    n, total = spec.N[23], spec.N[24]
    z = np.linspace(.1, .9, 4096)
    curve, _ = model.compose(n, total, z, 'global', dict(a=0., b=1.))
    np.testing.assert_array_equal(model.integrate(curve, [n, n+1]), [0.])
    np.testing.assert_array_equal(model.integrate(curve, [2*n+1, 2*n+2, 2*n+3]), [0., 1.])
    rho = np.average(z, weights=np.diff(spec.partition(0, n, 4096)))
    assert abs(model.integrate(curve, [0, total])[0]-(rho*(total-3)+1)/total) < 2e-13


def test_exact_affine_fit_degenerate_and_clipping():
    x = np.linspace(.1, .9, 256)
    fit = model.fit(x, .1+.8*x, np.ones(256))
    assert fit['a'] == pytest.approx(.1, abs=1e-14)
    assert fit['b'] == pytest.approx(.8, abs=1e-14)
    assert not fit['degenerate']
    degenerate = model.fit(np.full(256, .5), x, np.ones(256))
    assert degenerate['b'] == 0 and degenerate['degenerate']
    fit = model.fit(x*.1, x, np.ones(256))
    assert fit['b'] == 2 and fit['coefficient_clipped']
    curve, frac = model.compose(256, 800, x, 'scale2', dict(a=-1., b=3.))
    assert frac > 0
    assert min(curve[1]) >= 0 and max(curve[2]) <= 1


def test_copy_and_affine_composers_against_literal_bit_words():
    word = bytes([0, 0, 1, 0, 1, 1, 1, 0]*2)
    z, n = np.frombuffer(word, dtype=np.uint8).astype(float), len(word)
    prefix = oracle.expanded_copy(word)
    tail = (bytes([0])+word+bytes([0, 1]))*2
    curve, _ = model.compose(n, len(prefix+tail), z, 'copy', dict(a=0., b=1.))
    np.testing.assert_array_equal(model.integrate(curve, list(range(len(prefix+tail)+1))),
                                  np.frombuffer(prefix+tail, dtype=np.uint8))
    for name, expected in [('scale0', word), ('scale2', bytes(1-b for b in word))]:
        curve, _ = model.compose(n, len(prefix+word), z, name, dict(a=1., b=-1.))
        np.testing.assert_array_equal(model.integrate(curve, list(range(len(prefix+word)+1))),
                                      np.frombuffer(prefix+expected, dtype=np.uint8))


def test_clipped_drift_is_integrated_not_sampled_at_midpoint():
    z = np.array([0., 0., 1., 1.])
    curve, _ = model.compose(100, 603, z, 'drift', dict(a=0., b=1.))
    queries = [203, 250, 400, 603]
    np.testing.assert_allclose(model.integrate(curve, queries), oracle.integrals(curve, queries),
                               atol=1e-14, rtol=0)


def test_constant_and_ramp_do_not_win_by_activity_normalization():
    z = np.full(16, .5)
    assert not model.metrics(z, z, np.ones(16)*100)['active']
    ramp = np.linspace(0, 1, 16)
    result = model.metrics(ramp, np.full(16, .5), np.ones(16)*100)
    assert not result['informative']
    assert result['error'] == result['activity']


def test_l1_activity_uses_weighted_median():
    y = np.array([0.]*15+[1.])
    result = model.metrics(y, np.zeros(16), np.ones(16)*100)
    assert result['activity'] == 1/16


def test_regional_order_changes_predictions_but_global_count_does_not():
    a = np.array([.1, .2, .8, .9])
    b = a[::-1]
    curves = [model.compose(400, 1203, v, 'scale0', dict(a=0., b=1.))[0] for v in (a, b)]
    x, y = [model.integrate(c, [803, 903, 1003, 1103, 1203]) for c in curves]
    assert x.mean() == pytest.approx(y.mean())
    assert max(abs(x-y)) > .5


def test_forecast_has_no_teacher_forcing_interface():
    source = {'16': np.linspace(.1, .9, 16).tolist()}
    lengths = [903, 2712, 8139, 24420]
    first = model.forecast(300, source, lengths, dict(a=.1, b=.8))
    heldout_actual = np.zeros((4, 16))
    heldout_actual[:] = 1  # Not an input to the predictor, intentionally.
    assert first == model.forecast(300, source, lengths, dict(a=.1, b=.8))
    row = next(r for r in first if r['model'] == 'scale2' and r['horizon'] == 2)
    other, _ = model.compose(lengths[0], lengths[1], heldout_actual[0], 'scale2', dict(a=.1, b=.8))
    assert row['profiles']['T'] != model.integrate(other, spec.partition(2*lengths[0]+3, lengths[1], 16)).tolist()


def test_integer_copy_bounds_exhaustive_small_words():
    words = [bytes(w) for w in itertools.product((0, 1), repeat=6)]
    for word in words:
        counts = [sum(word[:3]), sum(word[3:])]
        compatible = [w for w in words if [sum(w[:3]), sum(w[3:])] == counts]
        for a, b in [(0, 2), (1, 5), (6, 8), (7, 12), (12, 15), (6, 15)]:
            expected = [sum(oracle.expanded_copy(w)[a:b]) for w in compatible]
            assert model.copy_bounds(6, counts, a, b) == (min(expected), max(expected))
    with pytest.raises(ValueError):
        model.copy_bounds(6, [1, 2], 0, 15)


@pytest.mark.parametrize('chunk', [1, 3, 4096])
def test_streaming_profiles_hashes_and_checkpoint(tmp_path, chunk):
    word = bytes([0, 1])*4096
    job = synthetic.synthetic_job(tmp_path, 19, word, None, chunk)
    result = scan.scan(job)
    assert result['content_sha256']['full'] == __import__('hashlib').sha256(word).hexdigest().upper()
    assert result['profiles']['full']['counts'] == [1]*4096
    assert scan.scan(job) == result
    atomic(Path(job['folder'])/'result.json', {'tampered': True})
    with pytest.raises(ValueError, match='checkpoint'):
        scan.scan(job)


def test_copy_certificate_and_wrong_literal(tmp_path):
    word = bytes([0, 1])*4096
    a = scan.scan(synthetic.synthetic_job(tmp_path, 19, word, None))
    child = oracle.expanded_copy(word)+word
    b = scan.scan(synthetic.synthetic_job(tmp_path, 20, child, len(word)))
    assert scan.certify(a, b)['historical_lineage'] == 'unresolved-not-claimed'
    b['literals'][str(len(word))] = 1
    with pytest.raises(ValueError, match='recipe'):
        scan.certify(a, b)


def test_reader_rejects_identity_and_length_errors(tmp_path):
    job = synthetic.synthetic_job(tmp_path, 19, bytes([0, 1])*4096, None)
    job['spec']['expected_sha256'] = '0'*64
    with pytest.raises(ValueError, match='SHA-256'):
        scan.scan(job)
    job['spec']['expected_sha256'] = None
    job['spec']['observable'] += 1
    job['spec']['supports']['full'] = (0, job['spec']['observable'])
    with pytest.raises(ValueError, match='length'):
        scan.scan(job)


@pytest.mark.parametrize('malformation', ['padding', 'trailing', 'short'])
def test_reader_rejects_packed_malformations(tmp_path, malformation):
    word = bytes([0, 1])*4096
    job = synthetic.synthetic_job(tmp_path, 19, word, None)
    path = Path(job['path'])
    packed = gzip.decompress(path.read_bytes())
    if malformation == 'padding':
        packed = packed[:-1]+bytes([packed[-1] | 1])
    elif malformation == 'trailing':
        packed += b'\0'
    else:
        packed = packed[:-1]
    atomic(path, gzip.compress(packed, mtime=0))
    job['spec']['compressed'] = path.stat().st_size
    job['spec']['expected_sha256'] = None
    with pytest.raises(ValueError):
        scan.scan(job)


def test_resume_rejects_source_stat_change(tmp_path):
    job = synthetic.synthetic_job(tmp_path, 19, bytes([0, 1])*4096, None)
    scan.scan(job)
    Path(job['path']).touch()
    with pytest.raises(ValueError, match='stat'):
        scan.scan(job)


def test_telemetry_read_error_is_not_a_scientific_failure(tmp_path, monkeypatch, capsys):
    monitor = execution.Monitor(tmp_path, 0, 1)
    def denied(*args):
        raise PermissionError('synthetic transient sharing violation')
    monkeypatch.setattr(execution, 'read', denied)
    monitor.show('scan', 0, 1, [dict(folder=str(tmp_path), spec=dict(depth=19))], True)
    assert 'temporarily unavailable' in capsys.readouterr().out


def test_monitor_stops_at_budget(tmp_path):
    monitor = execution.Monitor(tmp_path, 0, 1, seconds=-1)
    with pytest.raises(RuntimeError, match='ceiling'):
        monitor.sample()


def test_parallel_scan_and_resume(tmp_path):
    jobs = [synthetic.synthetic_job(tmp_path, depth, bytes([0, 1])*4096, None)
            for depth in (19, 20)]
    monitor = execution.Monitor(tmp_path, 0, 2)
    first = execution.schedule(jobs, monitor, 'synthetic scan')
    second = execution.schedule(jobs, monitor, 'synthetic resume')
    assert first == second
    assert read(tmp_path/'progress.json')['completed'] == 2


def test_one_and_four_workers_give_same_scientific_payload(tmp_path):
    groups = []
    for workers in (1, 4):
        folder = tmp_path/f'workers-{workers}'
        jobs = [synthetic.synthetic_job(folder, depth, bytes([0, 1])*4096, None)
                for depth in (19, 20, 21, 22)]
        results = execution.schedule(jobs, execution.Monitor(folder, 0, workers), 'synthetic workers')
        groups.append({d: (r['profiles'], r['content_sha256'], r['compressed_sha256'])
                       for d, r in results.items()})
    assert groups[0] == groups[1]


def test_invalid_domains_and_queries_stop():
    with pytest.raises(ValueError):
        spec.domains(100, 200)
    with pytest.raises(ValueError):
        spec.partition(0, 16, 32)
    with pytest.raises(ValueError):
        model.integrate(([0, 10], [.5], [.5]), [-1, 3])
    with pytest.raises(ValueError):
        model.compose(100, 400, [float('nan')]*16, 'scale0', {})
    with pytest.raises(ValueError, match='budget'):
        model.forecast(100, {'16': [.5]*8}, [400], dict(a=0., b=1.))


def test_estimated_resource_overrun_stops_only_after_useful_measurement(tmp_path):
    monitor = execution.Monitor(tmp_path, 0, 1, seconds=500)
    atomic(tmp_path/'progress.json', dict(phase='scan', packed_bytes=16*2**20,
           packed_total=1000*2**20, seconds=60, rate_packed_bytes=2**20))
    with pytest.raises(RuntimeError, match='ETA'):
        monitor.show('scan', 0, 1, [dict(folder=str(tmp_path), spec=dict(depth=19))], True)


def test_powershell_resume_quotes_paths_and_apostrophes():
    assert execution.powershell_command(['C:/Program Files/python.exe', "D:/Iban's run"]) == (
        "& 'C:/Program Files/python.exe' 'D:/Iban''s run'")
