import math
import gzip
import hashlib
import sys

import pytest

from v2.predictive_growth.compact_lineage import (
    MAX_SEGMENTS, Stage, _reduce, advance, choose_windows, densities,
    deserialize, normalized_edges, serialize, source_stages,
)
from v2.predictive_growth.stage_transport import Profile
from v2.predictive_growth.fine_window_scan import count_windows
from hsi_v2_b_compact_lineage import scores
from hsi_v2_b_compact_lineage import main as runner_main


def word_stage(word):
    bits = bytes(int(b) for b in word)
    return Stage(len(bits), tuple((i, float(bit), 0) for i, bit in enumerate(bits)),
                 bits[:64], bits[-64:])


def expected_word(words, j):
    n = len(words) - 1
    return (words[min(j, n)] + '0'
            + ''.join(words[q] + '01' for q in range(j, n + 1))
            + '01' * (j + 1))


@pytest.mark.parametrize('model', ['M1', 'M2'])
def test_small_word_recurrence_and_motifs(model):
    words = ('010', '11', '0')
    previous = tuple(word_stage(w) for w in words)
    current = advance(model, previous)
    for j, row in enumerate(current):
        expected = expected_word(words, j)
        assert row.length == len(expected)
        assert densities(row, range(row.length + 1)) == [int(b) for b in expected]
        if model == 'M2':
            assert row.prefix == bytes(int(b) for b in expected[:64])
            assert row.suffix == bytes(int(b) for b in expected[-64:])


def test_merge_is_deterministic_and_conserves_integrated_mass():
    pieces = [(i, i + 1, float(i % 5) / 4, i % 3) for i in range(500)]
    once = _reduce(pieces)
    assert once == _reduce(pieces)
    assert len(once) == MAX_SEGMENTS
    stops = [start for start, _, _ in once[1:]] + [500]
    mass = sum((stop - start) * density
               for (start, density, _), stop in zip(once, stops))
    assert abs(mass - sum(p[2] for p in pieces)) < 1e-10


def test_roundtrip_and_budget():
    profiles = [Profile(256, tuple(float((i + j) % 2) for i in range(128)))
                for j in range(21)]
    motifs = [(bytes([0] * 64), bytes([1] * 64))] * 21
    base = source_stages(profiles, motifs)
    for model, value in [('M0', tuple(profiles)),
                         ('M1', source_stages(profiles)), ('M2', base)]:
        blob = serialize(model, 20, value, (1, 2, 3, 4))
        decoded_model, depth, decoded, alignment = deserialize(blob)
        assert (decoded_model, depth, alignment) == (model, 20, (1, 2, 3, 4))
        assert decoded == value
        assert len(blob) <= 65536
    with pytest.raises(ValueError, match='byte count'):
        deserialize(b'0' * 65537)


def test_window_selector_only_uses_fixed_arithmetic():
    windows = choose_windows(0, 6_000, 100, 6, 'synthetic-fixture')
    assert len(windows) == 6
    assert windows == choose_windows(0, 6_000, 100, 6, 'synthetic-fixture')
    assert all(j * 1000 <= a < b <= (j + 1) * 1000
               for j, (a, b) in enumerate(windows))
    with pytest.raises(ValueError, match='does not fit'):
        choose_windows(0, 10, 5, 3, 'synthetic-fixture')
    assert normalized_edges([10, 15, 20], 0, 100, 0, 200) == [20, 30, 40]
    with pytest.raises(ValueError, match='Collapsed'):
        normalized_edges([0, 1, 2], 0, 100, 0, 1)


def test_exact_edge_bits_represent_finer_source_data():
    stage = Stage(256, ((0, 0.5, 0),), bytes([1] * 64), bytes([0] * 64))
    out = advance('M2', (stage,))
    assert all(math.isfinite(d) and 0 <= d <= 1
               for row in out for _, d, _ in row.segments)
    assert out[0].prefix[:64] == stage.prefix


def test_v33_streaming_counts_only_fixed_synthetic_windows(tmp_path):
    symbols = [0, 2, 1, 3, 1, 0, 1, 2, 0, 1, 0, 3, 1, 1, 0, 0,
               1, 0, 2, 1, 1, 0, 1, 0, 3, 1, 0, 0, 1, 1, 0, 1]
    packed = bytes(sum(symbols[i + j] << (6 - 2 * j) for j in range(4))
                   for i in range(0, len(symbols), 4))
    path = tmp_path / 'synthetic.struct.gz'
    path.write_bytes(gzip.compress(packed, mtime=0))
    bits = [x for x in symbols if x < 2]
    spec = dict(structural=len(symbols), observable=len(bits),
                compressed=path.stat().st_size,
                expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest().upper())
    windows = ((1, 9), (14, 22))
    result = count_windows(path, spec, windows, cells=4, chunk_bytes=2)
    assert result['counts'] == [[sum(bits[a+i*2:a+(i+1)*2]) for i in range(4)]
                                for a, _ in windows]
    with pytest.raises(ValueError, match='identity'):
        count_windows(path, dict(spec, expected_sha256='0' * 64), windows,
                      cells=4, chunk_bytes=2)


def test_v33_padding_cannot_enter_fine_count(tmp_path):
    path = tmp_path / 'padded.struct.gz'
    path.write_bytes(gzip.compress(bytes([0b00010000]), mtime=0))
    spec = dict(structural=3, observable=3, compressed=path.stat().st_size,
                expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest().upper())
    result = count_windows(path, spec, ((0, 3),), cells=3, chunk_bytes=1)
    assert result['counts'] == [[0, 1, 0]]
    bad = tmp_path / 'nonzero-padding.struct.gz'
    bad.write_bytes(gzip.compress(bytes([0b00010001]), mtime=0))
    with pytest.raises(ValueError, match='padding'):
        count_windows(bad, dict(spec, compressed=bad.stat().st_size,
                                expected_sha256=hashlib.sha256(bad.read_bytes()).hexdigest().upper()),
                      ((0, 3),), cells=3, chunk_bytes=1)


def test_descriptive_hierarchy_and_incomplete_input_stop():
    width = 1 << 20
    counts = [0 if i % 2 else width for i in range(256)]
    truth = [value / width for value in counts]
    flat = [0.5] * 256
    predictions = dict(windows=[dict(window=j, start=j * 256 * width,
                                     stop=(j + 1) * 256 * width,
                                     predicted_densities=dict(M0=flat, M1=truth,
                                                              M2=truth, C4096=flat))
                                for j in range(6)])
    measurement = dict(counts=[counts] * 6)
    result = scores(predictions, measurement)
    assert result['m1_improvement'] is True
    assert result['m2_incremental_improvement'] is False
    assert result['m1_informative_windows'] == 6
    with pytest.raises(ValueError, match='Incomplete'):
        scores(predictions, dict(counts=measurement['counts'][:-1]))


def test_measure_cli_requires_explicit_read_permission(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['hsi_v2_b_compact_lineage.py', '--stage',
                                     'measure', '--run-dir', str(tmp_path), '--execute'])
    with pytest.raises(SystemExit, match='2'):
        runner_main()
    assert not list(tmp_path.iterdir())
