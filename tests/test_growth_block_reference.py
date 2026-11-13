"""Small expanded oracle and synthetic archive checks; no production files."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

import hsi_v2_b_growth_block_reference as runner
from v2.predictive_growth.block_reference import build, comparison, validate_result


def oracle(depth):
    accumulated = ''
    for _ in range(depth):
        accumulated += '0'
        frame = '('+accumulated+')1'
        while True:
            accumulated += frame
            following = re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', frame)
            if following == frame:
                break
            frame = following
        yield accumulated


@pytest.mark.parametrize('depth', range(1, 9))
def test_reference_against_expanded_oracle(depth):
    ref = build(depth)
    word = list(oracle(depth))[-1]
    for root in ref.stages[depth]:
        bits = ''.join(c for c in word if c in '01')
        assert ref.graph.expand(root) == bits
        k = min(64, len(bits))
        edges = [j*len(bits)//k for j in range(k+1)]
        assert ref.graph.counts(root, 0, len(bits), k) == [
            bits[a:b].count('1') for a, b in zip(edges, edges[1:])]
        word = re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', word)


@pytest.mark.parametrize('depth', [0, 25, -1, 2.5, True])
def test_depth_limits(depth):
    with pytest.raises(ValueError):
        build(depth)


def specimen():
    bits = ''.join(c for c in list(oracle(8))[-1] if c in '01')
    edges = [j*len(bits)//4096 for j in range(4097)]
    counts = [bits[a:b].count('1') for a, b in zip(edges, edges[1:])]
    return dict(spec=dict(depth=8, observable=len(bits), k=4096,
                          supports={'full': [0, len(bits)]}),
                profiles={'full': dict(start=0, stop=len(bits), counts=counts)})


@pytest.mark.parametrize('defect', ['length', 'depth', 'support', 'resolution', 'float', 'range'])
def test_schema_rejects_defect(defect):
    result = specimen()
    if defect == 'length':
        result['spec']['observable'] += 1
    elif defect == 'depth':
        result['spec']['depth'] = 7
    elif defect == 'support':
        result['profiles']['full']['start'] = 1
    elif defect == 'resolution':
        result['spec']['k'] = 1024
    elif defect == 'float':
        result['profiles']['full']['counts'][0] = 1.0
    else:
        result['profiles']['full']['counts'][0] = 999
    with pytest.raises(ValueError):
        validate_result(result, 8, {'full': (0, build(8).length(8))})


def test_nested_comparison_does_not_hide_cancelled_errors():
    assert comparison([0, 2, 1, 1], [1, 1, 1, 1], 2)['mismatches'] == 0
    assert comparison([0, 2, 1, 1], [1, 1, 1, 1], 4)['mismatches'] == 2


@pytest.mark.parametrize('defect', [None, 'count', 'identity', 'length'])
def test_small_archived_comparison(tmp_path, monkeypatch, defect):
    archive = tmp_path/'archive'
    (archive/'B8').mkdir(parents=True)
    result = specimen()
    if defect == 'count':
        counts = result['profiles']['full']['counts']
        counts[0] = 1 if counts[0] == 0 else counts[0]-1
    if defect == 'length':
        result['spec']['observable'] += 1
    path = archive/'B8'/'result.json'
    path.write_text(json.dumps(result), encoding='utf-8')
    expected = runner.digest(path.read_bytes()) if defect != 'identity' else '0'*64
    manifest = archive/'manifest.json'
    manifest.write_text(json.dumps({'artifacts': {'B8/result.json': expected}}), encoding='utf-8')
    args = SimpleNamespace(archive_run=archive, run_dir=tmp_path/'output',
                           archive_manifest_sha256=runner.digest(manifest.read_bytes()))
    ref = build(8)
    ref.supports = lambda d: {'full': (0, ref.length(d))}
    monkeypatch.setattr(runner, 'DEPTHS', (8,))
    monkeypatch.setattr(runner, 'build', lambda: ref)
    original = Path.open
    def restricted_open(self, *a, **kw):
        if self.suffix == '.gz':
            raise AssertionError('Snapshot access is forbidden')
        return original(self, *a, **kw)
    monkeypatch.setattr(Path, 'open', restricted_open)
    assert runner.run(args) == (0 if defect is None else 1)
    summary = json.loads((args.run_dir/'summary.json').read_text())
    assert summary['snapshot_payload_reads'] == 0
    assert summary['outcome'] == ('archived-profile-compatibility-exact' if defect is None else 'stopped')
    saved = json.loads((args.run_dir/'reference_before_comparison.json').read_text())
    assert saved['sources']['8']['observable'] == ref.length(8)
    with pytest.raises(ValueError, match='exists'):
        runner.run(args)


def test_json_reader_limits_size(tmp_path, monkeypatch):
    f = tmp_path/'tiny.json'
    f.write_bytes(b'{}   ')
    monkeypatch.setattr(runner, 'MAX_JSON_BYTES', 4)
    with pytest.raises(ValueError, match='size'):
        runner.read_bounded(f)
