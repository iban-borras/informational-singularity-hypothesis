"""Integration checks for the source-disconnected B6n worker and stage gates."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

import hsi_v2_b_core_response_state as runner
from v2.predictive_growth import core_response_state as core, core_response_oracle as oracle


ROOT = Path(runner.__file__).parent


def call_worker(value):
    return subprocess.run([sys.executable, '-B', runner.__file__, '--worker'],
        input=json.dumps(value), text=True, capture_output=True, cwd=ROOT, timeout=20)


def test_worker_isolated_roundtrip_and_simultaneous_trace():
    state = core.encode(core.parse_context('(A)((B))', {'A': 1, 'B': 2}))
    completed = call_worker(dict(states=[state.hex()], horizons=8))
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result['filesystem_open_probe_denied']
    assert not result['bank_imported'] and not result['oracle_imported']
    expected = oracle.trace('(A)((B))', {'A': '(0)', 'B': '(0(0)10100)'})
    record = result['records'][0]
    assert record['trace'] == expected
    assert record['trace'][3]['alive'] == [1]
    for encoded, cost in zip(record['states'], record['costs']):
        decoded = core.decode(bytes.fromhex(encoded))
        assert core.encode(decoded).hex() == encoded
        assert cost['logical_bits'] == core.logical_bits(decoded)


@pytest.mark.parametrize('value', [
    {'states': ['00'], 'horizons': 8},
    {'states': [], 'horizons': 8},
    {'states': ['00'], 'horizons': 9},
    {'states': ['00'], 'horizons': 8, 'source': 'forbidden'},
])
def test_worker_rejects_malformed_or_enlarged_contract(value):
    result = call_worker(value)
    assert result.returncode != 0
    assert not result.stdout


def test_fresh_directory_never_overwrites(tmp_path):
    old = tmp_path/'old.txt'
    old.write_text('preserve', encoding='utf-8')
    with pytest.raises(ValueError, match='preserve'):
        runner.fresh(tmp_path)
    assert old.read_text(encoding='utf-8') == 'preserve'


def test_evaluate_requires_explicit_matching_manifest(tmp_path):
    (tmp_path/'manifest.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='explicit prepare manifest'):
        runner.evaluate(tmp_path, None)


def test_dry_run_does_not_create_directory(tmp_path):
    target = tmp_path/'absent'
    assert runner.main(['--stage', 'prepare', '--run-dir', str(target)]) == 0
    assert not target.exists()


def test_resource_stop_is_explicit_and_not_a_scientific_failure(tmp_path):
    clock = runner.Clock(tmp_path, previous=601)
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        clock.sample()
    stop = json.loads((tmp_path/'stop.json').read_text(encoding='utf-8'))
    assert stop['status'] == 'resource-unresolved'
    assert stop['scientific_verdict'] is None
    assert stop['active_seconds'] > 600
    assert json.loads((tmp_path/'progress.json').read_text(encoding='utf-8')) == stop
