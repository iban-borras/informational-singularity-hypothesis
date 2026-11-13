"""Integration checks for B6o isolation, stage binding and resource outcomes."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

import hsi_v2_b_cut_response_state as runner
from v2.predictive_growth import cut_response_state as core


def worker(value):
    return subprocess.run([sys.executable, '-B', runner.__file__, '--worker'],
        input=json.dumps(value), text=True, capture_output=True, timeout=20,
        cwd=Path(runner.__file__).parent)


def test_worker_has_no_source_and_preserves_ambiguous_futures():
    texts = ('(111(11)0011)', '(111(11)0110)')
    entries = [dict(encoded=core.encode(core.from_text(t, 0)).hex(), geometry=[20, 8, 4]) for t in texts]
    assert entries[0] == entries[1]
    result = worker(dict(states=entries, horizons=4))
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data['filesystem_open_probe_denied']
    assert not any(data[k] for k in ('bank_imported', 'oracle_imported', 'evaluation_imported'))
    a, b = data['records']
    assert a['rows'] == b['rows'] and a['states'] == b['states']
    assert a['rows'][2]['events'][0]['values'] == [0, 1]
    for row, encoded in zip(a['rows'], a['states']):
        state = core.decode(bytes.fromhex(encoded))
        assert row['length_chars'] == core.size(state)
        assert row['brackets'] == core.bracket_trace(state)


@pytest.mark.parametrize('value', [
    {'states': [], 'horizons': 4},
    {'states': [{'encoded': '00', 'geometry': [20, 8, 4]}], 'horizons': 4},
    {'states': [], 'horizons': 5},
    {'states': [], 'horizons': True},
    {'states': [], 'horizons': 4, 'future': 'forbidden'},
])
def test_worker_rejects_malformed_contract(value):
    result = worker(value)
    assert result.returncode != 0
    assert not result.stdout


def test_worker_reports_state_resource_stop_without_scientific_failure():
    # A canonical token header declaring a run just above the character cap.
    data = core.MAGIC+b'\x01\x02'+core._uvarint(core.MAX_CHARS+1)+b'\x00\x00'
    result = worker(dict(states=[dict(encoded=data.hex(), geometry=[20, 8, 4])], horizons=4))
    assert result.returncode == 3
    assert 'resource-unresolved' in result.stderr
    assert not result.stdout


def test_worker_does_not_charge_wall_clock_jumps_as_active_time():
    script = '''import hsi_v2_b_cut_response_state as runner
runner.active_time = lambda: 0.0
wall = [0.0]
def jump():
    wall[0] += 1000000.0
    return wall[0]
runner.time.monotonic = jump
raise SystemExit(runner.worker())
'''
    entry = dict(encoded=core.encode(core.from_text('(01)', 0)).hex(), geometry=[20, 8, 4])
    result = subprocess.run([sys.executable, '-B', '-c', script],
        input=json.dumps(dict(states=[entry], horizons=4)), text=True, capture_output=True,
        timeout=20, cwd=Path(runner.__file__).parent)
    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)['records'][0]['rows']) == 5


def test_fresh_refuses_even_empty_existing_directory(tmp_path):
    with pytest.raises(ValueError, match='preserve'):
        runner.fresh(tmp_path)


def test_evaluate_requires_explicit_manifest(tmp_path):
    (tmp_path/'manifest.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='explicit prepare manifest'):
        runner.evaluate(tmp_path, None)


def test_resource_stop_is_persisted_with_no_scientific_verdict(tmp_path):
    clock = runner.Clock(tmp_path, previous=601)
    with pytest.raises(runner.ResourceStop) as error:
        clock.sample()
    runner.stopped(tmp_path, clock, error.value)
    result = json.loads((tmp_path/'stop.json').read_text(encoding='utf-8'))
    assert result['status'] == 'resource-unresolved'
    assert result['scientific_verdict'] is None
    assert result['cumulative_active_seconds'] > 600
    assert json.loads((tmp_path/'progress.json').read_text()) == result


def test_dry_run_has_no_outputs(tmp_path):
    target = tmp_path/'absent'
    assert runner.main(['--stage', 'prepare', '--run-dir', str(target)]) == 0
    assert not target.exists()
