"""B6p integration checks: source isolation, late targets and class reporting."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

import hsi_v2_b_boundary_information as runner
from v2.predictive_growth import boundary_memory as bank
from v2.predictive_growth import boundary_memory_evaluation as evaluation
from v2.predictive_growth import boundary_support_oracle as oracle
from v2.predictive_growth import cut_response_state as core


def invoke(entries):
    return subprocess.run([sys.executable, '-B', runner.__file__, '--worker'],
        input=json.dumps(entries), capture_output=True, text=True,
        cwd=Path(runner.__file__).parent, timeout=20)


def entry(case):
    return dict(encoded=core.encode(bank.initial_state(case['text'], case['halo'])).hex(),
                geometry=case['geometry'], horizons=case['horizons'])


def check_cases(cases):
    process = invoke(dict(states=[entry(c) for c in cases]))
    assert process.returncode == 0, process.stderr
    predictions = json.loads(process.stdout)
    results = [evaluation.evaluate_case(c, p, oracle.trace(c['text'], c['geometry'], c['horizons']))
               for c, p in zip(cases, predictions['records'])]
    return predictions, results


def test_worker_isolated_with_late_ambiguity_and_refined_response():
    cases = [c for c in bank.cases() if c['panel'] == 'U' and c['family_r'] == 2
             and c['depth'] == 4 and c['assignment'] in (0, 6)]
    predictions, results = check_cases(cases)
    assert predictions['filesystem_open_probe_denied']
    assert not any(predictions[k] for k in ('bank_imported', 'oracle_imported', 'evaluation_imported'))
    base = [p for c, p in zip(cases, predictions['records']) if c['halo'] == 2]
    assert base[0]['rows'] == base[1]['rows']
    assert base[0]['states'] == base[1]['states']
    for c, result in zip(cases, results):
        event = runner.analytical_target(c, result)
        assert result['per_h'][-1]['h'] == 6
        assert event['literal_values'] == [int(c['assignment'] != 6)]


def test_exact_class_excess_and_partial_enumeration_are_separate():
    cases = [c for c in bank.cases() if (c['panel'] == 'E' and c['family_r'] == 2) or c['panel'] == 'D']
    predictions, results = check_cases(cases)
    panels, classes = runner.summarize(cases, predictions['records'], results, oracle)
    excess = next(p for p in panels if p['panel'] == 'E' and p['model'] == 'base')
    assert excess['terminal']['excess_abstract_ambiguity'] == 2
    incomplete = [g for g in classes if not g['complete_enumeration']]
    assert len(incomplete) == 1
    assert incomplete[0]['panel'] == 'D' and incomplete[0]['model'] == 'halo-0'
    assert incomplete[0]['compatible_inputs'] == 6
    assert incomplete[0]['observed_distinct_inputs'] == 2
    corrupted = copy.deepcopy(predictions['records'])
    # The two E base cases have identical initial states. A post-initial change
    # must not pass the same-state determinism check even if initial bytes agree.
    indices = [i for i, c in enumerate(cases) if c['panel'] == 'E' and c['halo'] == 2]
    corrupted[indices[1]]['rows'][-1]['bytes'] += 1
    with pytest.raises(ValueError, match='same-state predictions'):
        runner.summarize(cases, corrupted, results, oracle)


@pytest.mark.parametrize('payload', [
    {}, {'states': []}, {'states': [], 'literal': 'forbidden'},
    {'states': [{'encoded': '00', 'geometry': [20, 8, 4], 'horizons': 2}]},
    {'states': [{'encoded': '', 'geometry': [20, 8, 4], 'horizons': True}]},
    {'states': [{'encoded': '', 'geometry': [20, 8, 4], 'horizons': 17}]},
])
def test_worker_rejects_invalid_contract(payload):
    result = invoke(payload)
    assert result.returncode != 0 and not result.stdout


def test_worker_stricter_character_ceiling_is_resource_unresolved():
    packed = core.encode([['r', 4097, 0, 0]]).hex()
    result = invoke(dict(states=[dict(encoded=packed, geometry=[5000, 5000, 1], horizons=1)]))
    assert result.returncode == 3
    assert 'resource-unresolved' in result.stderr
    assert not result.stdout


def test_fresh_preserves_existing_output(tmp_path):
    folder = tmp_path/'existing'
    folder.mkdir()
    (folder/'sentinel').write_text('preserve')
    with pytest.raises(ValueError, match='output exists'):
        runner.fresh(folder)
    assert (folder/'sentinel').read_text() == 'preserve'


def test_evaluation_requires_explicit_manifest_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match='explicit prepare manifest'):
        runner.evaluate(tmp_path/'absent', None)
    assert not (tmp_path/'absent_evaluation').exists()


def test_dry_run_creates_nothing(tmp_path):
    folder = tmp_path/'unused'
    assert runner.main(['--stage', 'prepare', '--run-dir', str(folder)]) == 0
    assert not folder.exists()


def test_resource_stop_does_not_invent_a_scientific_verdict(tmp_path):
    class Clock:
        elapsed, peak = 0.5, 200
    runner.stopped(tmp_path, Clock(), runner.ResourceStop('fixture'))
    result = json.loads((tmp_path/'stop.json').read_text())
    assert result['status'] == 'resource-unresolved'
    assert result['scientific_verdict'] is None
    assert result['limits']['horizons'] == 16


def test_protocol_and_current_code_can_be_bound():
    value = runner.identity()
    assert value['protocol'] == runner.PROTOCOL
    assert len(value['code']) == len(runner.CODE)
    assert 'v2/predictive_growth/cut_response_evaluation.py' in value['code']
