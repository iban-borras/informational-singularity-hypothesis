"""Independent rational/string fixtures and synthetic I/O; no HSI target queries."""

import argparse
import csv
from fractions import Fraction
import io
import itertools
import json
import re
from types import SimpleNamespace

import pytest

import hsi_v2_b_organisation_error_accounting as cli
from v2.predictive_growth import organisation_prediction as predictor
from v2.predictive_growth.organisation_error_accounting import (
    account_cell, coarsen, paired_comparisons, scale_accounting, validate_means,
)
from v2.predictive_growth.runtime import atomic, check_manifest, read, sha


def case(est=0.4, truth=(10, 5), copied=4, copied_ones=3, other=2, other_ones=0):
    width = copied + other
    plan = dict(window=0, cell=0, target_start=2**40, source_cells=[(0, copied)])
    mass = dict(copied=copied, copied_ones=copied_ones, transformed=other,
                transformed_ones=other_ones, literal=0, literal_ones=0, unknown=0)
    pred = dict(predicted_density=(copied * est + other / 2) / width,
                lower_density=0.0, upper_density=1.0)
    return account_cell(plan, mass, copied_ones + other_ones, {0: est}, {0: truth}, pred, width)


def test_exact_accounting_and_covariance_for_exhaustive_words_and_multiplicities():
    for word in itertools.product((0, 1), repeat=4):
        for weights in itertools.product((1, 2), repeat=4):
            copied = sum(weights)
            actual = sum(x * w for x, w in zip(word, weights))
            for other_one in (0, 1):
                row = case(est=0.3, truth=(4, sum(word)), copied=copied,
                           copied_ones=actual, other=1, other_ones=other_one)
                n = copied + 1
                exact = Fraction(sum(word), 4)
                encoding = copied * (Fraction(3, 10) - exact) / n
                selection = (copied * exact - actual) / n
                transformation = (Fraction(1, 2) - other_one) / n
                error = (copied * Fraction(3, 10) + Fraction(1, 2) - actual - other_one) / n
                covariance = Fraction(actual, 4) - Fraction(copied, 4) * exact
                assert encoding + selection + transformation == error
                assert selection == -4 * covariance / n
                for key, value in zip(('encoding', 'selection', 'transformation', 'signed_error'),
                                      (encoding, selection, transformation, error)):
                    assert row[key] == pytest.approx(float(value), abs=1e-12)
                assert row['cancellation'] >= 0


def test_positive_selection_and_nonzero_literal_ones():
    plan = dict(window=0, cell=0, target_start=0, source_cells=[(0, 2)])
    mass = dict(copied=2, copied_ones=0, transformed=1, transformed_ones=1,
                literal=1, literal_ones=1, unknown=0)
    row = account_cell(plan, mass, 2, {0: 0.5}, {0: (4, 3)},
                       dict(predicted_density=0.5, lower_density=0, upper_density=1), 4)
    assert row['selection'] > 0
    assert row['transformation'] == -0.25
    assert row['signed_error'] == 0
    assert row['cancellation'] == 0.75


def test_coarsening_precedes_absolute_values_and_checks_coordinates():
    a = case(est=0, truth=(4, 2), copied=2, copied_ones=1, other=0)
    b = case(est=1, truth=(4, 2), copied=2, copied_ones=1, other=0)
    a.update(model='M_D', budget_bytes=16, cell=0)
    b.update(model='M_D', budget_bytes=16, cell=1, target_start=a['target_start'] + 2)
    coarse = coarsen([a, b], 2)[0]
    assert coarse['signed_error'] == 0
    assert coarse['encoding'] == 0
    summary = scale_accounting([a, b], (1, 2))
    assert [x['mean_absolute_error'] for x in summary] == [0.5, 0]
    with pytest.raises(ValueError, match='duplicated'):
        scale_accounting([a, a], (1,))
    with pytest.raises(ValueError, match='Noncontiguous'):
        scale_accounting([a, dict(b, target_start=b['target_start'] + 1)], (1,))


def test_shared_terms_cancel_signed_difference_not_absolute_losses():
    a, d = case(est=0.8), case(est=0.4)
    a.update(model='M_A', budget_bytes=16)
    d.update(model='M_D', budget_bytes=16)
    pair = paired_comparisons([a, d], (1,))[0]
    assert a['selection'] == d['selection'] and a['transformation'] == d['transformation']
    assert pair['adaptive_minus_uniform_mae'] == pytest.approx(2 / 15)
    assert pair['mean_signed_prediction_change'] == pytest.approx(a['encoding'] - d['encoding'])
    better = dict(case(est=0.55), model='M_A', budget_bytes=16)
    assert paired_comparisons([better, d], (1,))[0]['adaptive_minus_uniform_mae'] < 0
    with pytest.raises(ValueError, match='requires'):
        paired_comparisons([a], (1,))


def test_clipped_support_large_integer_coordinates_and_checkpoint_validation(tmp_path):
    width = cli.CELL_BITS
    index = 2**25
    length = index * width + 7
    records = [dict(cell=index, start=index * width, stop=length, ones=3)]
    assert validate_means(records, {index}, length, width) == {index: (7, 3)}
    for wrong in ([records[0], records[0]], [dict(records[0], ones=8)],
                  [dict(records[0], stop=length + 1)], [dict(records[0], cell=True)]):
        with pytest.raises(ValueError):
            validate_means(wrong, {index}, length, width)
    path = tmp_path / 'means.json'
    cli.checkpoint_write(path, {'test': 1}, records, {})
    assert cli.checkpoint_read(path, {'test': 1}, {index}, length)[0] == records
    with pytest.raises(ValueError, match='identity'):
        cli.checkpoint_read(path, {'test': 2}, {index}, length)
    changed = read(path)
    changed['payload']['records'][0]['ones'] = 4
    atomic(path, changed)
    with pytest.raises(ValueError, match='content'):
        cli.checkpoint_read(path, {'test': 1}, {index}, length)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1, 2, True])
def test_nonfinite_or_invalid_density_stops(value):
    with pytest.raises(ValueError):
        case(est=value)


def test_wrong_mass_duplicate_reference_and_mutated_prediction_stop():
    plan = dict(window=0, cell=0, target_start=0, source_cells=[(0, 2)])
    mass = dict(copied=2, copied_ones=1, transformed=0, transformed_ones=0,
                literal=0, literal_ones=0, unknown=0)
    prediction = dict(predicted_density=0.5, lower_density=0, upper_density=1)
    with pytest.raises(ValueError, match='conservation'):
        account_cell(plan, dict(mass, unknown=1), 1, {0: 0.5}, {0: (2, 1)}, prediction, 2)
    with pytest.raises(ValueError, match='Duplicate'):
        account_cell(dict(plan, source_cells=[(0, 1), (0, 1)]), mass, 1,
                     {0: 0.5}, {0: (2, 1)}, prediction, 2)
    with pytest.raises(ValueError, match='Frozen prediction'):
        account_cell(plan, mass, 1, {0: 0.5}, {0: (2, 1)},
                     dict(prediction, predicted_density=0.4), 2)


def prune(text):
    return re.sub(r'\(([01]+)\)', lambda m: '1' if set(m[1]) == {'1'} else '0', text)


def observable(text):
    return ''.join(x for x in text if x in '01')


def boundary_summary(text):
    depths = [0]
    for symbol in text:
        depths.append(depths[-1] + (1 if symbol == '(' else -1 if symbol == ')' else 0))
    parens = [i for i, c in enumerate(text) if c in '()']
    head = text[:parens[0]] if parens else text
    tail = text[parens[-1] + 1:] if parens else text
    return (len(text), len(observable(text)), text.count('1'), depths[-1], min(depths), max(depths),
            len(head), head.count('1'), text[parens[0]] if parens else '',
            len(tail), tail.count('1'), text[parens[-1]] if parens else '')


def test_operation_ambiguity_witnesses_are_not_orbit_closure_claims():
    u, v = '(00)1', '0(01)'
    assert observable(u) == observable(v) == '001'
    assert (observable(prune(u)), observable(prune(v))) == ('01', '00')
    u, v = '((00)11)', '((01)01)'
    assert boundary_summary(u) == boundary_summary(v)
    assert prune(u).count('1') == 2 and prune(v).count('1') == 1
    u, v = '((00)(11))', '(00)((11))'
    assert boundary_summary(u) == boundary_summary(v)
    assert (len(observable(prune(u))), prune(u).count('1')) == (2, 1)
    assert (len(observable(prune(v))), prune(v).count('1')) == (2, 1)
    assert (observable(prune(prune(u))), observable(prune(prune(v)))) == ('0', '01')


def synthetic_inputs(tmp_path, monkeypatch):
    """Full panel cardinality, tiny source; exercise real adapters and manifests."""
    monkeypatch.setattr(cli, 'CELL_BITS', 8)
    monkeypatch.setattr(predictor, 'CELL_BITS', 8)
    grid, prep = tmp_path / 'grid', tmp_path / 'prepare'
    prep.mkdir()
    counts = tmp_path / 'counts.json'
    atomic(counts, dict(counts=[[4] * 256 for _ in range(6)]))
    monkeypatch.setattr(cli, 'COUNTS_SHA', sha(counts))
    atomic(grid / 'grid_identity.json', dict(source_depth=23, target_depth=24, cell_bits=8,
                                           windows=6, inputs={'fine_counts.json': sha(counts)}))
    grid_artifacts = {'grid_identity.json': sha(grid / 'grid_identity.json')}
    plan = []
    for window in range(6):
        for cell in range(256):
            start = window * 4096 + cell * 8
            raw = dict(status='certified', window=f'B24-fine-{window}', cell=cell,
                       target_bits=[start, start + 8], saved_cell_ones=4,
                       source_cells=[dict(origin='B23:base-occurrence', cell=1, bits=8)],
                       mass=dict(copied=8, copied_ones=4, transformed=0, transformed_ones=0,
                                 literal=0, literal_ones=0, unknown=0))
            path = grid / f'w{window}/cell{cell:03d}'
            atomic(path / 'summary.json', raw)
            atomic(path / 'cell_manifest.json', dict(artifacts={'summary.json': sha(path / 'summary.json')}))
            grid_artifacts[f'w{window}/cell{cell:03d}/cell_manifest.json'] = sha(path / 'cell_manifest.json')
            plan.append(predictor.sanitize_plan_cell(raw, window, cell))
    atomic(grid / 'manifest.json', dict(stage='full-address-transport-grid', status='certified', artifacts=grid_artifacts))
    monkeypatch.setattr(cli, 'GRID_SHA256', sha(grid / 'manifest.json'))
    atomic(prep / 'plan.json', plan)
    state_info = []
    csv_data = io.StringIO(newline='')
    fields = ('model', 'budget_bytes', 'window', 'cell', 'target_start', 'predicted_density',
              'lower_density', 'upper_density', 'unresolved_fraction')
    writer = csv.DictWriter(csv_data, fieldnames=fields)
    writer.writeheader()
    for model in ('M_A', 'M_D'):
        for budget in cli.BUDGETS:
            name = f'{model}-{budget}.bin'
            payload = predictor.encode_state(15, [(0, 15, 3)], budget)
            atomic(prep / name, payload)
            state_info.append(dict(model=model, budget_bytes=budget, file=name,
                                   actual_bytes=len(payload), sha256=sha(prep / name)))
            for row in plan:
                result = predictor.predict_cell(15, [(0, 15, 3)], row)
                writer.writerow(dict(model=model, budget_bytes=budget,
                                     **{k: row[k] for k in ('window', 'cell', 'target_start')},
                                     **{k: result[k] for k in fields[5:]}))
    atomic(prep / 'predictions.csv', csv_data.getvalue().encode())
    atomic(prep / 'summary.json', dict(source_depth=23, target_depth=24, source_observable_bits=15,
                                     source_ones=3, state_info=state_info))
    source_meta = tmp_path / 'source.json'
    atomic(source_meta, {'synthetic': True})
    monkeypatch.setattr(cli, 'HISTORY', source_meta)
    monkeypatch.setattr(cli, 'PROFILE', source_meta)
    monkeypatch.setattr(cli, 'PLAN', source_meta)
    atomic(prep / 'manifest.json', dict(stage='prepare', inputs=dict(grid_manifest=cli.GRID_SHA256,
           source_history=sha(source_meta), source_profile=sha(source_meta)),
           artifacts={p.name: sha(p) for p in prep.iterdir()}))
    monkeypatch.setattr(cli, 'PREPARE_SHA', sha(prep / 'manifest.json'))
    rope = SimpleNamespace(nodes=[SimpleNamespace(bits=15, ones=3)], peak_rss=0,
                           guard=lambda: None, prefix_ones=lambda root, stop: min(3, max(0, stop - 8)))
    monkeypatch.setattr(cli, 'source_b23', lambda: (rope, 0))
    return argparse.Namespace(run_dir=tmp_path / 'result', prepare_manifest=prep / 'manifest.json',
                              grid_dir=grid, counts=counts)


def test_synthetic_end_to_end_interruption_resume_immutability_and_tamper(tmp_path, monkeypatch):
    args = synthetic_inputs(tmp_path, monkeypatch)
    actual_accounting = cli.make_accounting

    def interrupt(*unused):
        raise KeyboardInterrupt('synthetic interruption after source checkpoint')

    monkeypatch.setattr(cli, 'make_accounting', interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.run(args)
    assert read(args.run_dir / 'progress.json')['status'] == 'stopped'
    assert not (args.run_dir / 'manifest.json').exists()
    assert len(read(args.run_dir / 'source_means.json')['payload']['records']) == 1
    monkeypatch.setattr(cli, 'make_accounting', actual_accounting)

    def forbidden():
        raise AssertionError('Completed source means must not query the source again')

    monkeypatch.setattr(cli, 'source_b23', forbidden)
    cli.run(args)
    assert read(args.run_dir / 'progress.json')['status'] == 'completed'
    summary = read(args.run_dir / 'summary.json')
    assert (summary['cells'], summary['scales'], summary['pairs']) == (9216, 216, 108)
    assert summary['vacuous_individual_bounds'] == 9216
    assert summary['max_identity_residual'] < 1e-12
    manifest_hash = sha(args.run_dir / 'manifest.json')
    check_manifest(args.run_dir)
    cli.run(args)
    assert sha(args.run_dir / 'manifest.json') == manifest_hash
    target = args.run_dir / 'report.md'
    target.write_text('tampered', encoding='utf-8')
    with pytest.raises(ValueError, match='integrity'):
        cli.run(args)
    with pytest.raises(ValueError, match='identity'):
        cli.artifact(args.run_dir, {'artifacts': {'../source.json': sha(tmp_path / 'source.json')}}, '../source.json')


def test_default_cli_is_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, 'argv', ['accounting', '--run-dir', str(tmp_path / 'dry')])
    assert cli.main() == 0
    assert not (tmp_path / 'dry').exists()
    assert '--execute required' in capsys.readouterr().out
