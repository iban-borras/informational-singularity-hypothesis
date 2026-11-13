"""Source-state and answer-leakage fixtures for conditional B prediction."""

import pytest

from v2.predictive_growth.organisation_prediction import (
    CELL_BITS, HEADER, RECORD, adaptive_state, decode_state, encode_state,
    predict_cell, sanitize_plan_cell, uniform_state,
)
from hsi_v2_b_organisation_prediction import score_rows, source_b23


def counter_for(bits):
    def count(start, stop):
        return sum(bits[start:stop])
    return count


def plan_row(ones):
    return dict(status='certified', window='B24-fine-0', cell=0,
                target_bits=[0, CELL_BITS], saved_cell_ones=ones,
                symbolic_ones=ones,
                mass=dict(copied=CELL_BITS // 2, transformed=CELL_BITS // 2,
                          literal=0, unknown=0, copied_ones=ones,
                          transformed_ones=0, literal_ones=0),
                source_cells=[dict(origin='B23:base-occurrence', cell=0,
                                   bits=CELL_BITS // 2)])


def test_state_roundtrip_and_byte_budget():
    bits = [0] * 32 + [1] * 32
    budget = HEADER.size + 2 * RECORD.size
    payload = uniform_state(len(bits), counter_for(bits), budget)
    length, rows = decode_state(payload)
    assert (length, rows) == (64, [(0, 32, 0), (32, 64, 32)])
    assert len(payload) == budget
    assert encode_state(length, rows, budget) == payload
    with pytest.raises(ValueError, match='budget'):
        encode_state(length, rows, budget - 1)
    with pytest.raises(ValueError):
        decode_state(payload[:-1])


def test_adaptive_split_is_source_only_and_not_a_lineage_claim():
    bits = [0] * 32 + [1] * 32
    payload = adaptive_state(64, counter_for(bits), HEADER.size + 2 * RECORD.size)
    _, rows = decode_state(payload)
    assert rows == [(0, 32, 0), (32, 64, 32)]
    assert decode_state(adaptive_state(64, counter_for(bits), len(payload)))[1] == rows


def test_sanitized_plan_ignores_all_retrospective_one_counts():
    first = sanitize_plan_cell(plan_row(10), 0, 0)
    second = sanitize_plan_cell(plan_row(999999), 0, 0)
    assert first == second
    assert 'saved_cell_ones' not in first
    assert 'copied_ones' not in first['mass']
    with pytest.raises(ValueError, match='transport'):
        bad = plan_row(10)
        bad['source_cells'][0]['bits'] -= 1
        sanitize_plan_cell(bad, 0, 0)


def test_multiplicity_safe_bound_stays_broad_for_mixed_source():
    row = sanitize_plan_cell(plan_row(0), 0, 0)
    mixed = [(0, CELL_BITS, CELL_BITS // 2)]
    result = predict_cell(CELL_BITS, mixed, row)
    assert result['predicted_density'] == 0.5
    assert result['lower_density'] == 0
    assert result['upper_density'] == 1
    mixed_then_pure = [(0, CELL_BITS // 2, CELL_BITS // 4),
                       (CELL_BITS // 2, CELL_BITS, CELL_BITS // 2)]
    result = predict_cell(CELL_BITS, mixed_then_pure, row)
    assert result['lower_density'] == 0
    assert result['upper_density'] == 1
    pure = [(0, CELL_BITS, CELL_BITS)]
    result = predict_cell(CELL_BITS, pure, row)
    assert result['predicted_density'] == 0.75
    assert result['lower_density'] == 0.5
    assert result['upper_density'] == 1
    split_pure = [(0, CELL_BITS // 2, 0),
                  (CELL_BITS // 2, CELL_BITS, CELL_BITS // 2)]
    result = predict_cell(CELL_BITS, split_pure, row)
    assert result['predicted_density'] == 0.5
    assert result['lower_density'] == 0
    assert result['upper_density'] == 1


def test_source_cell_references_must_fit_state_support():
    row = sanitize_plan_cell(plan_row(0), 0, 0)
    with pytest.raises(ValueError, match='beyond B23'):
        predict_cell(CELL_BITS // 2, [(0, CELL_BITS // 2, 0)],
                     dict(row, source_cells=[(1, CELL_BITS // 2)]))


def test_source_adapter_stops_at_archived_b23():
    rope, root = source_b23()
    assert rope.nodes[root].bits == 246162834941
    assert rope.nodes[root].ones == 103458746359


def test_multiscale_scoring_keeps_all_windows_and_budget_groups():
    counts = [[0 if cell % 2 == 0 else CELL_BITS for cell in range(256)]
              for _ in range(6)]
    predictions = []
    for model in ('M_D', 'M_A'):
        for budget in (16 << 10, 64 << 10, 256 << 10):
            for window in range(6):
                for cell in range(256):
                    predictions.append(dict(model=model, budget_bytes=str(budget),
                                            window=str(window), cell=str(cell),
                                            predicted_density=(0.5 if model == 'M_D'
                                                               else counts[window][cell] / CELL_BITS),
                                            lower_density=0.0, upper_density=1.0))
    scores = score_rows(predictions, counts)
    assert len(scores) == 2 * 3 * 6 * 6
    fine = next(row for row in scores if row['model'] == 'M_A' and row['window'] == 0
                and row['budget_bytes'] == 64 << 10 and row['cell_bits'] == CELL_BITS)
    assert fine['mean_absolute_error'] == 0
    assert fine['shape_skill'] == 1
    with pytest.raises(ValueError, match='bound'):
        predictions[0]['upper_density'] = -0.1
        score_rows(predictions, counts)
