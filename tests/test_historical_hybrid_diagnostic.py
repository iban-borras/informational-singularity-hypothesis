from pathlib import Path
import subprocess

import pytest

from hsi_v2_b_growth_historical_length_probe import scalar_rows
from v2.predictive_growth.historical_hybrid import (
    boundary_witnesses, historical_prefix_summary, parse_hybrid_log,
)


@pytest.fixture(scope='module')
def witnesses():
    repo = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(['git', 'show', '24ff1d2:level0/hybrid_collapse_engine.py'], cwd=repo)
    return {r['case']: r for r in boundary_witnesses(raw)}


def test_overlap_can_duplicate(witnesses):
    row = witnesses['overlap-duplicates']
    assert row['delta_chars'] > 0 and row['actual_bits'] > row['expected_bits']


def test_overlap_can_delete(witnesses):
    row = witnesses['overlap-deletes']
    assert row['delta_chars'] < 0 and row['actual_bits'] < row['expected_bits']


def test_direct_path_is_exact(witnesses):
    assert witnesses['direct-control']['equal']


def test_outer_block_can_miss_match(witnesses):
    row = witnesses['outer-block-splits-match']
    assert row['safe_cut'] == 0 and row['actual'] == '(0000)1' and row['expected'] == '01'


def test_virtual_history_matches_scalar_derivation():
    reference = historical_prefix_summary()
    for actual, scalar in zip(reference['lengths'], scalar_rows(100_000_000)):
        assert all(actual[k] == scalar[k] for k in ('depth', 'observable', 'ones', 'structural'))
    assert reference['b22_frame_chars'] == 32_317_132_985
    assert reference['nodes'] < 5000
    assert not reference['payload_materialized']


def test_log_boundary_is_next_iteration():
    text = '''[iter 21] length = 31,450 bits
[hybrid] Decay frame logical size: 32.32 GB > 30 GB RAM limit
[hybrid] Block 1: 30,000 chars processed
[hybrid] Block 2: 32,317 chars processed
[hybrid] Complete: 123 bytes; logical_out=14,435
[pass 3] 99 -> 88 bytes
[hybrid] Completed in 28 passes, final: '(001'
[iter 22] length = 88,092 bits
'''
    row, = parse_hybrid_log(text)
    assert row['depth'] == 22
    assert row['first_pass_output_chars'] == 14435
    assert row['block_cumulative_chars'] == [30000, 32317]
    assert row['declared_observable'] == 88092
    assert row['pass_records'] == [dict(pass_number=3, output_reported=88)]
    assert row['terminal_preview_not_full_state'] == '(001'


def test_log_requires_previous_completed_iteration():
    with pytest.raises(ValueError):
        parse_hybrid_log('[hybrid] Decay frame size > 30 GB RAM limit')
