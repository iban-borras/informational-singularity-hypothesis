"""Checkpoint, split-tree and full-cell conservation checks for the grid."""
import json
from types import SimpleNamespace

import pytest

from hsi_v2_b_organisation_transport_cell import write_json
from hsi_v2_b_organisation_transport_grid import (planned_tiles, run_cell, split_tile,
                                                   summarize, tile_name)
from v2.predictive_growth.organisation_panel import CELL_BITS, digest


def fixtures():
    width = 1 << 16
    window = dict(id='B24-fine-5', start=10 * CELL_BITS, counts=[0] * 256)
    rows = {}
    for offset in range(0, CELL_BITS, width):
        rows[offset, width] = dict(status='certified', window=window['id'], cell=128,
                                   target_bits=[window['start'] + 128 * CELL_BITS + offset,
                                                window['start'] + 128 * CELL_BITS + offset + width],
                                   source_cell_bits=CELL_BITS, symbolic_ones=0,
                                   trace=dict(mass=dict(copied=width, transformed=0, literal=0,
                                                        unknown=0, copied_ones=0,
                                                        transformed_ones=0, literal_ones=0),
                                              source_cells=[dict(origin='B23:base-occurrence',
                                                                 cell=19, bits=width)]))
    return window, rows


def test_resume_plans_only_missing_binary_descendants():
    assert len(planned_tiles({}, 1 << 16)) == 16
    done = {(0, 1 << 15), (1 << 15, 1 << 14)}
    pending = planned_tiles(done, 1 << 16)
    assert pending[0] == (3 << 14, 1 << 14)
    assert sum(bits for _, bits in pending) + sum(bits for _, bits in done) == CELL_BITS


def test_overlapping_or_non_tree_checkpoints_rejected():
    with pytest.raises(ValueError, match='overlap'):
        planned_tiles({(0, 1 << 16), (1 << 15, 1 << 15)}, 1 << 16)
    with pytest.raises(ValueError):
        planned_tiles({(1, 2)}, 1 << 16)


def test_unresolved_tile_halves_or_stops_at_declared_floor():
    assert split_tile(1 << 16, 1 << 16, 1 << 12) == ((1 << 16, 1 << 15),
                                                      (3 << 15, 1 << 15))
    with pytest.raises(RuntimeError, match='split floor'):
        split_tile(0, 1 << 12, 1 << 12)


def test_grid_summary_is_exact_full_cell_and_source_aggregation():
    window, rows = fixtures()
    result = summarize(rows, window, 128)
    assert result['saved_cell_ones'] == 0
    assert result['mass']['copied'] == CELL_BITS
    assert result['source_cells'][0]['bits'] == CELL_BITS
    assert result['leaf_tiles'] == 16


def test_completed_cell_is_rechecked_without_worker_execution(tmp_path):
    window, rows = fixtures()
    for (offset, bits), row in rows.items():
        write_json(tmp_path / tile_name(offset, bits), row)
    summary = summarize(rows, window, 128)
    write_json(tmp_path / 'summary.json', summary)
    artifacts = {tile_name(offset, bits): digest(tmp_path / tile_name(offset, bits))
                 for offset, bits in rows}
    artifacts['summary.json'] = digest(tmp_path / 'summary.json')
    write_json(tmp_path / 'cell_manifest.json', dict(status='certified',
               grid_identity_sha256='ABC', artifacts=artifacts))
    assert run_cell(tmp_path, window, 128, SimpleNamespace(), 'ABC', lambda *_: None) == summary
    bad = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    bad['saved_cell_ones'] = 1
    write_json(tmp_path / 'summary.json', bad)
    with pytest.raises(RuntimeError, match='manifest differs'):
        run_cell(tmp_path, window, 128, SimpleNamespace(), 'ABC', lambda *_: None)
