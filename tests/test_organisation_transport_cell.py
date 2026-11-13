"""The segmented transport must certify a complete cell, not just its tiles."""
import copy

import pytest

from hsi_v2_b_organisation_transport_cell import check_tile, summarize_tiles, tile_offsets
from v2.predictive_growth.organisation_panel import CELL_BITS


def fixture_rows():
    width = 1 << 16
    window = dict(id='B24-fine-5', start=10 * CELL_BITS, counts=[0] * 256)
    rows = {}
    for offset in tile_offsets(width):
        rows[offset] = dict(status='certified', window=window['id'], cell=128,
                            target_bits=[window['start'] + 128 * CELL_BITS + offset,
                                         window['start'] + 128 * CELL_BITS + offset + width],
                            source_cell_bits=CELL_BITS, symbolic_ones=0,
                            trace=dict(mass=dict(copied=width, transformed=0, literal=0,
                                                 unknown=0, copied_ones=0,
                                                 transformed_ones=0, literal_ones=0),
                                       source_cells=[dict(origin='B23:base-occurrence', cell=17,
                                                          bits=width)]))
    return window, rows, width


def test_complete_cell_sums_source_addresses_and_observation():
    window, rows, width = fixture_rows()
    result = summarize_tiles(rows, window, 128, width)
    assert result['mass']['copied'] == CELL_BITS
    assert result['source_cells'] == [dict(origin='B23:base-occurrence', cell=17,
                                           bits=CELL_BITS)]
    assert result['saved_cell_ones'] == 0


def test_missing_tile_is_not_a_certified_cell():
    window, rows, width = fixture_rows()
    del rows[width]
    with pytest.raises(ValueError, match='partition'):
        summarize_tiles(rows, window, 128, width)


def test_unknown_or_wrong_source_mass_is_rejected():
    window, rows, width = fixture_rows()
    bad = copy.deepcopy(rows[0])
    bad['trace']['mass']['unknown'] = 1
    with pytest.raises(ValueError, match='Invalid'):
        check_tile(bad, window, 128, 0, width)
    bad = copy.deepcopy(rows[0])
    bad['trace']['source_cells'][0]['bits'] -= 1
    with pytest.raises(ValueError, match='Invalid'):
        check_tile(bad, window, 128, 0, width)


def test_saved_observation_mismatch_is_rejected():
    window, rows, width = fixture_rows()
    window['counts'][128] = 1
    with pytest.raises(ValueError, match='saved B24'):
        summarize_tiles(rows, window, 128, width)


def test_tile_width_must_partition_cell():
    with pytest.raises(ValueError, match='divide'):
        list(tile_offsets(10))
