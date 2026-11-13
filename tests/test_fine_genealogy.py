from v2.predictive_growth.fine_genealogy import (
    haar_energy, historical_frame_edges, nearest_distance, seam_positions,
    trace_hybrid,
)
from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass
from hsi_v2_b_fine_genealogy import analyse


def test_traced_pass_matches_existing_hybrid():
    for source in ('(01)(11)0(0)11', '0)1((01)00(11)1', '(01)' * 19):
        rope = Rope()
        root = rope.text(source)
        traced, changed, chunks, blocks = trace_hybrid(
            rope, root, 137, ram_chars=18, max_chunk=9, overlap=2)
        original, expected_changed, expected_blocks = legacy_hybrid_pass(
            rope, root, ram_chars=18, max_chunk=9, overlap=2)
        assert rope.expand(traced) == rope.expand(original)
        assert changed == expected_changed
        assert len(blocks) == len(expected_blocks)
        assert [row['regex_chunks'] for row in blocks] == [
            row['regex_chunks'] for row in expected_blocks]
        assert chunks[0]['output_bits'][0] == 137
        assert chunks[-1]['output_bits'][1] == 137 + rope.nodes[traced].bits


def test_exact_frame_geometry_and_seams():
    assert historical_frame_edges(7, [{'output_bits': 4}, {'output_bits': 2}]) == [0, 8, 17, 21]
    rows = [{'output_bits': [10, 15]}, {'output_bits': [15, 18]},
            {'output_bits': [18, 18]}, {'output_bits': [18, 20]}]
    assert seam_positions(rows) == [15]
    assert nearest_distance(16, [7, 15, 30]) == 1
    assert nearest_distance(16, []) is None


def test_haar_energy_flat_and_step():
    flat = [100] * 256
    assert all(value == 0 for value in haar_energy(flat).values())
    step = [100] * 128 + [200] * 128
    energy = haar_energy(step)
    assert energy['2'] == 0
    assert energy['256'] > 0


def test_seam_jump_excludes_crossing_cell():
    counts = [0] * 256
    counts[129:] = [1048576] * 127
    window = {'window': 0, 'start': 0, 'stop': 256 * 1048576}
    edges = [0, 256 * 1048576]
    chunks = [{'output_bits': [0, 128 * 1048576 + 5]},
              {'output_bits': [128 * 1048576 + 5, 256 * 1048576]}]
    _, _, reports = analyse([window], [counts], edges, chunks, [])
    assert reports[0]['regex_chunk_two_cell_jumps'] == [
        {'position': 128 * 1048576 + 5, 'jump': 1.0}]
