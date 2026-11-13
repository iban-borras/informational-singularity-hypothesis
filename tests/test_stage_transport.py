from v2.predictive_growth.stage_transport import from_counts, next_stages, project, region_densities
from hsi_v2_b_frame_order_ablation import forecast_counts
from v2.predictive_growth.historical_rope import Rope


def test_piecewise_transport_preserves_exact_small_bits():
    source = [0, 1, 1, 0, 1]
    a = from_counts(len(source), source)
    b = project((a, 0, a, 1), 32)
    assert b.length == 12
    assert list(b.densities) == source+[0]+source+[1]
    assert region_densities(b, 1, 11, 10) == [1, 1, 0, 1, 0, 0, 1, 1, 0, 1]


def test_stage_recurrence_exact_when_every_bit_is_retained():
    words = ('010', '11', '0')
    previous = tuple(from_counts(len(word), [int(bit) for bit in word]) for word in words)
    next_rows = next_stages(previous, 100)
    for j, profile in enumerate(next_rows):
        expected = words[min(j, 2)]+'0'
        expected += ''.join(words[q]+'01' for q in range(j, 3))
        expected += '01'*(j+1)
        assert profile.length == len(expected)
        assert profile.densities == tuple(int(bit) for bit in expected)


def test_frame_reordering_preserves_totals_but_changes_position():
    rope = Rope()
    base = rope.text('01')
    frames = [rope.text('(000)1'), rope.text('(111)0')]
    ordered, a = forecast_counts(rope, base, frames, [0, 1], 2, 8)
    reversed_root, b = forecast_counts(rope, base, frames, [1, 0], 2, 8)
    assert rope.nodes[ordered].bits == rope.nodes[reversed_root].bits
    assert rope.nodes[ordered].ones == rope.nodes[reversed_root].ones
    assert a != b
