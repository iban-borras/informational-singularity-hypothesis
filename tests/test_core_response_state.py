from copy import deepcopy
import unittest
from unittest.mock import patch

from v2.predictive_growth import core_response_state as state


def payload(bits):
    size = (len(bits) + 7) // 8
    return state.MAGIC + int(bits.ljust(8 * size, '0'), 2).to_bytes(size, 'big')


class CoreResponseStateTests(unittest.TestCase):
    def test_parse_preorder_and_normalize_without_mutation(self):
        forest = state.parse_context('11(A01)((B))0', {'A': 1, 'B': 2})
        self.assertEqual(forest, [
            ['run', 1], ['group', 0, [['clock', 1], ['run', 0]]],
            ['group', 1, [['group', 2, [['clock', 2]]]]], ['run', 0],
        ])
        self.assertEqual(state.alive(forest), [0, 1, 2])
        self.assertEqual(state.node_count(forest), 8)
        raw = [['run', 1], ['run', 0], ['group', 9, [['run', 1], ['run', 1]]]]
        saved = deepcopy(raw)
        self.assertEqual(state.normalize(raw), [['run', 0], ['group', 9, [['run', 1]]]])
        self.assertEqual(raw, saved)

    def test_canonical_roundtrip_and_cost(self):
        for template, heights in [
            ('', {}), ('01101', {}), ('A', {'A': 9}),
            ('(A)((B))', {'A': 1, 'B': 2}), ('((1)0(111))', {}),
        ]:
            with self.subTest(template=template):
                forest = state.parse_context(template, heights)
                data = state.encode(forest)
                self.assertEqual(state.decode(data), forest)
                self.assertEqual(state.encode(state.decode(data)), data)
                self.assertLessEqual(8 * len(data) - 7, state.logical_bits(forest))
                self.assertLessEqual(state.logical_bits(forest), 8 * len(data))

    def test_fixed_codec_vectors(self):
        self.assertEqual(state.encode([]), state.MAGIC + b'\x80')
        self.assertEqual(state.encode([['run', 1]]), state.MAGIC + b'\x40')
        self.assertEqual(state.encode([['run', 0]]), state.MAGIC + b'\x48')
        self.assertEqual(state.encode([['clock', 1]]), state.MAGIC + b'\x54')
        self.assertEqual(state.encode([['group', 0, [['run', 1]]]]), payload('01011101000'))
        self.assertEqual(state.logical_bits([]), 65)
        self.assertEqual(state.logical_bits([['clock', 1]]), 70)

    def test_large_clock_and_label_and_no_mutation(self):
        forest = [['group', (1 << 180) + 7, [['clock', (1 << 200) + 1]]]]
        saved = deepcopy(forest)
        self.assertEqual(state.decode(state.encode(forest)), forest)
        advanced, events = state.advance(forest)
        self.assertEqual(advanced[0][2], [['clock', 1 << 200]])
        self.assertEqual(events, [])
        self.assertEqual(forest, saved)

    def test_clock_and_parent_wait_separate_steps(self):
        forest = state.parse_context('((A)1)', {'A': 1})
        one, events = state.advance(forest)
        self.assertEqual(events, [])
        self.assertEqual(state.alive(one), [0, 1])
        two, events = state.advance(one)
        self.assertEqual(events, [{'id': 1, 'value': 0}])
        self.assertEqual(two, [['group', 0, [['run', 0]]]])
        three, events = state.advance(two)
        self.assertEqual(events, [{'id': 0, 'value': 0}])
        self.assertEqual(three, [['run', 0]])
        self.assertEqual(state.advance(three), (three, []))

    def test_parallel_group_events_and_run_merging(self):
        forest = state.parse_context('1(111)(01)A', {'A': 1})
        self.assertEqual(state.advance(forest), (
            [['run', 0]], [{'id': 0, 'value': 1}, {'id': 1, 'value': 0}],
        ))

    def test_active_context_witness(self):
        observed = []
        for heights in ({'A': 1, 'B': 2}, {'A': 2, 'B': 1}):
            forest = state.parse_context('(A)((B))', heights)
            times = {}
            for step in range(1, 5):
                forest, events = state.advance(forest)
                times.update((event['id'], step) for event in events)
                if step == 3:
                    observed.append(state.alive(forest))
            self.assertEqual([times[i] for i in range(3)],
                             [2, 4, 3] if heights['A'] == 1 else [3, 3, 2])
        self.assertEqual(observed, [[1], []])

    def test_descriptor_collisions_are_deliberate(self):
        self.assertEqual(state.parse_context('(011A)', {'A': 1}),
                         state.parse_context('(10A)', {'A': 1}))
        # C(0,0) and C(1,1) both supply height 1; type/length is not retained.
        self.assertEqual(state.parse_context('(A)', {'A': 1}),
                         [['group', 0, [['clock', 1]]]])

    def test_rejected_templates(self):
        for template, heights in [
            ('()', {}), ('(())', {}), ('(()0)', {}), ('(', {}), (')', {}),
            ('(A', {'A': 1}), ('A)', {'A': 1}), ('A', {}), ('C', {}),
            (' A', {'A': 1}), ('\u25a1', {}), ('0', {'C': 1}),
            ('A', {'A': True}), ('A', {'A': 0}), ('A', {'A': 1.0}),
            (None, {}), ('0', []),
        ]:
            with self.subTest(template=template, heights=heights):
                with self.assertRaises(ValueError):
                    state.parse_context(template, heights)

    def test_rejected_states(self):
        for forest in [
            (), [()], [['run', True]], [['run', 2]], [['clock', False]],
            [['clock', 0]], [['clock', -1]], [['clock', 1.0]],
            [['group', True, [['run', 0]]]], [['group', -1, [['run', 0]]]],
            [['group', 0, []]], [['group', 0, [['group', 0, [['run', 0]]]]]],
            [['bad', 0]], [['run', 0, 1]], [['group', 0, ()]],
            [['clock', 1 << state.MAX_INTEGER_BITS]],
            [['group', state.MAX_INTEGER, [['run', 1]]]],
        ]:
            for operation in (state.encode, state.advance, state.alive, state.node_count):
                with self.subTest(forest=forest, operation=operation.__name__):
                    with self.assertRaises(ValueError):
                        operation(forest)

    def test_strict_decode(self):
        valid = state.encode(state.parse_context('(A)((B))', {'A': 7, 'B': 9}))
        for size in range(len(valid)):
            with self.subTest(truncated_size=size):
                with self.assertRaises(ValueError):
                    state.decode(valid[:size])
        for data in (valid + b'\x00', b'BADMAGIC' + valid[8:], bytearray(valid),
                     state.encode([])[:-1] + b'\x81'):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    state.decode(data)
        for bits in (
            '0110000',                       # Two adjacent run-one nodes.
            '0101111',                       # A group with no children.
            '0111110100011101000',           # Two groups both labelled zero.
            '01010' + '0' * 256 + '1',       # Oversized clock gamma integer.
        ):
            with self.subTest(bits=bits):
                with self.assertRaises(ValueError):
                    state.decode(payload(bits))

    def test_explicit_resource_limits(self):
        template = '(' * state.MAX_DEPTH + '1' + ')' * state.MAX_DEPTH
        forest = state.parse_context(template, {})
        self.assertEqual(state.decode(state.encode(forest)), forest)
        with self.assertRaises(ValueError):
            state.parse_context('(' + template + ')', {})
        with patch.object(state, 'MAX_NODES', 2):
            self.assertEqual(state.parse_context('11111', {}), [['run', 1]])
            with self.assertRaises(ValueError):
                state.parse_context('AAA', {'A': 1})
            with self.assertRaises(ValueError):
                state.decode(payload('00100101101101'))  # Three clock-one nodes.
        with patch.object(state, 'MAX_TEMPLATE_CHARS', 2):
            with self.assertRaises(ValueError):
                state.parse_context('111', {})
        with patch.object(state, 'MAX_BYTES', 8):
            with self.assertRaises(ValueError):
                state.encode([])
            with self.assertRaises(ValueError):
                state.decode(state.MAGIC + b'\x80')


if __name__ == '__main__':
    unittest.main()
