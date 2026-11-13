from copy import deepcopy
from itertools import combinations
import re
import unittest
from unittest.mock import patch

from v2.predictive_growth import cut_response_state as state


def literal_tokens(text):
    return [(char, pos if char in '()' else None) for pos, char in enumerate(text)]


def literal_h(word, geometry):
    """Tiny independent character/regex oracle, with original delimiter labels."""
    outer, inner, overlap = geometry
    output, events, schedule, pos = [], [], [], 0
    while pos < len(word):
        end = min(pos + outer, len(word))
        cut = end - pos
        if cut == outer:
            depth, last = 0, 0
            for offset, (char, _) in enumerate(word[pos:end], 1):
                depth += int(char == '(') - int(char == ')')
                if depth == 0:
                    last = offset
            cut = last or cut
        local = 0
        while local < cut:
            stop = min(local + inner, cut)
            chunk = word[pos + local:pos + stop]
            text = ''.join(char for char, _ in chunk)
            full, pending, cursor = [], [], 0
            for match in re.finditer(r'\(([01]+)\)', text):
                full.extend(chunk[cursor:match.start()])
                value = int('0' not in match[1])
                event = dict(block=pos, chunk=local, start=pos + local + match.start(),
                             stop=pos + local + match.end(), open=chunk[match.start()][1],
                             close=chunk[match.end() - 1][1], values=[value], kept=True)
                pending.append((event, len(full)))
                full.append((str(value), None))
                cursor = match.end()
            full.extend(chunk[cursor:])
            drop = overlap if local and len(full) > overlap else 0
            for event, offset in pending:
                event['kept'] = offset >= drop
                events.append(event)
            schedule.append([pos, end, pos + cut, pos + local, pos + stop, drop,
                             len(output), len(output) + len(full) - drop])
            output.extend(full[drop:])
            local = stop - overlap if stop < cut else stop
        pos += cut
    return output, events, schedule


def concrete_text(tokens):
    return ''.join(char for char, _ in tokens)


def exact_text(tokens):
    output = []
    for token in tokens:
        if token[0] == 'p':
            output.append(token[1])
        else:
            assert token[2] == token[3] and token[2] in (0, token[1])
            output.append(('0' if token[2] else '1') * token[1])
    return ''.join(output)


class CutResponseStateTests(unittest.TestCase):
    def test_from_text_halos_and_arbitrary_syntax(self):
        text = ')010110('
        self.assertEqual(state.from_text(text), [
            ['p', ')', 0], ['r', 6, 3, 3], ['p', '(', 7],
        ])
        self.assertEqual(state.from_text('010110', 1), [
            ['r', 1, 1, 1], ['r', 4, 1, 1], ['r', 1, 1, 1],
        ])
        for word in ('', '0', '01', '010', '0110', '(())', '0)(1'):
            with self.subTest(word=word):
                self.assertEqual(exact_text(state.from_text(word, 2)), word)
                self.assertEqual(exact_text(state.from_text(word, -1)), word)

    def test_normalization_preserves_mixed_and_uncertain_boundaries(self):
        original = [['r', 2, 0, 0], ['r', 3, 0, 0], ['r', 1, 1, 1],
                    ['r', 2, 1, 1], ['r', 2, 1, 1], ['r', 1, 0, 1]]
        saved = deepcopy(original)
        result = state.normalize(original)
        self.assertEqual(result, [['r', 5, 0, 0], *original[2:]])
        self.assertEqual(original, saved)
        self.assertEqual(state.size(result), 11)
        self.assertEqual(state.zero_bounds(result), (3, 4))

    def test_codec_vectors_and_roundtrip(self):
        self.assertEqual(state.encode([]), state.MAGIC + b'\x00')
        self.assertEqual(state.encode([['p', '(', 0]]), state.MAGIC + b'\x01\x00\x00')
        self.assertEqual(state.encode([['r', 3, 1, 1]]), state.MAGIC + b'\x01\x02\x03\x01\x01')
        for forest in ([], state.from_text(')(001011(', 1),
                       [['p', ')', (1 << 64) - 1], ['r', 7, 1, 6]]):
            with self.subTest(forest=forest):
                packed = state.encode(forest)
                self.assertEqual(state.decode(packed), forest)
                self.assertEqual(state.encode(state.decode(packed)), packed)

    def test_codec_rejects_truncation_overflow_and_noncanonical_bytes(self):
        data = state.encode([['p', '(', 128], ['r', 5, 2, 4]])
        for length in range(len(data)):
            with self.subTest(length=length), self.assertRaises(ValueError):
                state.decode(data[:length])
        invalid = [
            data + b'\x00', b'BADMAGIC\x00', state.MAGIC + b'\x80\x00',
            state.MAGIC + b'\x01\x03', state.MAGIC + b'\x01\x02\x00\x00\x00',
            state.MAGIC + b'\x01\x02\x02\x02\x01',
            state.MAGIC + b'\x01\x00' + b'\xff' * 9 + b'\x02',
            state.MAGIC + b'\x02' + b'\x02\x01\x00\x00' * 2,
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                state.decode(item)

    def test_invalid_tokens_and_arguments(self):
        for value in ((), [()], [['r', True, 0, 0]], [['r', 0, 0, 0]],
                      [['r', 2, 2, 1]], [['r', 2, 0, 3]], [['r', 2, -1, 0]],
                      [['p', 'x', 0]], [['p', '(', False]], [['p', ')', 1 << 64]],
                      [['r', 1, 0, 0, 0]]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                state.encode(value)
        for text, halo in (('x', 0), (' 0', 0), ('0', True), ('0', 3), (None, 0)):
            with self.subTest(text=text, halo=halo), self.assertRaises(ValueError):
                state.from_text(text, halo)
        for geometry in ((0, 8, 4), (20, 4, 4), (20, 4, 0), (True, 8, 4), (20, 8)):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                state.hybrid([], geometry)

    def test_lossless_state_matches_literal_multiple_passes(self):
        words = ('', '11001', '()', '(())', '((0))', '(1(0)11)',
                 '(0)(0)00', '(0)((0))', ')(01)(1)((')
        geometries = ((20, 8, 4), (20, 6, 4), (5, 4, 1), (1, 3, 1))
        for word in words:
            for geometry in geometries:
                with self.subTest(word=word, geometry=geometry):
                    predicted, literal = state.from_text(word, -1), literal_tokens(word)
                    for _ in range(3):
                        predicted, events, schedule = state.hybrid(predicted, geometry)
                        literal, truth_events, truth_schedule = literal_h(literal, geometry)
                        self.assertEqual(exact_text(predicted), concrete_text(literal))
                        self.assertEqual(events, truth_events)
                        self.assertEqual(schedule, truth_schedule)
                        self.assertEqual(state.bracket_trace(predicted), [
                            [i, char, label] for i, (char, label) in enumerate(literal) if char in '()'
                        ])

    def test_counterexample_and_halo_resolution(self):
        words = ('(111(11)0011)', '(111(11)0110)')
        self.assertEqual(state.from_text(words[0]), state.from_text(words[1]))
        coarse = state.from_text(words[0])
        coarse, _, _ = state.hybrid(coarse, (20, 8, 4))
        coarse, events, _ = state.hybrid(coarse, (20, 8, 4))
        self.assertEqual(events[-1]['values'], [0, 1])
        self.assertEqual(state.zero_bounds(coarse), (0, 1))
        for word, value in zip(words, (1, 0)):
            refined = state.from_text(word, 1)
            refined, _, _ = state.hybrid(refined, (20, 8, 4))
            refined, events, _ = state.hybrid(refined, (20, 8, 4))
            self.assertEqual(events[-1]['values'], [value])

    def test_encloses_every_assignment_of_mixed_run(self):
        abstract = state.from_text('(111(11)0011)')
        states, predictions = [], []
        for _ in range(2):
            abstract, events, schedule = state.hybrid(abstract, (20, 8, 4))
            states.append(abstract)
            predictions.append((events, schedule))
        for zero_positions in combinations(range(4), 2):
            run = ''.join('0' if i in zero_positions else '1' for i in range(4))
            concrete = literal_tokens('(111(11)' + run + ')')
            for predicted, (events, schedule) in zip(states, predictions):
                concrete, actual_events, actual_schedule = literal_h(concrete, (20, 8, 4))
                self.assertEqual(actual_schedule, schedule)
                self.assertEqual(state.size(predicted), len(concrete))
                low, high = state.zero_bounds(predicted)
                self.assertLessEqual(low, concrete_text(concrete).count('0'))
                self.assertLessEqual(concrete_text(concrete).count('0'), high)
                self.assertEqual(len(events), len(actual_events))
                for event, actual in zip(events, actual_events):
                    self.assertIn(actual['values'][0], event['values'])
                    self.assertEqual({k: v for k, v in event.items() if k != 'values'},
                                     {k: v for k, v in actual.items() if k != 'values'})

    def test_orphans_duplicates_and_trimmed_events(self):
        output, _, _ = state.hybrid(state.from_text('(0)(0)00'), (20, 6, 4))
        self.assertEqual(state.bracket_trace(output), [[2, ')', 2]])
        output, _, _ = state.hybrid(state.from_text('(0)((0))'), (20, 6, 4))
        self.assertEqual(sum(row[2] == 3 for row in state.bracket_trace(output)), 2)
        _, events, _ = state.hybrid(state.from_text('(111(11)0011)'), (20, 8, 4))
        self.assertTrue(any(not event['kept'] for event in events))
        self.assertEqual([event['start'] for event in events], [4, 4])

    def test_post_prune_threshold_is_strict(self):
        for word, geometry, expected_drop in (
            ('(0)(0)0', (20, 6, 4), 0),   # post-prune size 3 < overlap 4
            ('(0)(0)00', (20, 6, 4), 0),  # post-prune size 4 == overlap 4
            ('(111(11)0011)', (20, 8, 4), 4),  # size 5 > overlap 4
        ):
            _, _, schedule = state.hybrid(state.from_text(word), geometry)
            self.assertEqual(schedule[1][5], expected_drop)

    def test_guard_no_mutation_and_resource_growth_stop(self):
        source = state.from_text('(0)((0))')
        saved, calls = deepcopy(source), []
        output, _, schedule = state.hybrid(source, (20, 6, 5), lambda: calls.append(1))
        self.assertEqual(len(calls), len(schedule))
        self.assertEqual(state.size(output), 12)
        self.assertEqual(source, saved)
        with patch.object(state, 'MAX_CHARS', 8), self.assertRaises(state.ResourceLimit):
            state.hybrid(source, (20, 6, 5))
        with patch.object(state, 'MAX_CHARS', 1), self.assertRaises(state.ResourceLimit):
            state.from_text('00')
        with patch.object(state, 'MAX_TOKENS', 1), self.assertRaises(state.ResourceLimit):
            state.from_text('()')
        with patch.object(state, 'MAX_BYTES', 8):
            with self.assertRaises(state.ResourceLimit):
                state.encode([])
            with self.assertRaises(state.ResourceLimit):
                state.decode(state.MAGIC + b'\x00')
        def abort():
            raise RuntimeError('guard-stop')
        with self.assertRaisesRegex(RuntimeError, 'guard-stop'):
            state.hybrid(source, (20, 6, 5), abort)
        self.assertEqual(source, saved)


if __name__ == '__main__':
    unittest.main()
