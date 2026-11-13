"""Only development n<=3; never execute B6ee reserved targets here."""
import unittest
from v2.predictive_growth import profile_derivation as d
from v2.predictive_growth.block_probe import Blocks
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.seam_global_context_validation import literal_counts
from v2.predictive_growth import operation_state_graph as graph
from hsi_v2_b_profile_derivation import exact_pair


class ProfileDerivationTests(unittest.TestCase):
    def test_development_controls(self):
        for n in range(4):
            for q, decay in d.POLICIES:
                prediction = d.predicted(n, q, decay)
                for reducer in ('and', 'xor'):
                    word, frame = d.literal_source(n, q, decay, reducer)
                    d.compare(literal_counts(word)['ranks'], prediction['snapshot'])
                    for expected in prediction['frames']:
                        d.compare(literal_counts(frame)['ranks'], expected)
                        frame = d.prune_literal(frame, reducer)

    def test_simultaneous_and_nonempty(self):
        self.assertEqual(d.prune_literal('((11)0)(01)'), '(10)0')
        self.assertEqual(d.prune_literal('((11)0)(01)', 'xor'), '(00)1')
        self.assertEqual(d.prune_literal('()'), '()')

    def test_physical_multiplicity(self):
        b = Blocks()
        g = b.wrap(b.zero)
        root = b.concat(g, g, b.wrap(g))
        self.assertEqual(d.block_profile(b, root), {'1': 3, '2': 1})

    def test_legacy_builder_development(self):
        for n in range(4):
            b, frame = frame_after_prefix(n)
            for expected in d.predicted(n)['frames']:
                d.compare(d.block_profile(b, frame), expected)
                d.compare(literal_counts(b.expand(frame))['ranks'], expected)
                frame = b.prune(frame)

    def test_falsification_and_domains(self):
        with self.assertRaises(ValueError):
            d.compare({'1': 2}, {'1': 3})
        with self.assertRaises(ValueError):
            d.literal_source(9)
        with self.assertRaises(ValueError):
            d.diagonal(2, 9)

    def test_small_boundary(self):
        self.assertEqual(d.predicted(0)['frames'], [{'1': 1}, {}])
        self.assertEqual(d.predicted(1)['frames'][1], {'1': 1})
        self.assertEqual(d.predicted(2)['frames'][1], {'1': 1, '2': 1})
        self.assertEqual(d.predicted(3)['frames'][1], {'1': 3, '2': 1, '3': 1})

    def test_exact_binding_separate_arenas_and_tamper(self):
        class Budget:
            guard = staticmethod(lambda: None)
            save = staticmethod(lambda name, obj: None)
        def build(bits, reverse):
            g = graph.Graph()
            g.add(graph.RUN, (37, 0))  # Unreachable IDs must not leak into the decoder arena.
            nodes = [g.add(graph.RUN, (1, int(bit))) for bit in bits]
            g.root = g.cat(nodes[0], g.cat(nodes[1], nodes[2])) if reverse else g.cat(g.cat(nodes[0], nodes[1]), nodes[2])
            return g
        self.assertEqual(exact_pair(build('010', False), build('010', True), 'fixture', Budget())['status'], 'equal')
        with self.assertRaises(ValueError):
            exact_pair(build('010', False), build('011', True), 'tamper', Budget())


if __name__ == '__main__':
    unittest.main()
