"""Development fixtures with four origins total; main eight-origin bank excluded."""
import unittest
from v2.predictive_growth import coherent_arrangement as c
from v2.predictive_growth.seam_global_context_validation import literal_counts


class CoherentArrangementTests(unittest.TestCase):
    def test_shape_and_paths(self):
        word, sites = c.construct((1,1), 2, c.original(2))
        cert = c.certify(word, sites)
        self.assertEqual({str(k):v for k,v in cert['ranks'].items()}, literal_counts(word)['ranks'])
        self.assertEqual(len(set(cert['paths'].values())), 2)
        self.assertEqual(c.mask(c.MODULES[0]), c.mask(c.MODULES[1]))

    def test_origin_not_text_identity(self):
        word, sites = c.construct((1,1), 1, (0,0,0,0))
        c.certify(word, sites)
        edges, _ = c.edge_support(sites)
        self.assertEqual(len(edges), 2)  # Equal text, distinct origins still eligible.

    def test_coherent_small_orbit_and_repetition(self):
        a, b = c.run_case((1,1),1), c.run_case((1,1),4)
        self.assertEqual(a['feasible'],4)
        self.assertEqual(a['spectrum'],b['spectrum'])
        for x,y in zip(a['records'],b['records']):
            for u,v in zip(x['observations'],y['observations']):
                self.assertEqual(u['cells'],v['cells'])
                self.assertEqual([4*n for n in u['physical_cells']],v['physical_cells'])
                self.assertEqual(u['same'],v['same'])

    def test_locked_is_not_insensitivity(self):
        a = c.run_case((1,2),1)
        self.assertEqual(a['feasible'],1)
        self.assertEqual(a['status'],'locked-singleton')

    def test_incoherent_copy_rejected(self):
        word, sites = c.construct((1,1),2,c.original(2))
        picks = [s for s in sites if s['copy']==1 and s['context']==0]
        chars = list(word)
        for s in picks:
            chars[s['start']:s['stop']] = c.MODULES[1-s['origin']]
        bad = ''.join(chars)
        self.assertEqual(c.mask(word),c.mask(bad))
        self.assertEqual(sorted(word[s['start']:s['stop']] for s in sites),sorted(bad[s['start']:s['stop']] for s in sites))
        with self.assertRaisesRegex(ValueError,'Incoherent'):
            c.certify(bad,sites)

    def test_lag_precedes_exclusion_and_support_is_oriented(self):
        _,sites = c.construct((2,1),1,c.original(2))
        edges,omitted = c.edge_support(sites)
        self.assertIn((0,1,0,1),edges)
        self.assertIn((0,1,1,0),edges)
        self.assertEqual(omitted[0,2],1)
        self.assertNotIn((0,2,0,0),edges)

    def test_empty_denominator_is_undefined(self):
        out = c.observe({},(0,1,0,1))
        self.assertIsNone(out[0]['same'])


if __name__ == '__main__':
    unittest.main()
