import unittest
from v2.predictive_growth import mask_support_windows as s


class Tests(unittest.TestCase):
    def test_plan_fixed_disjoint(self):
        p=s.plan(22,4096,'A',width=64,strata=4)
        self.assertEqual(p,s.plan(22,4096,'A',width=64,strata=4))
        self.assertTrue(all(r['stop']-r['start']==64 for r in p))
        self.assertTrue(all(a['stop']<=b['start'] for a,b in zip(p,p[1:])))
        with self.assertRaises(ValueError):s.plan(22,20,'A',width=64,strata=4)

    def test_finite_and_boundary(self):
        r=s.scan(')00(0011(01)10)((')
        self.assertEqual([(x['rank'],x['bits'],x['ones']) for x in r['groups']],[(2,8,4)])
        self.assertEqual(r['coverage']['left_boundary_closings'],1)
        self.assertEqual(r['coverage']['right_boundary_opens'],2)

    def test_blocked_not_depth(self):
        r=s.scan('(00000000())((00000000))')
        self.assertEqual(r['coverage']['blocked-rank0'],2)
        self.assertEqual([g['word'] for g in r['groups']],['((00000000))'])

    def test_caps_and_invalid(self):
        self.assertEqual(s.scan('((0))')['groups'],[])
        self.assertEqual(s.scan('('+'0'*1024+'(0))')['groups'],[])
        with self.assertRaises(ValueError):s.scan('(x)')

    def test_distinct_text_not_duplicate(self):
        a='(0011(01)10)';b='(0101(01)10)'
        w=dict(depth=22,start=0,scan=s.scan(a+b))
        r=s.summarize([w,w])
        self.assertEqual((r['nontrivial_classes'],r['equal_ones_nontrivial_classes'],r['duplicate_coordinates']),(1,1,2))
        self.assertEqual(len(r['occurrences']),2)


if __name__=='__main__':unittest.main()
