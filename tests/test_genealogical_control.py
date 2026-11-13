"""B6eg development tests use <=4 slots; eight-slot metacontrol excluded."""
import unittest
from fractions import Fraction
from v2.predictive_growth import genealogical_control as g


class GenealogicalControlTests(unittest.TestCase):
    def test_transitive_classes(self):
        self.assertEqual(g.classes(4,[(0,2),(2,3)]),[(0,2,3),(1,)])
        self.assertTrue(g.compatible((0,1,0,0),[(0,2),(2,3)],{}))
        self.assertFalse(g.compatible((0,1,0,1),[(0,2),(2,3)],{}))

    def test_anchor_separate(self):
        self.assertTrue(g.compatible((1,0),[],{0:1}))
        self.assertFalse(g.compatible((1,0),[],{0:0}))
        self.assertEqual(g.classes(2,[]),[(0,),(1,)])

    def test_gates_distinct(self):
        a=[(0,1),(1,0)]
        self.assertEqual(g.gate(a,[Fraction(0),Fraction(1)],a[0]),'viable')
        self.assertEqual(g.gate(a,[Fraction(0)]*2,a[0]),'score-constant')
        self.assertEqual(g.gate(a[:1],[Fraction(0)],a[0]),'locked')
        self.assertEqual(g.gate([],[],a[0]),'invalid-empty')
        self.assertEqual(g.gate(a,[Fraction(0)]*2,(0,0)),'invalid-observed-outside')
        self.assertEqual(g.gate(a,[None]*2,a[0]),'invalid-score-support')
        self.assertEqual(g.gate(a,[Fraction(0)]*2,a[0],True),'unresolved')

    def test_small_filter_and_duplicate(self):
        records=[dict(assignment=list(a),observations=[dict(lag=1,same=dict(numerator=v,denominator=1))])
                 for a,v in [((0,1),0),((1,0),1)]]
        level=dict(name='dev',relations=[],anchors={0:0})
        r=g.filter_level(records,level,(0,1))
        self.assertEqual((r['feasible'],r['gate']),(1,'locked'))
        with self.assertRaises(ValueError):g.filter_level(records*2,level,(0,1))

    def test_bad_domains(self):
        with self.assertRaises(ValueError):g.classes(2,[(0,2)])
        with self.assertRaises(ValueError):g.compatible((0,1),[],{2:0})
        with self.assertRaises(ValueError):g.compatible((0,2),[],{})


if __name__=='__main__':unittest.main()
