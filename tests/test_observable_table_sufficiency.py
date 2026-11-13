import copy
from itertools import permutations
from math import factorial,prod
import unittest
from tests.test_context_prediction_preparation import toy
from v2.predictive_growth import observable_table_sufficiency as s
from v2.predictive_growth import context_prediction_preparation as original


class Tests(unittest.TestCase):
    def test_all_recipes_and_orientation_and_table_multiplicity(self):
        for reverse in (False,True):
            v=toy()
            if reverse:v['weights'].reverse()
            self.assertTrue(s.certify(v)['complete']);bytable={}
            for recipe in set(permutations([0,0,1,1])):
                table,bins=s.table_bins(v,recipe);self.assertEqual(bins,original.count_join(v,recipe));self.assertEqual(bins,original.count_pairs(recipe,original.compile_pairs(v),1))
                key=tuple(map(tuple,table));bytable.setdefault(key,[]).append((recipe,bins,original.score(bins)))
            for table,records in bytable.items():
                count=prod(factorial(sum(row))//prod(factorial(x) for x in row) for row in table)
                self.assertEqual(len(records),count);self.assertTrue(all(r[1:]==records[0][1:] for r in records))
            self.assertTrue(all(records[0][2] is not None for records in bytable.values()))

    def test_missing_edge_is_only_failed_sufficient_test(self):
        v=toy();v['adjacency'][0][2]=v['adjacency'][2][0]=False
        r=s.certify(v);self.assertFalse(r['complete']);self.assertEqual(r['blocks'][0]['first_excluded'],[0,2]);self.assertEqual(r['blocks'][0]['excluded_pairs'],1)
        self.assertFalse(r['sensitivity_demonstrated'])
        v['adjacency']=[[False]*4 for _ in range(4)]
        self.assertFalse(s.certify(v)['complete'])
        for recipe in set(permutations([0,0,1,1])):self.assertIsNone(original.score(original.count_join(v,recipe)))

    def test_same_path_edges_irrelevant_and_absent_path(self):
        v=toy();v['adjacency'][0][1]=v['adjacency'][1][0]=False
        self.assertTrue(s.certify(v)['complete'])
        v['site_paths']=[0]*4;r=s.certify(v);self.assertTrue(r['complete']);self.assertEqual(r['blocks'][0]['possible_pairs'],0)
        self.assertEqual(s.table_bins(v,[0,0,1,1])[1],[0,0]);self.assertIsNone(original.score([0,0]))
        with self.assertRaises(ValueError):s.table_bins(v,[0,0,0,1])


if __name__=='__main__':unittest.main()
