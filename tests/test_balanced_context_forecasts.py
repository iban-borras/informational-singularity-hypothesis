import ast
import copy
from fractions import Fraction as F
import inspect
from itertools import permutations
from math import factorial,prod
import re
import sys
import unittest
from tests.test_context_prediction_preparation import toy
from v2.predictive_growth import balanced_context_forecasts as s


class Tests(unittest.TestCase):
    def test_exact_original_law_under_scaled_proposal(self):
        v=toy();v['adjacency']=[[False]*4 for _ in range(4)];v['adjacency'][0][2]=v['adjacency'][2][0]=True
        a=[[7,1],[2,3]];scaled,diag=s.balance(v,a);constant=prod(b**m for b,m in zip(diag['column_factors'],v['counts']))
        total=F();original_num=F();original_den=F();proposal_num=F();proposal_den=F();lost=0
        for recipe in sorted(set(permutations([0,0,1,1]))):
            left=v['counts'][:];q=F(1);weight=1;W=1
            for g,c in zip(v['site_paths'],recipe):
                z=sum(n*scaled[g][j] for j,n in enumerate(left));q*=F(scaled[g][c]*left[c],z);weight*=z;W*=a[g][c];left[c]-=1
            total+=q;self.assertEqual(q*weight,W*constant*factorial(2)**2)
            value=s.score(s.count_join(v,recipe))
            if value is None:lost+=1;continue
            original_num+=W*value;original_den+=W;proposal_num+=q*weight*value;proposal_den+=q*weight
        self.assertEqual(total,1);self.assertGreater(lost,0);self.assertEqual(original_num/original_den,proposal_num/proposal_den)

    def test_inactive_rank1_and_no_truth(self):
        v=toy();v['contents'].append('inactive');v['weights'].append(3);v['counts'].append(0)
        a=[[2,4,7],[3,6,8]];scaled,d=s.balance(v,a)
        self.assertEqual(d['column_factors'][2],1);self.assertTrue(s.original.constant_law(v,scaled));self.assertEqual(s.balance(copy.deepcopy(v),a),(scaled,d))
        bad=copy.deepcopy(v);bad['target_assignment']=[0,1,0,1]
        with self.assertRaises(Exception):s.balance(bad,a)

    def test_controlled_executor_change_and_new_streams(self):
        import hsi_v2_b_balanced_context_forecasts as p
        expected=inspect.getsource(p.preparation.execute)
        expected=re.sub(r'\b(512|1024|20480)\b',lambda m:{'512':'1024','1024':'2048','20480':'40960'}[m[0]],expected)
        expected=expected.replace("            for law in ('null','model'):","            b.save(key.replace(':','_')+f'_batch{batch}_scaling.json',result['scaling'])\n            for law in ('null','model'):")
        self.assertEqual(ast.dump(ast.parse(expected)),ast.dump(ast.parse(inspect.getsource(p.execute))))
        for bank in ('old','new'):
            for region in ('copy1','copy2'):
                for depth in (22,23,24):
                    for batch in (0,1):self.assertNotEqual(s.seed(bank,region,depth,batch),s.original.seed(bank,region,depth,batch))
        self.assertIs(s.sample,s.original.sample);self.assertIs(s.select,s.original.select)


if __name__=='__main__':unittest.main()
