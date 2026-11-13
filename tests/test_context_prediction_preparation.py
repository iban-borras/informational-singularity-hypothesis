import copy
from fractions import Fraction as F
from itertools import permutations
from math import factorial
import random
import unittest
from v2.predictive_growth import context_prediction_preparation as s


def toy():
    return dict(schema='b6dm-view-v1',contents=['a','b'],weights=[1,2],paths=[[[2,3,1,True]],[[2,3,1,True],[3,4,2,False]]],
                inventories=[dict(id=1,contents=[0,1],paths=[0,1])],site_paths=[0,0,1,1],counts=[2,2],
                adjacency=[[i!=j for j in range(4)] for i in range(4)])


def benchmark_view():
    paths=[[[j+1,j+2,j,True] for j in range(n)] for n in range(1,6)]
    inv=[dict(id=k,contents=[k%7,k%7+1],paths=[k%4,k%4+1]) for k in range(20)]
    # Unique identities can describe repeated synthetic inventory functions.
    return dict(schema='b6dm-view-v1',contents=list('abcdefgh'),weights=list(range(1,9)),paths=paths,inventories=inv,
                site_paths=[i%5 for i in range(256)],counts=[32]*8,adjacency=[[i!=j for j in range(256)] for i in range(256)])


class Tests(unittest.TestCase):
    def test_exhaustive_importance_identity(self):
        v=toy();a=[[2,1],[1,3]];total=F();weighted=F();direct=F();z_model=F();z_importance=F()
        for recipe in sorted(set(permutations([0,0,1,1]))):
            remaining=v['counts'][:];q=F(1);w=1;W=1
            for g,c in zip(v['site_paths'],recipe):
                Z=sum(n*a[g][i] for i,n in enumerate(remaining));q*=F(a[g][c]*remaining[c],Z);w*=Z;W*=a[g][c];remaining[c]-=1
            self.assertEqual(q*w,W*factorial(2)*factorial(2));total+=q
            bins=s.count_pairs(recipe,s.compile_pairs(v),1);self.assertEqual(bins,s.count_join(v,recipe))
            score=s.score(bins)
            if score is not None: weighted+=q*w*score;direct+=W*score;z_model+=W;z_importance+=q*w
        self.assertEqual(total,1);self.assertEqual(weighted/z_importance,direct/z_model)

    def test_mask_invariance_and_different_truth(self):
        w=['(0(0)0)','(00(0)00)'];p=toy()['paths'];inventories=[dict(id=1,words=w,paths=p)]
        def rows(assignment,shift=0):
            return [dict(id=f'x{i+shift}',word=w[c],context=dict(path=[dict(child={'rank':t[0]},parent={'rank':t[1]},other_max_rank=t[2],unique=t[3]) for t in p[i//2]],
                    stop_parent=dict(start=shift+10*i,stop=shift+10*i+5))) for i,c in enumerate(assignment)]
        a,b=rows([0,0,1,1]),rows([1,1,0,0],1000)
        va,vb=s.mask(a,inventories),s.mask(b,inventories)
        self.assertEqual(va,vb);self.assertNotEqual(s.score(s.count_join(va,[0,0,1,1])),s.score(s.count_join(vb,[1,1,0,0])))
        self.assertEqual(s.predict(va,[[2,1],[1,3]],123,40),s.predict(vb,[[2,1],[1,3]],123,40))
        va['target_words']=['secret']
        with self.assertRaisesRegex(ValueError,'Strict'):s.predict(va,[[2,1],[1,3]],123,1)

    def test_overlap_empty_and_corruption(self):
        v=toy();v['adjacency'][0][2]=v['adjacency'][2][0]=False
        for recipe in set(permutations([0,0,1,1])):self.assertEqual(s.count_pairs(recipe,s.compile_pairs(v),1),s.count_join(v,recipe))
        v['adjacency']=[[False]*4 for _ in range(4)]
        result=s.sample(v,[[1,1],[1,1]],4,40,False)
        self.assertEqual(result['summary']['full_support'],0);self.assertIsNone(result['summary']['mean']);self.assertFalse(result['summary']['quality'])
        v=toy();recipe,w=s.draw(v,[[2,1],[1,3]],random.Random(8))
        with self.assertRaisesRegex(ValueError,'weight'):s.check_draw(v,[[2,1],[1,3]],random.Random(8),recipe,w+1)

    def test_rank1_unseen_and_weight_dominance(self):
        v=toy();self.assertTrue(s.constant_law(v,[[2,4],[3,6]]));self.assertFalse(s.constant_law(v,[[2,4],[3,5]]))
        r=s.predict(v,[[2,4],[3,6]],4,40);self.assertEqual(r['prediction'],'0');self.assertTrue(r['rank1']);self.assertIs(r['null'],r['model'])
        a=s.fit([],v);self.assertEqual(a,[[1,1],[1,1]])
        records=[dict(recipe=[i],score='1/2',weight=str(10**20 if i==0 else 1),lost=[]) for i in range(40)]
        summary=s.summarize(records,[1],True);self.assertFalse(summary['quality']);self.assertLess(F(summary['ess']),2)

    def test_ancestry_and_purge(self):
        r=dict(source=dict(start=205,stop=207),context=dict(stop_parent=dict(start=204,stop=210)),
               ancestry=dict(anchor_depth=21,target=[3,5],parent=[2,8],route=[dict(depth=22,copy=2)],unresolved_beyond_anchor=True))
        trace=s.parent_trace(r,22,{'22':200});self.assertEqual(trace,{22:(204,210),21:(2,8)})
        self.assertEqual(s.overlaps(trace,{21:(5,9)}),[21]);self.assertEqual(s.overlaps(trace,{21:(8,9)}),[])
        bad=copy.deepcopy(r);bad['ancestry']['parent'][0]+=1
        with self.assertRaisesRegex(ValueError,'ancestry'):s.parent_trace(bad,22,{'22':200})

    def test_empty_cohorts_and_selection_guard(self):
        banks={b:{str(d):{'rows':[]} for d in (22,23,24)} for b in ('old','new')}
        catalogs={b:{'by_depth':{str(d):{'rows':[]} for d in (22,23,24)}} for b in banks}
        inv=[dict(id=1,words=['(0(0)0)','(00(0)00)'],paths=toy()['paths'])]
        def stop():raise RuntimeError('synthetic stop')
        with self.assertRaisesRegex(RuntimeError,'synthetic stop'):s.select(banks,catalogs,inv,{},stop)
        cells,graph=s.select(banks,catalogs,inv,{})
        self.assertEqual(len(cells),12);self.assertEqual(len(graph['components']),8)
        v=s.mask([],inv);s.validate(v);r=s.predict(v,[[1,1],[1,1]],3,40)
        self.assertFalse(r['quality']);self.assertIsNone(r['prediction'])

    def test_fixed_order_is_a_finite_sampling_convention(self):
        v=toy();a=[[2,1],[1,3]];reordered=copy.deepcopy(v);reordered['site_paths'].reverse()
        self.assertNotEqual(s.predict(v,a,123,40)['prediction'],s.predict(reordered,a,123,40)['prediction'])


if __name__=='__main__':unittest.main()
