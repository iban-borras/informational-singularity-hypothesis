import copy
from pathlib import Path
from unittest.mock import patch
import unittest
import hsi_v2_b_context_forecast_completion as s


def reference():
    cells={}
    for bank in ('old','new'):
        for c in (1,2):
            for d in (22,23,24):
                key=f'{bank}:copy{c}:{d}'
                cells[key]=dict(batches=[dict(quality=not(key in s.REPLACE and b==0),constant='1/7') for b in range(2)],sites=4)
                if d!=22:cells[key].update(target_original_computed=False,development=f'{bank}:copy{c}:22',coverage=dict(seen_path_sites=4,seen_content_sites=4))
    return dict(cells=cells,cohorts=12,status='preparation-insufficient',target_original_scores_computed=0)


class Tests(unittest.TestCase):
    def test_reject_domain_failure_and_truth_corruption(self):
        f=reference();s.check_reference(f)
        for change in (lambda x:x['cells'].pop('new:copy2:24'),lambda x:x['cells']['old:copy1:23']['batches'][0].update(quality=True),
                       lambda x:x['cells']['old:copy2:23'].update(original='1/2'),lambda x:x.update(target_original_scores_computed=1)):
            bad=copy.deepcopy(f);change(bad)
            with self.assertRaises(Exception):s.check_reference(bad)

    def test_whole_cohort_replacement_and_no_truth_access(self):
        f=reference();before=copy.deepcopy(f);saved={};calls=[]
        class Budget:
            folder=s.BASE/'synthetic-not-written'
            guard=lambda self:None
            progress=lambda *args:None
            begin=lambda *args:None
            save=lambda self,name,obj:saved.update({name:obj})
        def predict(v,a,seed,n,*args):
            calls.append((v,a,seed,n));summary=dict(quality=True)
            return dict(quality=True,rank1=False,null=dict(summary=summary),model=dict(summary=summary),scaling={},prediction='1/9')
        with patch.object(s,'inputs',return_value=(f,{k:{} for k in s.REPLACE},{k:[] for k in s.REPLACE})),patch.object(s.study,'predict',side_effect=predict):
            out=s.execute(Budget())
        self.assertEqual(f,before);self.assertEqual(out['status'],'forecasts-ready');self.assertEqual(out['target_original_scores_computed'],0)
        self.assertEqual([x[3] for x in calls],[4096]*4)
        self.assertEqual([x[2] for x in calls],[s.seed(k,b) for k in s.REPLACE for b in range(2)])
        for k,c in f['cells'].items():
            if k not in s.REPLACE:self.assertEqual(c,out['cells'][k])
        self.assertEqual(out['attempts'],32768);self.assertEqual(len(saved),15)
        for k in s.REPLACE:
            bank,region,d=k.split(':')
            for b in (0,1):self.assertNotEqual(s.seed(k,b),s.study.seed(bank,region,int(d),b))


if __name__=='__main__':unittest.main()
