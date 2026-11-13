import copy
from fractions import Fraction as F
import unittest
from v2.predictive_growth import context_prediction_evaluation as s


def forecasts():
    f=dict(status='forecasts-ready',target_original_scores_computed=0,cells={},cohorts=12,development_cohorts=4,target_cohorts=8)
    for bank in ('old','new'):
        for c in (1,2):
            for d in (22,23,24):
                key=f'{bank}:copy{c}:{d}';null=dict(quality=True,full_support=32,mean='1/2')
                b=dict(quality=True,null=null)
                if d==22:b['constant']='1/5'
                else:b.update(model=dict(quality=True,full_support=32,ess='32',max_normalized_weight='1/10',mean='11/20'),prediction='1/20',development_constant='1/5',rank1=False)
                f['cells'][key]=dict(status='qualified-development' if d==22 else 'qualified-forecast',batches=[copy.deepcopy(b),copy.deepcopy(b)])
                if d==22:f['cells'][key]['original']='7/10'
                else:f['cells'][key].update(target_original_computed=False,development=f'{bank}:copy{c}:22',coverage=dict(seen_path_sites=32,seen_content_sites=32))
    targets=sorted(k for k in f['cells'] if not k.endswith(':22'))
    f['dependency_graph']=dict(components=[targets[:2],*[ [k] for k in targets[2:] ]],weights={k:'1/14' if k in targets[:2] else '1/7' for k in targets})
    return f,{k:'3/5' for k in targets}


class Tests(unittest.TestCase):
    def test_exact_metrics_weights_and_signs(self):
        f,o=forecasts();r=s.evaluate(f,o);self.assertTrue(r['criterion_met'])
        a=r['batches'][0]['aggregates'];self.assertEqual(a['all']['mae'],dict(model='1/20',zero='1/10',development='1/10'))
        for v in a.values():self.assertEqual(sum(map(F,v['normalized_weights'].values())),1)
        self.assertEqual(a['new']['normalized_weights']['new:copy1:23'],'1/6')
        self.assertEqual(next(iter(r['cohorts'].values()))['batches'][0]['observed_sign'],1)

    def test_boundary_and_subgroup_requirement(self):
        f,o=forecasts()
        for k,c in f['cells'].items():
            if k.endswith(':22'):continue
            for b in c['batches']:b.update(prediction='1/100',model={**b['model'],'mean':'51/100'})
        self.assertTrue(s.evaluate(f,o)['criterion_met'])
        for k,c in f['cells'].items():
            if k.startswith('old:') and not k.endswith(':22'):
                for b in c['batches']:b.update(prediction='0',model={**b['model'],'mean':'1/2'})
        r=s.evaluate(f,o);self.assertFalse(r['criterion_met']);self.assertFalse(r['batches'][0]['aggregates']['old']['passes']['zero'])

    def test_missing_support_no_survivor_mae_and_closed_gate(self):
        f,o=forecasts();o[next(iter(o))]=None;r=s.evaluate(f,o)
        self.assertEqual(r['status'],'not-evaluable');self.assertEqual(r['batches'],[]);self.assertEqual(len(r['cohorts']),8)
        for change in (lambda x:x.update(status='preparation-insufficient'),lambda x:x['cells']['old:copy1:23']['batches'][1]['model'].update(ess='31'),
                       lambda x:x['dependency_graph']['weights'].update({'old:copy1:23':'1/3'}),lambda x:x['cells']['old:copy1:23']['coverage'].update(seen_path_sites=0)):
            bad=copy.deepcopy(f);change(bad)
            with self.assertRaises(Exception):s.evaluate(bad,o)

    def test_zero_baseline_and_no_positive_gain(self):
        f,o=forecasts();o={k:'1/2' for k in o};r=s.evaluate(f,o)
        a=r['batches'][0]['aggregates']['all'];self.assertIsNone(a['relative_gains']['zero']);self.assertFalse(a['passes']['zero'])
        self.assertEqual(next(iter(r['cohorts'].values()))['batches'][0]['observed_sign'],0)


if __name__=='__main__':unittest.main()
