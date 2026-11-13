import copy
import unittest
from v2.predictive_growth import table_lineage_feasibility as s
from v2.predictive_growth.common_support_bank import ancestry
from v2.predictive_growth.historical_cohort_feasibility import provenance

L={'22':100,'23':300,'24':700}


def row(a=10,depth=22,name='x',word='a',long=False):
    source=dict(start=a,stop=a+3,rank=2,ancestors=[['outer',99]])
    p=dict(start=a-1,stop=a+5,rank=3 if long else 4)
    steps=[dict(child={k:source[k] for k in ('start','stop','rank')},parent=p,other_max_rank=1 if long else 3,unique=long)]
    if long:
        q=dict(start=a-2,stop=a+7,rank=5);steps.append(dict(child=p,parent=q,other_max_rank=4,unique=False));p=q
    r=dict(id=name,source=source,word=word,features=dict(rank=2,bottom=1,children=1,child_ones=0,value=0,W=1 if word=='a' else 2,Z=0),
        context=dict(eligible=True,reason='internal',termination='subordinate',path=steps,reach=len(steps)-1,stop_parent=p))
    r['ancestry']=ancestry(r,depth,L);r['provenance']=provenance(source,r['context'],L[str(depth)]);return r


def view(rows):
    paths=sorted({s.path(r) for r in rows});words=sorted({r['word'] for r in rows})
    return dict(paths=[[list(x) for x in p] for p in paths],contents=words,weights=[1 if w=='a' else 2 for w in words],counts=[sum(r['word']==w for r in rows) for w in words],inventories=[])


class Tests(unittest.TestCase):
    def test_copy_identity_and_prefix_label(self):
        a=row();b=row(312,23,'different');b['source']['ancestors']=[['different-outer',999]]
        x,y=s.trace(a,22,L),s.trace(b,23,L)
        self.assertEqual(x['identity'],y['identity']);self.assertEqual(y['states']['22'],x['states']['22'])
        self.assertEqual(y['anchor_kind'],'B22-derived-prefix');self.assertFalse(y['history_before_anchor_known'])
        with self.assertRaises(ValueError):s.trace(b,23,{**L,'23':301})

    def test_boundary_and_invalid_context_never_certified(self):
        a=row(50);p=a['context']['path'][0]['parent'];p.update(start=40,stop=110)
        a['ancestry']=ancestry(a,22,L);a['provenance']=provenance(a['source'],a['context'],100)
        t=s.trace(a,22,L);self.assertTrue(t['local_context_certified']);self.assertFalse(t['immediate_copy_preserved'])
        for change in (lambda r:r['context'].update(termination='root'),lambda r:r['context'].update(reach=2),
                       lambda r:r['context']['path'][0].update(other_max_rank=2),lambda r:r['context']['path'][0]['child'].update(start=11)):
            a=row();change(a);self.assertIsNotNone(s.local_context(a));self.assertFalse(s.trace(a,22,L)['local_context_certified'])

    def test_coordinate_matching_duplicates_and_copy_controls(self):
        rows={'old:copy1:22':[row()], 'new:copy1:22':[row(name='duplicate')], 'old:copy2:23':[row(312,23,'mate'),row(332,23,'samewordelsewhere')]}
        r=s.analyse(rows,{k:view(v) for k,v in rows.items()},L)
        self.assertEqual(r['cohort_entries'],4);self.assertEqual(r['distinct_physical_sites'],3);self.assertEqual(r['certified_anchor_classes'],2)
        t=r['transitions'][0];self.assertEqual(t['matched_source_physical'],1);self.assertEqual(t['matched_target_physical'],1)
        self.assertEqual(len(t['links'][0]['source_entries']),2);self.assertEqual(r['copy_controls'][1]['multiplicity'],4)
        self.assertEqual(r['copy_controls'][1]['union_table'],[[4]])

    def test_invalid_source_cannot_be_matched(self):
        a=row();a['context']['termination']='root';rows={'old:copy1:22':[a],'old:copy2:23':[row(312,23,'mate')]}
        r=s.analyse(rows,{k:view(v) for k,v in rows.items()},L);self.assertEqual(r['transitions'][0]['matched_source_physical'],0)
        self.assertEqual(r['copy_controls'][0]['status'],'not-certified-internal-context')

    def test_distinct_children_same_parent_not_merged(self):
        a,b=row(10),row(20,name='child2')
        for r in (a,b):
            r['context']['stop_parent'].update(start=5,stop=30);r['ancestry']=ancestry(r,22,L);r['provenance']=provenance(r['source'],r['context'],100)
        rows={'old:copy1:22':[a,b]};r=s.analyse(rows,{k:view(v) for k,v in rows.items()},L)
        self.assertEqual(r['distinct_physical_sites'],2);self.assertEqual(r['certified_anchor_classes'],2)

    def test_bins_scale_quadratically(self):
        v=dict(paths=[[[2,4,3,False]],[[2,3,1,True],[3,5,4,False]]],weights=[1,2],inventories=[dict(paths=[0,1],contents=[0,1])])
        t=[[2,3],[4,5]];self.assertEqual(s.bins(v,t),[12,10]);self.assertEqual(s.bins(v,[[4*x for x in row] for row in t]),[192,160])


if __name__=='__main__':unittest.main()
