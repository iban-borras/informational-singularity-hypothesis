import copy
import hashlib
import unittest
from datetime import timedelta
from unittest.mock import MagicMock,patch
from v2.predictive_growth import context_certificate_coverage as s

EVIDENCE=dict(source_sha256='a'*64,context_sha256='b'*64)


def fixture():
    word='(0(0)0)';source=dict(start=5,stop=12);parent=dict(start=4,stop=14)
    r=dict(id='old',source=source,word=word,features=dict(source_sha256=hashlib.sha256(word.encode()).hexdigest()),quarter=1,
           context=dict(stop_parent=parent,reach=0,termination='subordinate',path=[dict(child={'rank':2},parent={'rank':3},other_max_rank=2,unique=False)]))
    r['ancestry']=s.bank.ancestry(r,22,{'22':20});r['provenance']=s.bank.selection.provenance(source,r['context'],20)
    slot=dict(id='old',features=r['features'],quarter=1,stop_parent=parent,reach=0,termination='subordinate',context_chars=10)
    trace=dict(id='old',path=[[2,3,2,False]],ancestry=r['ancestry'])
    return r,slot,trace


class Tests(unittest.TestCase):
    def test_exact_binding_and_id_mapping(self):
        r,slot,trace=fixture();s.bind_row(r,slot,trace,'22',{'22':20})
        index={};s.add(index,r,'22',EVIDENCE)
        clone=copy.deepcopy(r);clone['id']='new'
        proof=s.cover(index,clone,'22');self.assertEqual(proof['certificate_id'],'old');self.assertEqual(proof['target_id'],'new')
        self.assertIsNone(s.cover(index,clone,'23'))
        clone['source']['start']+=1;self.assertIsNone(s.cover(index,clone,'22'))

    def test_conflicts_and_corruptions(self):
        r,slot,trace=fixture();index={};s.add(index,r,'22',EVIDENCE)
        for field in ('word','features','context','provenance','ancestry','quarter'):
            clone=copy.deepcopy(r)
            if field=='context':clone[field]['reach']=9
            else:clone[field]='altered'
            with self.assertRaisesRegex(Exception,'Conflicting'):s.cover(index,clone,'22')
        corrupt=copy.deepcopy(slot);corrupt['features']={}
        with self.assertRaises(Exception):s.bind_row(r,corrupt,trace,'22',{'22':20})
        changed=copy.deepcopy(r);changed['word']='(1(0)0)'
        with self.assertRaisesRegex(Exception,'literal hash'):s.bind_row(changed,slot,trace,'22',{'22':20})

    def test_lot_limits_and_complete_coverage(self):
        r,_,_=fixture();self.assertEqual(list(s.lots([('22',r)])),['22'])
        with self.assertRaises(Exception):s.lots([('22',r)]*49)
        large=copy.deepcopy(r);large['context']['stop_parent']['stop']=100000
        with self.assertRaises(Exception):s.lots([('22',large)])
        cells={'old:copy1:22':dict(bank='old',depth=22,rows=[r])}
        with self.assertRaises(Exception):s.cohort_catalogs(cells,{})
        index={};s.add(index,r,'22',EVIDENCE);catalogs,covered=s.cohort_catalogs(cells,index)
        self.assertEqual(catalogs['old']['by_depth']['22']['rows'],[r]);self.assertEqual(len(covered['old:copy1:22']),1)

    def test_source_and_parent_digest_conflicts(self):
        bindings={'22':{'bindings':{'22':{'sha256':'a'*64}}}}
        s.verify_source_bindings({'22':'A'*64},bindings)
        with self.assertRaises(Exception):s.verify_source_bindings({'22':'c'*64},bindings)
        row,_,_=fixture();index={};s.add(index,row,'22',EVIDENCE)
        for field in EVIDENCE:
            changed={**EVIDENCE,field:'c'*64}
            with self.assertRaisesRegex(Exception,'Conflicting physical certificate evidence'):s.add(index,row,'22',changed)

    def test_full_budget_reserves_and_checkpoint(self):
        import hsi_v2_b_context_certificate_coverage as p
        now=p.previous.CHECKPOINT-timedelta(hours=1)
        p.launch_budget(50,now)
        with self.assertRaises(Exception):p.launch_budget(600,now)
        with self.assertRaises(Exception):p.launch_budget(50,p.previous.CHECKPOINT-timedelta(seconds=100))
        b=p.Budget.__new__(p.Budget);b.folder=MagicMock();b.bytes=(108<<20)-1
        with self.assertRaises(Exception):b.save('ordinary.json',{'x':1})
        b.folder.__truediv__.return_value.open.assert_not_called()
        b.save('manifest.json',{'x':1},closure=True)
        b.folder.__truediv__.return_value.open.assert_called_once_with('xb')
        b.bytes=128<<20
        with self.assertRaises(Exception):b.save('overflow.json',{},closure=True)
        b.process=MagicMock();b.process.memory_info.return_value.rss=0;b.peak=0
        with patch.object(p.previous,'CHECKPOINT',now-timedelta(days=1)):
            with self.assertRaisesRegex(Exception,'checkpoint'):b.guard()


if __name__=='__main__':unittest.main()
