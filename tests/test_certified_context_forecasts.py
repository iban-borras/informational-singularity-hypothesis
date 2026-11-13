import ast
import copy
import inspect
import unittest
import hsi_v2_b_certified_context_forecasts as p


def prefix_fixture():
    cells={};original={};proofs={}
    for i in range(12):
        key=f'cohort{i}';n=77 if i<10 else 76;d=22+i%3
        rows=[dict(id=f'{i}-{j}',source=dict(start=j*20,stop=j*20+5),context=dict(stop_parent=dict(start=j*20,stop=j*20+10))) for j in range(n)]
        ids=[r['id'] for r in rows]
        cells[key]=dict(depth=d,rows=rows,selection_ok=True,missing_certificates=[],eligible_ids=ids,purged=[])
        original[key]=dict(eligible_ids=ids[:],retained_ids=ids[:],purged=[])
        proofs[key]=[dict(target_id=r['id'],depth=str(d),physical=list(p.coverage.study.physical(r,d)),evidence=[dict(source_sha256='A'*64,certificate_file='cert')]) for r in rows]
    return cells,original,{}, {},proofs,{str(d):'A'*64 for d in (22,23,24)},{'cert':'bound'}


class Tests(unittest.TestCase):
    def test_frozen_executor_and_bindings(self):
        self.assertEqual(ast.dump(ast.parse(inspect.getsource(p.execute))),ast.dump(ast.parse(inspect.getsource(p.preparation.execute))))
        for name in ('study','F','require'):self.assertIs(p.execute.__globals__[name],p.preparation.execute.__globals__[name])
        self.assertIs(p.study.predict,p.preparation.study.predict)
        self.assertEqual(p.study.seed('old','copy1',23,0),p.preparation.study.seed('old','copy1',23,0))
        self.assertIsNot(p.inputs,p.preparation.inputs)

    def test_complete_fixed_prefix_and_mutations(self):
        fixture=prefix_fixture();p.verify_prefix(*fixture)
        for change in ('order','missing','physical','source','evidence','graph'):
            a=copy.deepcopy(fixture);c=a[0]['cohort0'];proof=a[4]['cohort0'][0]
            if change=='order':c['rows'].reverse()
            elif change=='missing':c['rows'].pop()
            elif change=='physical':proof['physical'][1]+=1
            elif change=='source':proof['evidence'][0]['source_sha256']='B'*64
            elif change=='evidence':proof['evidence'][0]['certificate_file']='unbound'
            else:a[3]['changed']=True
            with self.subTest(change=change),self.assertRaises(Exception):p.verify_prefix(*a)


if __name__=='__main__':unittest.main()
