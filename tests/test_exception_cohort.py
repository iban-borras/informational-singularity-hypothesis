from copy import deepcopy
from itertools import product
import json
import sqlite3

import pytest

from v2.predictive_growth import exception_cohort as c, copy_reactivation as response
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.historical_bridge_certificate import Reader
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.ordered_provenance_oracle import source, hybrid


def fixture():
    descriptor = dict(key='x',ell=24,chars=4,bits=2,score_id=1,grammar_root=1,
                      mismatched_cores=1,matched_cores=0)
    row = dict(class_key='x',labelled_occurrences='2',**{k:str(v) for k,v in descriptor.items() if k != 'key'})
    members = [dict(class_key='x',member=str(i),start_char=str(i),stop_char=str(i+4),
                    start_bit=str(i),stop_bit=str(i+2),score_id='1',grammar_root='1',mismatched_cores='1',
                    content_roots='[2,0,1,3]',first_offset_char='1',first_difference_global_char=str(i+1)) for i in (0,10)]
    control = dict(descriptor,key='b24-c0000',mismatched_cores=0,matched_cores=1)
    return [descriptor,control],[row],members


def test_selection_complete_deterministic_and_bindings():
    classes,rows,members = fixture()
    selected = c.select(classes,rows,list(reversed(members)))
    assert [r['member'] for r in selected['cases'][0]['members']] == ['0','10']
    assert selected['control']['key'] == 'b24-c0000'
    for field in ('grammar_root','score_id','stop_bit','stop_char'):
        bad = deepcopy(members);bad[0][field]='99'
        with pytest.raises(ValueError):c.select(classes,rows,bad)
    with pytest.raises(ValueError):c.select(classes,rows,members[:1])
    with pytest.raises(ValueError):c.select(classes,rows,members+[dict(members[0],class_key='missing')])


def test_catalogue_dedup_pending_and_conflicting_bindings():
    classes,rows,members = fixture(); selected=c.select(classes,rows,members)
    leaf = dict(type=[1,1],score_id=1,start_char=0,stop_char=4,start_bit=0,
                recovery='complete',actual='(01)',ideal='(10)',actual_sha256=c.sha('(01)'),
                ideal_sha256=c.sha('(10)'),differences=c.differences('(01)','(10)'),witness=dict(offset_char=1))
    recovered={'x':dict(content_roots=[2,0,1,3],cores=[leaf])}
    cat=c.catalogue(selected,recovered)
    assert len(cat['physical'])==len(cat['slots'])==2 and not cat['pending']
    selected['cases'].append(deepcopy(selected['cases'][0]))
    cat=c.catalogue(selected,recovered)
    assert len(cat['physical'])==2 and len(cat['slots'])==4
    assert len(c.catalogue(selected,{})['pending'])==4
    bad=deepcopy(selected);bad['cases'][1]['members'][0]['start_bit']='1'
    with pytest.raises(ValueError,match='Shared support'):c.catalogue(bad,recovered)
    leaf['recovery']='unresolved-core-character-ceiling'
    assert len(c.catalogue(selected,recovered)['pending'])==4


def test_catalogue_localizes_two_mismatches():
    classes,rows,members=fixture();selected=c.select(classes,rows,members)
    leaf=dict(type=[1,1],score_id=1,start_char=0,stop_char=4,start_bit=0,recovery='complete',
              actual='(01)',ideal='(10)',actual_sha256=c.sha('(01)'),ideal_sha256=c.sha('(10)'),
              differences=c.differences('(01)','(10)'),witness=dict(offset_char=1))
    second=dict(leaf,score_id=2,start_char=5,stop_char=9,start_bit=3)
    cat=c.catalogue(selected,{'x':dict(content_roots=[2,0,1,3],cores=[leaf,second])})
    assert [r['start_char'] for r in cat['slots']]==[0,5,10,15]


@pytest.mark.parametrize('n',range(1,8))
def test_controls_preserve_exact_counts_and_markov(n):
    for bits in map(''.join,product('01',repeat=n)):
        if '0' not in bits:continue
        actual='('+bits+')';out=c.controls(actual)
        assert len(out)==8 and out==c.controls(actual)
        for row in out:
            replacement=row['replacement'][1:-1]
            assert len(replacement)==n and replacement.count('1')==bits.count('1')
            if row['family']=='markov1':assert c.markov_counts(replacement)==c.markov_counts(bits)
    if n==1:assert all(x['replacement']=='(0)' for x in c.controls('(0)'))


def test_domain_does_not_silently_promote_other_shapes():
    assert c.eligible('(01)','(00)')
    for a,b in [('((01))','((10))'),('(11)','(10)'),('(01)','(1)'),('01','10')]:
        assert not c.eligible(a,b)


def test_saved_reader_no_database_and_corruption():
    records=[dict(table='terms',row=dict(id=i,level=0,code=i,a=-1,b=-1,bits=int(i<2),ones=int(i==1))) for i in range(4)]
    r=c.SavedReader(records)
    assert r.expand([2,0,1,3])=='(01)' and r.rank([2,0,1,3],3)==2
    with pytest.raises(ValueError,match='Missing saved'):r.row('scores',42)
    r.close()
    with pytest.raises(ValueError,match='Conflicting'):c.SavedReader(records+[dict(table='terms',row=dict(records[0]['row'],code=1))])


def test_complete_recovery_and_saved_replay(tmp_path):
    paths=[tmp_path/'source.sqlite',tmp_path/'analysis.sqlite']
    db=sqlite3.connect(paths[0])
    db.execute('CREATE TABLE terms(id INTEGER PRIMARY KEY,level,code,a,b,bits,ones,mask)')
    for i in range(4):
        db.execute('INSERT INTO terms VALUES(?,?,?,?,?,?,?,?)',(i,0,i,-1,-1,int(i<2),int(i==1),i))
    db.commit();db.close()
    db=sqlite3.connect(paths[1])
    db.executescript('CREATE TABLE grammar(id INTEGER PRIMARY KEY,kind,value,chars,bits,cores);'
                    'CREATE TABLE scores(id INTEGER PRIMARY KEY,gid,roots,children,matched,mismatched,witness);')
    db.execute('INSERT INTO grammar VALUES(1,\'core\',\'[1,1]\',4,2,1)')
    witness=json.dumps(dict(offset_char=1,source_symbol='0',model_symbol='1'))
    db.execute('INSERT INTO scores VALUES(1,1,\'[2,0,1,3]\',\'[]\',0,1,?)',(witness,))
    db.execute('INSERT INTO scores VALUES(2,1,\'[2,1,0,3]\',\'[]\',1,0,\'null\')')
    db.commit();db.close()
    mg=word('(10)');types={(1,1):mg.root}
    descriptor=dict(key='x',score_id=1,grammar_root=1,matched_cores=0,mismatched_cores=1,chars=4,bits=2)
    exact=dict(descriptor,key='control',score_id=2,matched_cores=1,mismatched_cores=0)
    reader=Reader(*paths)
    recovered=c.recover(reader,descriptor,mg,types)
    control=c.recover(reader,exact,mg,types,False)
    assert recovered['cores'][0]['differences']==c.differences('(01)','(10)')
    assert control['cores'][0]['actual']==control['cores'][0]['ideal']=='(10)'
    saved=c.SavedReader(reader.records);reader.close()
    assert c.recover(saved,descriptor,mg,types)==recovered
    with pytest.raises(ValueError,match='dimensions'):c.recover(saved,dict(descriptor,bits=3),mg,types)
    saved.close()


def test_runner_fails_closed_before_history_and_keeps_readable_report(tmp_path,monkeypatch,capsys):
    import hsi_v2_b_exception_cohort as runner
    plan=tmp_path/'plan.md';plan.write_text('test')
    validation=tmp_path/'validation.json';validation.write_text(json.dumps(dict(status='validated',code={})))
    monkeypatch.setattr(runner,'BASE',tmp_path)
    monkeypatch.setattr(runner,'PLAN',plan)
    monkeypatch.setattr(runner,'VALIDATION',validation)
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    # Parent Budget hashes relative to its own ROOT; keep the input under that root via override.
    monkeypatch.setattr(runner.recovery,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'code',lambda:{'test':'A'*64})
    monkeypatch.setattr(runner.sys,'argv',['test','--run-dir',str(tmp_path/'run'),
        '--plan-sha256',runner.digest(plan.read_bytes()),'--validation-sha256',runner.digest(validation.read_bytes()),'--execute'])
    assert runner.main()==2
    summary=json.loads((tmp_path/'run/summary.json').read_text())
    assert summary['status']=='stopped-invalid' and not summary['scientific_claims_valid']
    output=capsys.readouterr().out
    assert 'no resume' in output and 'Validated code differs' in output and 'Report:' in output


@pytest.mark.parametrize('geometry',[(20,10,1),(20,3,1),(4,3,2)])
def test_controls_and_ideal_against_literal_global_H(geometry):
    for text,start,actual,ideal in [('(01)',0,'(01)','(10)'),('((00101))01',1,'(00101)','(01001)')]:
        g=word(text);oracle=Source(g.encode(16<<20))
        for replacement in [ideal,*[r['replacement'] for r in c.controls(actual)]]:
            if actual==replacement:continue
            cert=response.certify(g,g.root,start,actual,replacement,geometry)
            response.verify(oracle,cert,actual,replacement,start,geometry)
            x,_=hybrid(source(text,'x'),geometry,'H')
            y,_=hybrid(source(text[:start]+replacement+text[start+len(actual):],'y'),geometry,'H')
            assert len(x)==len(y)
            count=sum(a['symbol']!=b['symbol'] for a,b in zip(x,y))
            assert cert['output_difference_count']==count


def test_real_runner_code_validation_and_limits(tmp_path):
    import hsi_v2_b_exception_cohort as runner
    b=runner.Budget(tmp_path)
    assert runner.LIMITS['seconds']==900 and runner.LIMITS['queries']==32768
    b.save('once.json',{'a':1})
    with pytest.raises(FileExistsError):b.save('once.json',{'a':2})
    with pytest.raises(ValueError):b.hash(tmp_path/'once.json','0'*64)
    assert all(len(value)==64 for value in runner.code().values())
