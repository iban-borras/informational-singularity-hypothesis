import itertools
import json
import sqlite3

import pytest

from v2.predictive_growth.historical_bridge_certificate import Reader, Limit, differences, model_text
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import ordered_provenance_oracle as literal
from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass
from v2.predictive_growth import cut_response_state as state
from v2.predictive_growth.fixed_policy import model


@pytest.fixture
def certificates(tmp_path):
    source, analysis = tmp_path/'source.sqlite', tmp_path/'analysis.sqlite'
    db = sqlite3.connect(source)
    db.execute('CREATE TABLE terms(id INTEGER PRIMARY KEY,level,code,a,b,bits,ones,mask)')
    for i in range(4):
        db.execute('INSERT INTO terms VALUES(?,?,?,?,?,?,?,?)', (i,0,i,-1,-1,int(i<2),int(i==1),i))
    db.commit();db.close()
    db = sqlite3.connect(analysis)
    db.executescript('CREATE TABLE grammar(id INTEGER PRIMARY KEY,kind,value,chars,bits,core_chars,core_bits,cores,types);'
                     'CREATE TABLE scores(id INTEGER PRIMARY KEY,gid,roots,children,matched,mismatched,witness);'
                     'CREATE TABLE aux(id INTEGER PRIMARY KEY,level,code,a,b,bits,ones,mask);')
    for row in [(1,'run','["*",1]',1,1,0,0,0,'{}'),(2,'core','[1,1]',4,2,4,2,1,'{"1,1":1}'),(3,'cat','[1,2]',5,3,4,2,1,'{"1,1":1}')]:
        db.execute('INSERT INTO grammar VALUES(?,?,?,?,?,?,?,?,?)',row)
    witness=json.dumps(dict(offset_char=2, source_symbol='1', model_symbol='0'))
    for row in [(1,1,'[1]','[]',0,0,'null'),(2,2,'[2,0,1,3]','[]',0,1,witness),(3,3,'[1,2,0,1,3]','[1,2]',0,1,witness)]:
        db.execute('INSERT INTO scores VALUES(?,?,?,?,?,?,?)',row)
    db.commit();db.close()
    return source,analysis


def test_recovery_and_rank(certificates):
    reader=Reader(*certificates)
    try:
        out=reader.recover(dict(key='test',score_id=3,grammar_root=3,matched_cores=0,mismatched_cores=1),True)
        core,=out['cores']
        assert (core['start_char'],core['start_bit'],core['stop_char'],core['stop_bit'])==(1,1,5,3)
        assert reader.expand(core['roots'])=='(01)'
        assert ''.join(reader.symbol(core['roots'],i) for i in range(4))=='(01)'
        assert [reader.rank(core['roots'],i) for i in range(5)]==[0,0,1,2,2]
        assert reader.queries <= 10
        with pytest.raises(sqlite3.OperationalError):reader.dbs['analysis'].execute('DELETE FROM scores')
    finally:reader.close()


def test_limits_and_binding(certificates):
    r=Reader(*certificates,max_queries=0)
    with pytest.raises(Limit):r.row('scores',1)
    r.close()
    r=Reader(*certificates)
    with pytest.raises(ValueError,match='grammar binding'):
        r.recover(dict(key='bad',score_id=3,grammar_root=2,matched_cores=0,mismatched_cores=1),True)
    with pytest.raises(Limit):r.expand([2,0,1,3],3)
    with pytest.raises(ValueError,match='Rank outside'):r.rank([0],2)
    r.close()


def test_stored_topology_corruption_is_rejected(certificates):
    source,analysis=certificates
    db=sqlite3.connect(analysis)
    db.execute("UPDATE scores SET children='[3,2]' WHERE id=3")
    db.commit();db.close()
    r=Reader(source,analysis)
    with pytest.raises(ValueError,match='Child grammar binding'):
        r.recover(dict(key='cycle',score_id=3,grammar_root=3,matched_cores=0,mismatched_cores=1),True)
    r.close()


def test_integrity_guard_before_use(tmp_path):
    from hsi_v2_b_historical_bridge_feasibility import Budget
    path=tmp_path/'changed.bin';path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Identity mismatch'):
        Budget().hash(path,'0'*64)


def test_differences_and_mask():
    assert differences('(01)','(00)')==[dict(offset_char=2,offset_bit=1,source='1',model='0')]
    with pytest.raises(ValueError,match='mask'):differences('(0)','0()')
    with pytest.raises(ValueError,match='length'):differences('0','00')


@pytest.mark.parametrize('n',range(5))
def test_model_expansion(n):
    g,types,_=model(n,policy=[2]*n)
    for root in types.values():
        text=model_text(g,root)
        assert len(text)==g.summaries[root].chars
        assert text.count('1')==g.summaries[root].ones
        assert sum(c in '01' for c in text)==g.summaries[root].bits


@pytest.mark.parametrize('geometry',[(4,3,1),(9,4,3),(16,8,1),(30_000_000_000,500_000_000,10_000)])
def test_historical_transfer_exhaustive_small(geometry):
    # Exhaustive alphabet words, including unbalanced fragments, two successive H passes.
    for n in range(5):
        for chars in itertools.product('01()',repeat=n):
            text=''.join(chars)
            rope=Rope(); root=rope.text(text)
            tokens=state.from_text(text,-1)
            for h in range(2):
                expected,_=literal.hybrid(literal.source(text,'test'),geometry,str(h))
                text=''.join(x['symbol'] for x in expected)
                root,_,_=legacy_hybrid_pass(rope,root,*geometry)
                assert rope.expand(root)==text
                # Full interval state is lossless; check its exact rendered word.
                tokens=state.hybrid(tokens,geometry)[0]
                rendered=''.join(t[1] if t[0]=='p' else ('0' if t[2] else '1')*t[1] for t in tokens)
                assert rendered==text
