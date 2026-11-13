from itertools import product
import json
import pytest
import hsi_v2_b_profile_intensity as engines
import hsi_v2_b_historical_cohort_feasibility as runner
import hsi_v2_b_historical_cohort_feasibility_readout as checker

s=runner.study


def setup(text,predicate=lambda n,size:bool(n.rank)):
    g=engines.literal_graph(text);raw=g.encode(128<<20);c=s.coordinates.prior.Census();f,initial,_=c.parse(raw)
    return g,raw,c,f,initial,s.Occurrences(c,f,predicate)


def test_rank_select_all_small_open_and_blocked_forests():
    for size in range(6):
        for letters in product('01()',repeat=size):
            text=''.join(letters);g,raw,c,f,initial,index=setup(text)
            rows=list(s.coordinates.Coordinates(c,f).walk(lambda n:bool(n.rank)))
            assert index.total==len(rows) and index.length==len(text)
            assert [index.at(i) for i in range(len(rows))]==rows
            assert [index.before(i) for i in range(len(text)+1)]==[sum(r['start']<i for r in rows) for i in range(len(text)+1)]


def test_nested_counted_groups_and_unmatched_boundary_coordinates():
    text=')((0))(()1)(((0)1)0)((1))('
    g,raw,c,f,initial,index=setup(text)
    rows=list(s.coordinates.Coordinates(c,f).walk(lambda n:bool(n.rank)))
    assert [index.at(i) for i in range(index.total)]==rows
    for i in range(len(text)+1):assert index.before(i)==sum(r['start']<i for r in rows)


def test_billions_of_shared_occurrences_do_not_expand():
    g=engines.literal_graph('((0)1)');base=g.root
    for _ in range(35):g.root=g.cat(g.root,g.root)
    raw=g.encode(128<<20);c=s.coordinates.prior.Census();f,initial,_=c.parse(raw)
    index=s.Occurrences(c,f,lambda n,size:n.rank==2)
    assert index.total==2**35
    for k in (0,1,2**25,2**35-1):
        row=index.at(k);assert row['start']==k*6 and row['stop']==k*6+6
        assert index.before(row['start'])==k and index.before(row['start']+1)==k+1
    assert index.work<5000


@pytest.mark.parametrize('bad',[-1,100])
def test_invalid_coordinates_rejected(bad):
    *_,index=setup('((0))')
    with pytest.raises(ValueError):index.before(bad)
    with pytest.raises(ValueError):index.at(bad)


def test_resource_ceiling():
    g,raw,c,f,initial,index=setup('((0))')
    with pytest.raises(s.Limit):s.Occurrences(c,f,lambda n,z:True,work_limit=0)


def test_copy_equality_is_content_not_counts():
    x='((01)1)';g,raw,*_=setup(x+'0('+x+'0)1')
    cert=s.copy_certificate(raw,len(x));assert cert['intervals']==[[0,len(x)],[len(x)+2,2*len(x)+2]]
    _,bad,*_=setup(x+'0('+x.replace('01','10')+'0)1')
    with pytest.raises(ValueError):s.copy_certificate(bad,len(x))


def test_target_inside_copy_is_not_sufficient_for_protection():
    row=dict(start=5,stop=10);ctx=dict(stop_parent=dict(start=4,stop=24))
    p=s.provenance(row,ctx,20);assert p['region']=='copy1' and not p['protected'] and p['mate_start'] is None
    ctx['stop_parent']['stop']=16;p=s.provenance(row,ctx,20)
    assert p['protected'] and p['canonical_target']==[5,10] and p['mate_start']==27
    other=s.provenance(dict(start=27,stop=32),dict(stop_parent=dict(start=26,stop=38)),20)
    assert other['canonical_parent']==p['canonical_parent'] and other['mate_start']==5
    assert s.provenance(dict(start=44,stop=49),ctx,20)['region']=='outside-two-direct-copies'


def fixture():
    blocks=[]
    for k in range(128):
        target='((0)'+'1'*(k%4+1)+')'
        blocks.append('('+target+'(((0)1)1))' if k%2 else '(('+target+'1)((((0)1)1)1))')
    base=''.join(blocks)
    return base+'0('+base+'0)1'+base,len(base)


def test_fixed_hash_namespace_and_no_adaptive_replacement():
    assert s.draw(22,0,3,7,100)==s.draw(22,0,3,7,100)
    with pytest.raises(ValueError):s.draw(22,0,3,7,0)
    text='(0)';g,raw,c,f,initial,_=setup(text)
    index=s.Occurrences(c,f,lambda n,size:s.compatible(c,n,size))
    selected=s.select(g,index,1,1)
    assert selected['coverage']['admitted']==selected['coverage']['attempts']==0
    assert len(selected['slots'])==64 and all(x['status']=='bounded-no-admission' for x in selected['slots'])


def test_local_compatibility_count_and_fixed_selection():
    text,n=fixture();g,raw,c,f,initial,_=setup(text)
    index=s.Occurrences(c,f,lambda node,size:s.compatible(c,node,size));full=list(index.walk(lambda node:s.compatible(c,node,index.sizes[c.nodes.index(node)])))
    assert index.total==len(full)
    T=c.finish(f,initial)['T'];result=s.select(g,index,T,n)
    assert [len(rows) for rows in result['cohorts']]==[32,32]
    assert sum(r['local_compatible_occurrences'] for r in result['strata'])==index.total
    for rows in result['cohorts']:
        assert len({r['stratum'] for r in rows})==32
        for r in rows:assert r['context']['termination']=='subordinate'
    assert result['mate_links'][0] and result['mate_links'][1]


def test_synthetic_producer_and_separate_literal_certificates(tmp_path):
    text,n=fixture();g,raw,c,f,initial,_=setup(text);reference=c.finish(f,initial)
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run)
    result=runner.pilot(b,raw,reference,n);b.save('summary.json',result)
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={p.name:runner.sha(p) for p in run.iterdir()}))
    out=tmp_path/'check';out.mkdir();verified=checker.check(run,runner.Budget(out))
    assert verified['status']=='verified' and verified['cohort_sizes']==[32,32] and verified['literal_P_calls']>0
    selected=json.loads((run/'selection.json').read_text());selected['source_interval_queries'][0]['summary']['ones']+=1
    (run/'selection.json').write_text(json.dumps(selected))
    manifest=json.loads((run/'manifest.json').read_text());manifest['artifacts']['selection.json']=runner.sha(run/'selection.json')
    (run/'manifest.json').write_text(json.dumps(manifest));out2=tmp_path/'bad';out2.mkdir()
    with pytest.raises(ValueError,match='Independent source query'):checker.check(run,runner.Budget(out2))
