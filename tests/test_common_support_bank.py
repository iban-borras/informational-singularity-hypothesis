from copy import deepcopy
import hashlib
import json
import pytest
import hsi_v2_b_profile_intensity as engines
import hsi_v2_b_common_support_bank as runner
import hsi_v2_b_common_support_bank_readout as checker

s=runner.study


def row(i,weight=3,reach=0,quarter=0,region='copy1'):
    start=100*i+10;trace=[]
    for k in range(reach):trace.append(dict(child=dict(rank=2+k),parent=dict(rank=3+k),other_max_rank=1,unique=True))
    trace.append(dict(child=dict(rank=2+reach),parent=dict(rank=4+reach),other_max_rank=3+reach,unique=False))
    return dict(id=f'r{i}',quarter=quarter,source=dict(start=start,stop=start+6),word='('+str(weight)+'(0))',features=dict(W=weight),
        context=dict(reach=reach,path=trace,stop_parent=dict(start=start-2,stop=start+20)),provenance=dict(region=region))


def opposite():return {'22':[row(0,3,0),row(1,5,1)],'23':[row(0,3,1),row(1,5,0)],'24':[row(0,3,1),row(1,5,0)]}


def test_separate_inventories_keep_opposite_assignments():
    m=s.match(opposite());assert m['informative_blocks']==1 and all(len(r)==2 for r in m['selected'].values())
    assert not m['association_scores_computed'] and m['status']=='feasible-pair-support'
    assert m['selected']['22'][0]['context']['reach']!=m['selected']['23'][0]['context']['reach']


@pytest.mark.parametrize('change',['quarter','region','path','weight','reach','overlap'])
def test_scientific_admission_guards(change):
    banks=opposite();r=banks['24'][0]
    if change=='quarter':r['quarter']=1
    elif change=='region':r['provenance']['region']='copy2'
    elif change=='path':r['context']['path'][-1]['other_max_rank']+=1
    elif change=='weight':r['features']['W']=5
    elif change=='reach':r['context']['reach']=0
    else:r['context']['stop_parent']['stop']=200
    assert s.match(banks)['informative_blocks']==0


def test_physical_multiplicity_and_lexicographic_choice():
    banks=opposite();banks['22'].append(row(2,3,0));m=s.match(banks)
    b=m['blocks'][0];assert b['common_signatures'][0]['physical_pair_counts']=={'22':2,'23':1,'24':1}
    assert b['representatives']['22']==['r0','r1']
    for rows in banks.values():rows.reverse()
    assert s.match(banks)==m


def test_pair_limit_stops_without_relaxation():
    with pytest.raises(s.Limit,match='ceiling'):s.match(opposite(),pair_limit=1)


def test_fixed_new_namespace():
    value=int(hashlib.sha256(b'B6bz-v1:24:7:3').hexdigest(),16)%923
    assert s.draw(24,7,3,923)==value
    with pytest.raises(ValueError):s.draw(24,7,3,0)


def test_ancestry_requires_whole_parent_and_stops_at_unknown():
    r=row(0);lengths={'22':100,'23':300,'24':900};r['context']['stop_parent']=dict(start=305,stop=340);r['source']=dict(start=310,stop=320)
    a=s.ancestry(r,24,lengths);assert a['anchor_depth']==21 and a['target']==[8,18] and [p['copy'] for p in a['route']]==[1,2,1]
    r['context']['stop_parent']['start']=295
    a=s.ancestry(r,24,lengths);assert a['anchor_depth']==23 and a['target']==[310,320]


def setup(text):
    g=engines.literal_graph(text);raw=g.encode(128<<20);c=s.selection.coordinates.prior.Census();f,initial,_=c.parse(raw)
    index=s.selection.Occurrences(c,f,lambda node,size:s.selection.compatible(c,node,size))
    return g,raw,index,c.finish(f,initial)


def fixture():
    blocks=[]
    for k in range(128):
        t='((0)'+'1'*(k%4+1)+')';blocks.append('('+t+'(((0)1)1))' if k%2 else '(('+t+'1)((((0)1)1)1))')
    base=''.join(blocks);return base+'0('+base+'0)1'+base,len(base)


@pytest.fixture(scope='module')
def synthetic():
    text,n=fixture();banks={};lengths={d:n for d in s.DEPTHS}
    for d in s.DEPTHS:
        g,raw,index,census=setup(text);banks[d]=s.bank(g,index,census['T'],n,int(d))
        for r in banks[d]['rows']:r['ancestry']=s.ancestry(r,int(d),lengths)
    matched=s.match({d:b['rows'] for d,b in banks.items()});return banks,matched,raw,census,lengths


def test_all_attempts_even_after_admission_and_independent_matching(synthetic):
    banks,m,*_=synthetic
    assert all(b['coverage']['attempts']==1024 and b['coverage']['admitted']>32 and b['coverage']['reasons']['duplicate-ordinal']>0 for b in banks.values())
    v=checker.verify(banks,m);assert v['attempts_checked']==3072 and v['informative_blocks']>0


def test_empty_strata_have_all_attempt_records():
    g,raw,index,census=setup('(0)');b=s.bank(g,index,census['T'],1,22)
    assert len(b['records'])==1024 and b['coverage']['reasons']=={'empty-stratum':1024} and not b['rows']


@pytest.mark.parametrize('change',['ordinal','attempt','count','representative','signature','multiplicity'])
def test_separate_checker_rejects_mutations(synthetic,change):
    banks,m,*_=deepcopy(synthetic)
    if change=='ordinal':banks['22']['records'][0]['ordinal']=-1
    elif change=='attempt':banks['22']['records'].pop()
    elif change=='count':m['examined_pairs']+=1
    else:
        block=next(b for b in m['blocks'] if b['common_signatures'])
        if change=='representative':block['representatives']['22'].reverse()
        elif change=='signature':block['common_signatures'][0]['context_ids'].reverse()
        else:block['common_signatures'][0]['physical_pair_counts']['22']+=1
    with pytest.raises(ValueError):checker.verify(banks,m)


def test_directed_certificate_literal_path_and_source(synthetic,tmp_path):
    banks,m,raw,census,lengths=synthetic;folder=tmp_path/'good';folder.mkdir()
    result=checker.certify(runner.Budget(folder),raw,m['selected']['22'],census,lengths,'22')
    assert result['certified_ids'] and result['literal_P_calls']>0 and result['checked_source_queries']>0
    changed=deepcopy(m['selected']['22']);changed[0]['word']=changed[0]['word'].replace('0','1',1)
    bad=tmp_path/'bad';bad.mkdir()
    with pytest.raises(ValueError):checker.certify(runner.Budget(bad),raw,changed,census,lengths,'22')


def test_stage_manifest_identity_rejects_modified_parent(tmp_path):
    folder=tmp_path/'check';folder.mkdir();bank=tmp_path/'bank22';bank.mkdir();artifact=bank/'bank.json';artifact.write_text('{}')
    manifest=bank/'manifest.json';manifest.write_text(json.dumps(dict(stage_manifests={},status='completed',code=runner.code(),artifacts={'bank.json':runner.sha(artifact)})))
    identity=runner.sha(manifest);b=runner.Budget(folder)
    assert runner.parents(b,tmp_path,'bank23',identity)=={'bank22':identity}
    artifact.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='Phase artifact'):runner.parents(b,tmp_path,'bank23',identity)
