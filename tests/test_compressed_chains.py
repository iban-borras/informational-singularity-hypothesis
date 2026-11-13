from collections import Counter
from itertools import product
import random

import pytest
import hsi_v2_b_maximum_chains_readout as oracle
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import compressed_chains as study


def payload(text):return engines.literal_graph(text).encode(128<<20)


def compare(text,raw=None):
    actual=study.measure(payload(text) if raw is None else raw);p,tree,c=oracle.reconstruct(text)
    histogram=Counter((r['bottom_rank'],r['top_rank'],r['termination']) for r in c['paths'])
    assert actual['histogram']==[dict(bottom=a,top=z,termination=s,chains=w) for (a,z,s),w in sorted(histogram.items())]
    assert actual['initial']==p['initial'] and actual['terminal']==p['terminal']
    assert [{k:r[k] for k in ('rank','L','W','Z')} for r in actual['ranks']]==[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']]
    assert (actual['T'],actual['E'],actual['C'])==(c['summary']['T'],c['summary']['E'],c['summary']['C'])
    assert actual['syntax']['matched_groups']==sum(g['stop'] is not None for g in tree.values())
    assert actual['syntax']['blocked_groups']==sum(g['stop'] is not None and g['rank'] is None for g in tree.values())
    return actual


def test_exhaustive_5461_fragments():
    for n in range(7):
        for word in product('01()',repeat=n):compare(''.join(word))


@pytest.mark.parametrize('text',['((0)(1))','(()(0))',')((0))(1)(','('*31+'0'+')'*31,'((0)1)((((0)1))(1))'])
def test_deep_tied_blocked_boundary_and_shared_context(text):compare(text)


def test_reassociation_and_random_frontier_composition():
    rng=random.Random(611020)
    for _ in range(60):
        text=''.join(rng.choices('01()',k=rng.randrange(10,180)));g=engines.literal_graph('');root=0
        for char in text:
            leaf=g.add(1 if char=='(' else 2 if char==')' else 3,None if char in '()' else (1,int(char)))
            root=g.cat(root,leaf)
        g.root=root;compare(text,g.encode(128<<20))
        expected=compare(text);s=study.Census();parts=[]
        for char in text:
            parts.append((0,0,-1) if char=='(' else (-1,0,0) if char==')' else (0,s.run(1,int(char)),0))
        while len(parts)>1:
            i=rng.randrange(len(parts)-1);parts[i:i+2]=[s.join(parts[i],parts[i+1])]
        actual=s.finish(parts[0],expected['initial']);assert actual=={k:v for k,v in expected.items() if k!='cost'}


def test_exponential_occurrences_not_unique_nodes():
    g=engines.literal_graph('((0)(1))');root=g.root
    for _ in range(25):root=g.cat(root,root)
    g.root=root;actual=study.measure(g.encode(128<<20));unit=compare('((0)(1))');factor=2**25
    assert actual['T']==unit['T']*factor and actual['C']==unit['C']*factor
    assert actual['histogram']==[dict(r,chains=r['chains']*factor) for r in unit['histogram']]
    assert actual['cost']['forest_nodes']<100 and actual['cost']['source_nodes']<100


def test_exponential_unmatched_boundary_stays_shared():
    g=engines.literal_graph('(');root=g.root
    for _ in range(30):root=g.cat(root,root)
    g.root=root;actual=study.measure(g.encode(128<<20))
    assert actual['T']==0 and actual['syntax']['unmatched_open']==2**30
    assert actual['cost']['boundary_nodes']<100 and actual['cost']['boundary_pairings']==0


def test_copies_preserve_intrinsic_chains_but_not_full_lengths():
    word='((0)';a=compare(word);b=compare(word+')1'+word+')');r=study.subtract_copies(a,b)
    assert r['chain_births']==dict(inherited=2,total=2,remainder=0)
    assert not r['full_chain_histogram_subtracted'] and r['predecessor_boundary_histogram']
    assert b['histogram'][0]['top']==2 and a['histogram'][0]['top']==1
    old=Counter({x['edges']:2*x['chains'] for x in a['lengths']});new=Counter({x['edges']:x['chains'] for x in b['lengths']})
    assert new[0]-old[0]<0
    x=compare('((0)(1))');y=compare('((0)(1))1((0)(1))');assert all(c['remainder']==0 for c in study.subtract_copies(x,y)['intrinsic_chains'])


def test_limits_invalid_bytes_and_ambiguous_leaf():
    raw=payload('(((0)))')
    with pytest.raises(study.Limit):study.measure(raw,node_limit=2)
    with pytest.raises(study.Limit):study.measure(raw,work_limit=0)
    with pytest.raises(study.Limit):study.measure(raw,context_limit=0)
    with pytest.raises(study.Limit):study.measure(payload('('*65+'0'+')'*65))
    for bad in (raw+b'x',raw[:-1],b'x'+raw[1:]):
        with pytest.raises(ValueError):study.measure(bad)
    g=engines.literal_graph('');g.root=g.add(3,(2,1))
    with pytest.raises(ValueError,match='homogeneous'):study.measure(g.encode(1000))
    source=engines.literal_graph('(0)');g=engines.literal_graph('');g.root=g.add(4,source.summaries[source.root])
    with pytest.raises(ValueError,match='Opaque'):study.measure(g.encode(1000))


def test_bounded_profiles_match_literal_graph_and_rope():
    for text in ('((0)(1))','(()(0))',')((0))((1))('):
        measured=compare(text);g=engines.literal_graph(text)
        gp,_=engines.profile.study.measure(engines.compact.study.CompactEngine(g),g.root)
        g=engines.literal_graph(text);rope=engines.profile.trace.core.Rope();root=engines.profile.trace.core.graph_to_rope(g,rope)
        rp,_=engines.profile.study.measure(engines.profile.trace.Engine(rope,True),root)
        assert gp==rp and measured['terminal']==gp['terminal']


def test_forward_reference_rejected():
    c=study.codec
    raw=c.HEADER.pack(c.MAGIC,1,2,1,0)+bytes([c.OPEN,c.CONCAT])+c.PAIR.pack(0,1)
    with pytest.raises(ValueError,match='Backward'):study.measure(raw)


def test_runner_cell_profile_binding_and_saved_checker(tmp_path):
    import copy
    import hsi_v2_b_compressed_chains as runner
    import hsi_v2_b_compressed_chains_readout as checker
    def ck(ok,label):assert ok,label
    text='((0)(1))(()(0))((1)';budget=runner.Budget(tmp_path)
    c=runner.cell(budget,'fixture',payload(text));g=engines.literal_graph(text)
    p,_=engines.profile.study.measure(engines.compact.study.CompactEngine(g),g.root)
    runner.profile_binding(c,p);checker.check_census(c,p,ck)
    bad=copy.deepcopy(c);bad['histogram'][0]['chains']+=1
    with pytest.raises(AssertionError):checker.check_census(bad,p,ck)
    bad=copy.deepcopy(p);bad['ranks'][0]['W']+=1
    with pytest.raises(ValueError):runner.profile_binding(c,bad)
    a=compare('((0)');b=compare('((0))1((0))');saved=study.subtract_copies(a,b)
    checker.check_copies(a,b,saved,ck)
    bad=copy.deepcopy(saved);bad['full_chain_histogram_subtracted']=True
    with pytest.raises(AssertionError):checker.check_copies(a,b,bad,ck)
    bad=copy.deepcopy(c);bad['cost']['peak_live_contexts']=8000001
    with pytest.raises(AssertionError):checker.check_census(bad,p,ck)
