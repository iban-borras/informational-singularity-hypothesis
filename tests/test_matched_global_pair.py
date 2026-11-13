from copy import deepcopy
from itertools import product
import pytest

import hsi_v2_b_profile_intensity as engines
import hsi_v2_b_rank_redundancy_readout as oracle
from v2.predictive_growth import compressed_chains as census
from v2.predictive_growth import matched_global_pair as study
from v2.predictive_growth import matched_global_pair_verify as verify
from v2.predictive_growth import rank_redundancy as old


def setup(text):
    g=engines.literal_graph(text);c=census.Census();fragment,initial,count=c.parse(g.encode(128<<20))
    return g,c,fragment,study.Coordinates(c,fragment)


def test_all_small_coordinate_occurrences():
    for size in range(6):
        for word in product('01()',repeat=size):
            text=''.join(word);g,c,f,index=setup(text);_,tree=oracle.source_tree(text)
            rows=list(index.walk(lambda n:bool(n.rank)));assert {r['start'] for r in rows}=={k for k,v in tree.items() if v['rank'] is not None}
            for r in rows:
                original=tree[r['start']];assert (r['stop'],r['rank'],r['value'])==(original['stop'],original['rank'],original['value'])
                expected=[];p=original['parent']
                while p is not None:
                    if tree[p]['rank'] is not None:expected.append(p)
                    p=tree[p]['parent']
                assert [a[0] for a in r['ancestors']]==list(reversed(expected))


@pytest.mark.parametrize('depth',[0,1,3,6])
def test_matched_witness_and_independent_certificate(depth):
    text=old.fixture(depth);g,c,f,index=setup(text);result=study.search(index,study.Literals(g))
    assert result['status']=='admitted';pair=result['pair'];T=c.finish(f,dict(chars=len(text),bits=sum(x in '01' for x in text),ones=text.count('1')))['T']
    cert=verify.certify(g,pair,T);assert cert['global_ancestor_sets_complete'] and cert['A']==pair['A']
    for mutation in ('word','ancestor','role','donor'):
        p=deepcopy(pair)
        if mutation=='word':p['words']['unique']+='1'
        elif mutation=='ancestor':p['unique']['ancestors']=p['unique']['ancestors'][1:]
        elif mutation=='role':p['redundant']['parent']['maximal_children']=1
        else:p['donor']['value']=1-p['donor']['value']
        with pytest.raises(ValueError):verify.certify(g,p,T)


def test_same_summary_is_not_literal_identity():
    text='(((0)01)1)(((0)10)((0)10)1)(0)';g,c,f,index=setup(text)
    result=study.search(index,study.Literals(g));assert result['status']=='bounded-no-witness'
    assert result['strata'][0]['redundant_targets'] and result['strata'][0]['unique_representatives']
    assert result['strata'][0]['literal_pairs']==0


def test_open_global_context_and_nonmatching_donor_or_A():
    text='('+old.fixture()+'(';g,c,f,index=setup(text);result=study.search(index,study.Literals(g));assert result['status']=='admitted'
    p,_=oracle.source_tree(text);verify.certify(g,result['pair'],sum(r['L'] for r in p['ranks']))
    for text in (old.fixture().removesuffix('(0)')+'(1)',old.fixture().replace('(((0)1)1)','((((0)1)1))',1)):
        g,c,f,index=setup(text);assert study.search(index,study.Literals(g))['status']=='bounded-no-witness'


def test_sampling_and_resource_limits_are_explicit():
    text=old.fixture();g,c,f,index=setup(text)
    result=study.search(index,study.Literals(g),trial_cap=0);assert result['strata'][0]['status']=='triple-cap'
    g,c,f,index=setup(text);result=study.search(index,study.Literals(g),pool_cap=0)
    assert result['status']=='bounded-no-witness' and result['coverage']['pool_overflows'] and not result['coverage']['global_nonexistence_claim']
    index=study.Coordinates(c,f,work_limit=0)
    with pytest.raises(study.Limit):list(index.walk(lambda n:bool(n.rank)))
    with pytest.raises(study.Limit):study.search(study.Coordinates(c,f),study.Literals(g,byte_limit=0))


def test_shared_occurrences_and_context_sampling():
    text=old.fixture();g,c,f,index=setup(text*5);all_rows=list(index.walk(lambda n:n.rank==3));stats={}
    sampled=list(index.walk(lambda n:n.rank==3,quota=1,stats=stats))
    assert len(all_rows)==10 and len(sampled)<10 and stats['skipped_goal_occurrences']>0
    # Finite ancestor cardinality is a sampling state, not lost to DAG sharing.
    g,c,f,index=setup('((0))(((0)))');rows=list(index.walk(lambda n:n.rank==1,quota=1))
    assert sorted(len(r['ancestors']) for r in rows)==[1,2]


def test_producer_and_saved_directed_checker(tmp_path):
    import json
    import hsi_v2_b_matched_global_pair as runner
    import hsi_v2_b_matched_global_pair_readout as checker
    text=old.fixture(2);g,c,f,index=setup(text);raw=g.encode(128<<20);oldc=census.measure(raw)
    profile,_=engines.profile.study.measure(engines.compact.study.CompactEngine(g),g.root)
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run);b.save('reference_profile.json',profile)
    summary=runner.pilot(b,raw,oldc,profile);b.save('summary.json',summary)
    source=tmp_path/'source.bin';source.write_bytes(raw);b.save('source_binding.json',dict(sha256=runner.sha(source)))
    def ck(ok,label):assert ok,label
    result=checker.check(run,b,ck,source);assert result['verdict']=='admitted' and result['independently_certified_positive_witness']
    certificate=json.loads((run/'certificate.json').read_text());certificate['A']+=1
    (run/'certificate.json').write_text(json.dumps(certificate),encoding='utf-8')
    with pytest.raises(AssertionError):checker.check(run,b,ck,source)


def test_incomplete_global_reduction_premise_is_rejected():
    text=old.fixture()+'()';g,c,f,index=setup(text);result=study.search(index,study.Literals(g));p,_=oracle.source_tree(text)
    with pytest.raises(ValueError,match='every matched pair finite'):verify.certify(g,result['pair'],sum(r['L'] for r in p['ranks']))
