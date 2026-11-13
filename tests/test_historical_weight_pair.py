import copy,json
import pytest
import hsi_v2_b_joint_weight_controls as synthetic
import hsi_v2_b_historical_weight_pair as runner
import hsi_v2_b_historical_weight_pair_readout as checker
from v2.predictive_growth import historical_weight_pair as study


def ck(ok,label):assert ok,label


def fixture(stop='subordinate',lengths=(0,1,3,7,15)):
    text,slots=synthetic.study.word(3,stop,lengths);graph=synthetic.engines.literal_graph(text);raw=graph.encode(128<<20)
    c=study.prior.prior.Census();fragment,initial,_=c.parse(raw);old=c.finish(fragment,initial)
    index=study.prior.Coordinates(c,fragment)
    rows=[r for r in index.walk(lambda n:n.rank==3) if r['start'] in slots]
    planning=dict(representative_pools={'3':dict(donor=rows,unique=[],redundant=[])})
    return text,raw,planning,old,study.joint.measure(raw)


@pytest.mark.parametrize('stop',['subordinate','tied_maximum'])
def test_global_pair_exact_context_and_prediction(tmp_path,stop):
    text,raw,planning,c,j=fixture(stop);b=runner.Budget(tmp_path);b.save('saved_pools.json',planning)
    result=runner.pilot(b,raw,planning,c,j)
    assert result['verdict']=='prepared-not-executed'
    verified=checker.check(tmp_path,b,raw,ck);assert verified['positive_witness_independently_certified']
    assert verified['prediction']['delta_sum_WR']!=0 and not verified['historical_swap_executed']


def test_bounded_no_pair_not_global_nonexistence(tmp_path):
    text,raw,planning,c,j=fixture(lengths=(1,1,1,1,1));b=runner.Budget(tmp_path);b.save('saved_pools.json',planning)
    s=runner.pilot(b,raw,planning,c,j);a=checker.check(tmp_path,b,raw,ck)
    assert s['verdict']=='bounded-no-witness' and not a['global_nonexistence_claim']
    assert not (tmp_path/'prediction.json').exists()


def test_duplicate_pool_binding_and_bad_duplicate():
    _,_,p,_,_=fixture();p['representative_pools']['3']['unique']=copy.deepcopy(p['representative_pools']['3']['donor'])
    assert len(study.pool(p))==5
    p['representative_pools']['3']['unique'][0]['rank']=2
    # A changed rank is a separate candidate; conflicting metadata for the same key is rejected.
    p['representative_pools']['3']['unique'][1]['bits']+=1
    with pytest.raises(ValueError):study.pool(p)


def test_multiple_direct_runs_and_no_neutral_child_excluded():
    def row(text):
        g=study.local.forest(text)[0]
        return dict(rank=g['rank'],value=g['value'],chars=len(text),bits=text.count('0')+text.count('1'),ones=text.count('1'),start=0)
    assert study.features('(1(0)1)',row('(1(0)1)'))['reason']=='multiple-direct-runs'
    assert study.features('((1)0)',row('((1)0)'))['reason']=='no-zero-child'


@pytest.mark.parametrize('mutation',['ancestor','gap','block','rank','weight'])
def test_source_certificate_tampering_rejected(mutation):
    _,raw,p,c,j=fixture();g=runner.legacy.codec.decode(raw,128<<20);found=study.search(g,p,c['T'])
    pair=copy.deepcopy(found['pair'])
    if mutation=='ancestor':
        a,b,rank=pair['left']['source']['ancestors'][-1]
        pair['left']['source']['ancestors'][-1]=(a+1,b,rank)
    elif mutation=='gap':pair['left']['context']['reach']+=1
    elif mutation=='block':pair['left']['features']['block_stop']+=1
    elif mutation=='rank':pair['left']['features']['rank']+=1
    else:pair['left']['features']['W']+=1
    with pytest.raises((ValueError,AssertionError)):study.certify(g,pair,c['T'])


def test_query_and_trial_caps_and_all_finite_gate():
    _,raw,p,c,j=fixture();g=runner.legacy.codec.decode(raw,128<<20)
    with pytest.raises(study.Limit):study.Context(g,c['T'],query_cap=0).reach(study.pool(p)[0])
    assert study.search(g,p,c['T'],trial_cap=0)['status']=='pair-trial-cap'
    with pytest.raises(ValueError):study.Context(g,c['T']-1)
