from copy import deepcopy
import json
import pytest
import hsi_v2_b_historical_weight_exchange as runner
import hsi_v2_b_historical_weight_exchange_readout as checker
from tests.test_historical_weight_vectors import fixture

study=runner.study


def setup(stop='subordinate',empty=False,q=0):
    args=dict(stop=stop,q=q)
    if empty:args['left']=('','','')
    text,raw,p,c,j=fixture(**args);g=study.codec.decode(raw,128<<20)
    pair=json.loads(json.dumps(study.vectors.search(g,p,c['T'])['pair']))
    return text,raw,g,pair,c,j


@pytest.mark.parametrize('empty',[False,True])
@pytest.mark.parametrize('stop',['subordinate','tied_maximum'])
def test_exact_exchange_and_transported_source_identities(empty,stop):
    text,raw,g,pair,c,j=setup(stop,empty)
    treated,layout=study.intervene(g,pair);proof=study.independent(raw,treated,pair,layout)
    wanted=''.join(text[a:b] for a,b in (row['source'] for row in layout['segments']))
    tg=study.codec.decode(treated,128<<20)
    assert study.vectors.prior.prior.model_text(tg,tg.root,ceiling=10000)==wanted!=text
    after=study.relocate(tg,pair,layout,c['T']);cert=study.vectors.certify(tg,after,c['T'])
    assert proof['source_covered_once'] and proof['only_bit_gaps_moved']
    for role,other in [('left','right'),('right','left')]:
        assert after[role]['features']['W']==pair[other]['features']['W']
        assert after[role]['context']['reach']==pair[role]['context']['reach']
        assert cert['sides'][role]['features']['children']==2


@pytest.mark.parametrize('q',[0,1])
def test_end_to_end_full_profiles_joint_censuses_and_saved_checker(tmp_path,q):
    _,raw,g,pair,c,j=setup(q=q)
    reference,_=runner.engines.profile.study.measure(runner.engines.compact.study.CompactEngine(g),g.root)
    summary=runner.pilot(runner.Budget(tmp_path),raw,pair,reference,j,c)
    (tmp_path/'summary.json').write_text(json.dumps(summary))
    def ck(ok,label):assert ok,label
    a=checker.check(tmp_path,runner.Budget(tmp_path),ck)
    cert=json.loads((tmp_path/'treated_certificate.json').read_text())
    assert cert['status']=='certified-treated-pair' and cert['historical_swaps']==1
    assert a['verdict']=='prediction-matched' and all(a['comparison']['checks'].values())
    assert len(a['comparison']['joint_cell_changes'])==2
    assert a['comparison']['delta_sum_WR']==summary['observed_delta_sum_WR']!=0
    args=[json.loads((tmp_path/f).read_text()) for f in ('reference_joint_upward.json','treated_joint_upward.json','prediction.json','pair.json','source_certificate.json','treated_certificate.json','reference_Graph_profile.json','treated_Graph_profile.json')]
    args[0]=args[0]['cells'];args[1]=args[1]['cells'];args[2]['delta_sum_WR']+=1
    assert study.outcome(*args)['verdict']=='prediction-refuted'
    p=tmp_path/'treated_joint_tops.json';bad=json.loads(p.read_text());bad['cells'][0]['W']+=1;p.write_text(json.dumps(bad))
    with pytest.raises(AssertionError):checker.check(tmp_path,runner.Budget(tmp_path),ck)


@pytest.mark.parametrize('field',['destination','source','output','omitted'])
def test_independent_permutation_rejects_tampered_plan(field):
    _,raw,g,pair,c,j=setup();treated,layout=study.intervene(g,pair);bad=deepcopy(layout)
    if field=='destination':bad['edits'][0]['destination'][0]+=1
    elif field=='source':bad['segments'][0]['source'][1]-=1
    elif field=='output':bad['segments'][0]['output'][1]+=1
    else:bad['segments'].pop()
    with pytest.raises(ValueError):study.independent(raw,treated,pair,bad)


def test_independent_rejects_unmodified_word_and_large_copy_stays_compressed():
    _,raw,g,pair,c,j=setup();treated,layout=study.intervene(g,pair)
    with pytest.raises(ValueError):study.independent(raw,raw,pair,layout)
    for _ in range(20):g.root=g.cat(g.root,g.root)
    raw=g.encode(128<<20);treated,layout=study.intervene(g,pair)
    assert len(treated)<10000
    study.independent(raw,treated,pair,layout)
