from copy import deepcopy
import json
import pytest
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import global_pair_interventions as study
from v2.predictive_growth import matched_global_pair as matched
from v2.predictive_growth import continuing_global_pair as continuing
from v2.predictive_growth import compressed_chains as census
from v2.predictive_growth import rank_redundancy as fixture
from v2.predictive_growth import historical_bridge_certificate as literal


def setup(prefix='(0)'):
    text=prefix+fixture.fixture()+fixture.fixture(1);g=engines.literal_graph(text);raw=g.encode(128<<20)
    c=census.Census();f,_,_=c.parse(raw);old=matched.search(matched.Coordinates(c,f),matched.Literals(g))
    new=continuing.search(g,old,continuing.filter_pools(g,old))
    assert old['status']==new['status']=='admitted'
    pairs=json.loads(json.dumps(dict(control=old['pair'],continuing=new['pair'])))
    return text,raw,pairs


@pytest.mark.parametrize('prefix',['','(0)','('])
def test_exact_words_all_identities_and_literal_ranks(prefix):
    import hsi_v2_b_rank_redundancy_readout as oracle
    text,raw,pairs=setup(prefix);g=study.codec.decode(raw,128<<20)
    for label in study.LABELS:
        kind,role=label.split('_');p=pairs[kind];treated,segments,cert=study.intervene(g,p,role)
        independent=study.independent(raw,treated,p,role,segments,cert)
        output=''.join(text[a:b] for a,b in (row['source'] for row in segments))
        tg=study.codec.decode(treated,128<<20);assert literal.model_text(tg,tg.root,ceiling=10000)==output
        _,tree=oracle.source_tree(output)
        for r in cert['affected']:assert tree[r['output'][0]]['rank']==r['after']['rank'] and tree[r['output'][0]]['stop']==r['output'][1]
        pred=study.predicted(p,role,kind=='continuing')
        assert cert['M']==independent['M']
        if prefix=='(0)' or kind=='control':
            assert cert['M']==pred['M'] and cert['rank_steps']==pred['rank_steps'] and cert['L_delta']==pred['L_delta']
        else:
            # A donor with its own propagating branch adds changes outside protected q.
            assert cert['M']==(4 if role=='unique' else 2) and cert['M']!=pred['M']


def test_independent_checker_rejects_position_content_and_identity_tampering():
    _,raw,pairs=setup();g=study.codec.decode(raw,128<<20);p=pairs['continuing'];treated,segments,cert=study.intervene(g,p,'unique')
    for field in ('output','rank','omitted','M','moved'):
        seg=deepcopy(segments);bad=deepcopy(cert)
        if field=='output':seg[0]['output'][1]+=1
        elif field=='rank':bad['affected'][0]['after']['rank']+=1
        elif field=='omitted':bad['affected'].pop()
        elif field=='M':bad['M']+=1
        else:bad['moved'].pop()
        with pytest.raises(ValueError):study.independent(raw,treated,p,'unique',seg,bad)
    with pytest.raises(ValueError):study.independent(raw,raw,p,'unique',segments,cert)


def test_large_shared_source_stays_compressed():
    _,raw,pairs=setup();g=study.codec.decode(raw,128<<20)
    for _ in range(20):g.root=g.cat(g.root,g.root)
    raw=g.encode(128<<20);treated,segments,cert=study.intervene(g,pairs['control'],'unique')
    assert len(treated)<5000 and cert['M']==1
    study.independent(raw,treated,pairs['control'],'unique',segments,cert)


@pytest.mark.parametrize('prefix',['(0)',''])
def test_end_to_end_profiles_and_saved_checker(tmp_path,prefix):
    import hsi_v2_b_global_pair_interventions as runner
    import hsi_v2_b_global_pair_interventions_readout as checker
    _,raw,pairs=setup(prefix);g=study.codec.decode(raw,128<<20)
    reference,_=engines.profile.study.measure(engines.compact.study.CompactEngine(g),g.root)
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run)
    summary=runner.pilot(b,raw,pairs,reference);b.save('summary.json',summary)
    def ck(ok,label):assert ok,label
    a=checker.check(run,b,ck)
    assert a['different_unique_propagation']
    if prefix:
        assert a['verdict']=='prediction-matched' and a['equal_unique_L_distance']
        assert summary['observed_M']==dict(control_unique=1,control_redundant=0,continuing_unique=2,continuing_redundant=0)
        assert [a['arms'][label]['D'] for label in study.LABELS]==[2,0,2,0]
    else:
        assert a['verdict']=='prediction-refuted' and not a['equal_unique_L_distance']
        assert summary['observed_M']==dict(control_unique=1,control_redundant=0,continuing_unique=4,continuing_redundant=2)
    cert=json.loads((run/'continuing_unique_identities.json').read_text());pred=study.predicted(pairs['continuing'],'unique',True);pred['M']=999
    gp=json.loads((run/'continuing_unique_Graph_profile.json').read_text())
    assert study.outcome(cert,pred,gp,reference)['verdict']=='prediction-refuted'
    gp['ranks'][0]['L']+=1;(run/'continuing_unique_Graph_profile.json').write_text(json.dumps(gp))
    with pytest.raises(ValueError):checker.check(run,b,ck)
