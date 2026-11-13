from copy import deepcopy
import pytest
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import compressed_chains as census
from v2.predictive_growth import matched_global_pair as previous
from v2.predictive_growth import rank_redundancy as old
from v2.predictive_growth import continuing_global_pair as study


def source(text):
    g=engines.literal_graph(text);c=census.Census();f,initial,_=c.parse(g.encode(128<<20));index=previous.Coordinates(c,f)
    planning=previous.search(index,previous.Literals(g));return g,planning,c.finish(f,initial)['T']


@pytest.mark.parametrize('depth',[1,2,4])
def test_continuing_witness_has_all_original_equalities(depth):
    g,p,T=source(old.fixture(depth));filters=study.filter_pools(g,p);result=study.search(g,p,filters)
    assert result['status']=='admitted';pair=result['pair'];certificate=study.certify(g,pair,T)
    assert pair['A']==depth+1 and certificate['minimum_additional_changed_ancestors_if_swap_executed']==1
    assert certificate['conditional_upper_rank_before']==4 and certificate['conditional_upper_rank_after_unique']==3
    bad=deepcopy(pair);bad['continuation']['other_child_max_rank']=3
    with pytest.raises(ValueError):study.certify(g,bad,T)


def test_preserved_immediate_stop_control_is_ineligible():
    g,p,T=source(old.fixture());assert p['status']=='admitted'
    result=study.search(g,p,study.filter_pools(g,p));assert result['status']=='bounded-no-witness'
    assert result['strata'][0]['eligible_unique']==0


def test_adjacent_ranks_with_tied_upper_are_rejected():
    t='((0)1)';u='('+t+'1)';r='('+t+t+'1)';g,p,T=source('('+u+u+')('+r+')(0)')
    f=study.filter_pools(g,p)
    assert any(x['reason']=='tied-maximum-above' for x in f['2'])
    assert not any(x['eligible'] for x in f['2'])


def test_donor_must_not_cancel_the_new_link():
    t='((0)1)';u='('+t+'1)';r='('+t+t+'1)';g,p,T=source('('+u+'(0))('+r+')')
    f=study.filter_pools(g,p);result=study.search(g,p,f);s=result['strata'][0]
    assert s['eligible_unique']>0 and s['outside_parents']>s['outside_upper']
    assert result['status']=='bounded-no-witness'


def test_cap_and_literal_alias_do_not_become_positive():
    g,p,T=source(old.fixture(1));f=study.filter_pools(g,p)
    assert study.search(g,p,f,trial_cap=0)['strata'][0]['status']=='triple-cap'
    g,p,T=source('((((0)01)1))((((0)10)((0)10)1))(0)')
    result=study.search(g,p,study.filter_pools(g,p));assert result['status']=='bounded-no-witness'


def test_global_open_context_and_missing_ancestor_tampering():
    g,p,T=source('('+old.fixture(2));result=study.search(g,p,study.filter_pools(g,p));pair=result['pair']
    assert study.certify(g,pair,T)['status']=='certified-continuing-witness'
    bad=deepcopy(pair);bad['unique']['ancestors'].pop(-2)
    with pytest.raises(ValueError):study.certify(g,bad,T)


@pytest.mark.parametrize('depth',[0,2])
def test_producer_saved_checker_and_tampering(tmp_path,depth):
    import json
    import hsi_v2_b_continuing_global_pair as runner
    import hsi_v2_b_continuing_global_pair_readout as checker
    g,p,T=source(old.fixture(depth));raw=g.encode(128<<20);c=census.measure(raw)
    p=json.loads(json.dumps(p))  # The frozen input is JSON, not in-memory tuple metadata.
    old_cert=study.witness.certify(g,p['pair'],T)
    profile,_=engines.profile.study.measure(engines.compact.study.CompactEngine(g),g.root)
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run)
    s=runner.pilot(b,raw,p,c,profile,old_cert);b.save('summary.json',s)
    path=tmp_path/'source.bin';path.write_bytes(raw);b.save('source_binding.json',dict(sha256=runner.sha(path)))
    def ck(ok,label):assert ok,label
    a=checker.check(run,b,ck,path,p)
    assert a['verdict']==('admitted' if depth else 'bounded-no-witness')
    assert a['control']['pair']==p['pair'] and not a['treated_response_measured']
    name='certificate.json' if depth else 'continuation_filters.json';data=json.loads((run/name).read_text())
    if depth:data['conditional_upper_rank_after_unique']+=1
    else:data['2'][0]['eligible']=True
    (run/name).write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(AssertionError):checker.check(run,b,ck,path,p)
