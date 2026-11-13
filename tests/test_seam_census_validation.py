import copy
import pytest
from v2.predictive_growth import seam_census_validation as check


def fixture(word):
    size=len(word);seams=list(range(1,66));key=f'0:{size}';rank=check.rank(word)
    chunks=[dict(id=i,input=[i,i+1 if i<65 else size],output=[i,i+1 if i<65 else size]) for i in range(66)]
    site=dict(key=key,start=0,stop=size,rank=rank,memberships=list(range(65)))
    cohort=dict(complete=True,seams=seams,sites=[site],selectors=[dict(ordinal=i,point=p,site_keys=[key],complete=True,status='complete',outer_context='not-certified-outside-matched-domain') for i,p in enumerate(seams)])
    row=dict(key=key,output_span=[0,size],output_rank=rank,output_type='finite' if rank else 'blocked',memberships=list(range(65)),
      open_origin=dict(source=0,output=0,symbol='(',chunk=0),close_origin=dict(source=size-1,output=size-1,symbol=')',chunk=65),
      pair_status='same-source-pair',source_pair_check=dict(start=0,stop=size,open_symbol='(',close_symbol=')',interior_delta=0,interior_low=0,matched=True),
      open_in_ancestral_base=False,close_in_ancestral_base=True,literal_status='available',word=word)
    return cohort,[row],dict(chunks=chunks,output_counts=dict(chars=size)),size


@pytest.mark.parametrize('word,rank',[('('+'0'*68+')',1),('(()'+'0'*67+')',0),('((1)'+'0'*65+')',2)])
def test_finite_and_blocked_whole_literal(word,rank):
    args=fixture(word);result=check.validate(*args)
    assert result['summary']['physical_sites']==1
    assert result['summary']['memberships']==65
    assert result['summary']['ranks']=={str(rank):1}
    assert result['literal_groups_checked']==1


def test_rejects_dropped_membership_rank_and_pairing_tampering():
    args=fixture('('+'0'*68+')')
    for alter in [lambda a:a[1][0]['memberships'].pop(),lambda a:a[1][0].update(output_rank=2),
                  lambda a:a[1][0]['source_pair_check'].update(matched=False),
                  lambda a:a[0]['selectors'].pop(),lambda a:a[1][0].update(literal_status='over-total-cap')]:
        bad=copy.deepcopy(args);alter(bad)
        with pytest.raises(ValueError):check.validate(*bad)


def test_literal_parser_rejects_partial_or_multiple_groups():
    for word in ['(()','()()','0(1)','(0))']:
        with pytest.raises(ValueError):check.rank(word)


def test_producer_and_checker_complete_domain_and_cap(monkeypatch):
    from hsi_v2_b_profile_intensity import literal_graph
    from v2.predictive_growth import seam_census as study
    from v2.predictive_growth.historical_rope import Rope
    word='('+'0'*68+')';_,_,report,base=fixture(word)
    for c in report['chunks']:c['drop']=0
    g=literal_graph(word);cohort=study.select(g.encode(1<<20),report)
    rope=Rope();r0=rope.text(word)
    rows=[study.certificate(site,rope,r0,report,base) for site in cohort['sites']]
    for row in rows:row.update(literal_status='available',word=word)
    assert check.validate(cohort,rows,report,base)['summary']==study.aggregate(cohort,rows)
    monkeypatch.setattr(study,'SITE_CAP',0)
    partial=study.select(g.encode(1<<20),report)
    assert not partial['complete'] and len(partial['selectors'])==65
    assert partial['selectors'][0]['status']=='incomplete'
    assert all(s['status']=='pending' for s in partial['selectors'][1:])
