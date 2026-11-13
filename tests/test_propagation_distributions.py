from collections import Counter
from copy import deepcopy
from itertools import product
import json
import pytest
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import compressed_chains as census
from v2.predictive_growth import maximum_chains as literal
from v2.predictive_growth import propagation_distributions as study


def measured(text):return census.measure(engines.literal_graph(text).encode(128<<20))
def ck(ok,label):assert ok,label


def compare(text,verify=False):
    c=measured(text);actual=study.distribution(c['histogram']);tree=literal.census(literal.prior.forest(text))
    paths={p['id']:p for p in tree['paths']};joint=Counter((r['rank'],r['remaining_edges'],paths[r['chain']]['termination']) for r in tree['nodes'] if r['rank']>=2)
    assert actual['joint']==[dict(rank=r,reach=m,termination=s,groups=n) for (r,m,s),n in sorted(joint.items())]
    if verify:study.verify_distribution(c['histogram'],actual,ck)
    return actual


def test_all_1365_small_fragments_against_literal_paths():
    for n in range(6):
        for chars in product('01()',repeat=n):compare(''.join(chars))


@pytest.mark.parametrize('text',['','(0)','((0))','('*32+'0'+')'*32,'((()0)((0)))','((((0)0))((0)0))',')((((0)1))','(((0)0)((0)0))'])
def test_empty_deep_tied_subordinate_and_context_domains(text):compare(text,True)


def test_exact_huge_occurrence_counts_and_missing_marginal_weights():
    h=[dict(bottom=1,top=5,termination='subordinate',chains=2**80),dict(bottom=3,top=4,termination='tied_maximum',chains=7)]
    d=study.distribution(h);study.verify_distribution(h,d,ck);assert d['targets']==4*2**80+14
    a=measured('(((0)0)00)(((0)0)((0)0))(0)');b=measured('(((0)0)0)(((0)0)((0)0)0)(0)');a.pop('cost');b.pop('cost');assert a==b
    aa=literal.prior.forest('(((0)0)00)(((0)0)((0)0))(0)');bb=literal.prior.forest('(((0)0)0)(((0)0)((0)0)0)(0)')
    assert aa[0]['W']==3 and bb[0]['W']==2 and not study.weights(a['ranks'])['joint_with_reach_identified']


def test_boundary_occurrence_reach_is_not_protected_by_copy():
    word='(((0))';a=measured(word);b=measured(word+')1'+word+')');saved=census.subtract_copies(a,b)
    left=study.distribution(a['histogram']);right=study.distribution(b['histogram'])
    assert any(r['rank']==2 and r['reach']==0 for r in left['joint'])
    assert all(r['reach']==1 for r in right['joint'] if r['rank']==2)
    assert not saved['full_chain_histogram_subtracted']


def inputs():
    text='((((0)0))((0)0))';c={str(d):measured(text*(3**(d-22))) for d in (22,23,24)}
    return dict(censuses=c,copies={f'{a}_{b}':census.subtract_copies(c[str(a)],c[str(b)]) for a,b in ((22,23),(23,24))})


def test_complete_saved_pipeline_and_tampered_tail(tmp_path):
    import hsi_v2_b_propagation_distributions as runner
    import hsi_v2_b_propagation_distributions_readout as checker
    run=tmp_path/'run';run.mkdir();budget=runner.Budget(run);s=runner.pilot(budget,inputs());budget.save('summary.json',s)
    data=checker.check(run,budget,ck);assert data['independent_saved_reach_formulas_verified']
    assert all(v['full_reach_TV']['numerator']==0 for v in data['comparisons'].values())
    d=json.loads((run/'distributions.json').read_text());d['depths']['22']['full']['tails'][1]['groups']+=1
    (run/'distributions.json').write_text(json.dumps(d),encoding='utf-8')
    with pytest.raises(AssertionError):checker.check(run,budget,ck)


def test_zero_remainder_and_invalid_cells():
    data=inputs();a=data['censuses']['22'];b=measured('((((0)0))((0)0))'*2);copy=census.subtract_copies(a,b)
    h=[dict(bottom=r['bottom'],top=r['top'],termination=r['termination'],chains=r['remainder']) for r in copy['intrinsic_chains']]
    d=study.distribution(h);study.verify_distribution(h,d,ck);assert d['targets']==0 and d['mean_reach'] is None
    with pytest.raises(ValueError):study.distribution([dict(bottom=3,top=2,termination='subordinate',chains=1)])
    with pytest.raises(ValueError):study.weights([dict(rank=2,L=0,W=1,Z=0)])
