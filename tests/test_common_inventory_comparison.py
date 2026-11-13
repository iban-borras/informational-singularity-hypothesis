from copy import deepcopy
from fractions import Fraction
from itertools import permutations
import json
import pytest
import hsi_v2_b_common_inventory_comparison as runner
import hsi_v2_b_common_inventory_comparison_readout as oracle

s=runner.study


def row(i,high=False,reach=0,quarter=0,region='copy1'):
    blocks=['111','0'] if high else ['0','']
    path=[[2+j,3+j,1,True] for j in range(reach)]+[[2+reach,4+reach,3+reach,False]]
    return dict(id=f'c0s{i:02d}',quarter=quarter,stratum=i,region=region,protected=False,canonical_target=None,source=[10*i,10*i+8],
        blocks=blocks,W=1+sum(map(len,blocks)),Z=sum(b.count('1') for b in blocks),R=reach,material='('+blocks[0]+'(0)'+blocks[1]+')',context=path)


def opposite():
    return {'22':[row(0,False,0),row(1,True,1)],'23':[row(0,False,1),row(1,True,0)],'24':[row(0,False,1),row(1,True,0)]}


def test_separate_margins_preserve_opposite_associations():
    inputs=opposite();m=s.match(inputs);a=s.analyze(m)
    assert m['selected_size']==2 and a['status']=='comparable-variable-QP'
    values=[a['by_depth'][d]['decomposition']['W']['G']['residual_after_provenance']['decimal'] for d in s.DEPTHS]
    assert values[0]>0 and values[1]==values[2]<0
    assert len(a['laws']['quarters_provenance']['histograms']['W'])==2
    assert oracle.verify_match(inputs,m)==12


def test_maximum_common_inventory_preserves_multiplicity():
    inputs={'22':[row(i,i>=3) for i in range(5)],'23':[row(i,i>=2) for i in range(4)],'24':[row(i,i>=2) for i in range(3)]}
    m=s.match(inputs);assert m['selected_size']==3
    assert m['fixed_signature_subset_combinations']=={'22':6,'23':2,'24':1}
    oracle.verify_match(inputs,m)


def test_empty_common_support_is_not_a_negative_association_result():
    inputs={'22':[row(0)],'23':[row(0,True)],'24':[row(0,True)]};m=s.match(inputs);a=s.analyze(m)
    assert m['selected_size']==0 and a['status']=='empty-common-support' and not a['laws']
    oracle.verify_match(inputs,m)


def test_degenerate_matching_is_explicit_and_zero_is_forced():
    inputs={d:[row(0),row(1,True)] for d in s.DEPTHS};m=s.match(inputs);a=s.analyze(m)
    assert a['status']=='matched-but-QP-degenerate' and not m['any_maximal_signature_informative_W_QP']
    assert all(a['by_depth'][d]['decomposition']['W']['G']['residual_after_provenance']['numerator']==0 for d in s.DEPTHS)


def test_all_historical_subsets_of_fixed_margins_are_reported():
    inputs=opposite();inputs['22']=[row(0),row(1,False,1),row(2,True,0),row(3,True,1)]
    m=s.match(inputs);a=s.analyze(m);assert m['selected_size']==2 and m['fixed_signature_subset_combinations']['22']==2
    assert a['sensitivity']['22']['W']['minimum_QP_residual_G']['numerator']<0<a['sensitivity']['22']['W']['maximum_QP_residual_G']['numerator']
    oracle.verify_match(inputs,m)


def test_quarters_and_provenance_cannot_be_mixed_to_create_support():
    inputs=opposite();inputs['24'][0]['quarter']=1;inputs['24'][1]['region']='copy2'
    m=s.match(inputs);assert m['selected_size']==0 and len(m['blocks'])==3
    oracle.verify_match(inputs,m)


def test_context_keeps_stop_and_sibling_ranks_not_just_reach():
    inputs=opposite();inputs['24'][0]['context'][-1][1:3]=[8,7]
    m=s.match(inputs);assert m['selected_size']<2
    oracle.verify_match(inputs,m)


def test_input_order_does_not_change_lexicographic_selection():
    inputs=opposite();expected=s.match(inputs)
    for rows in inputs.values():rows.reverse()
    assert s.match(inputs)==expected


def test_block_bound_is_not_silently_relaxed():
    with pytest.raises(ValueError,match='eight'):s.subset_bank([row(i) for i in range(9)])


@pytest.mark.parametrize('mutation',['size','representative','signature','range','option','combination'])
def test_independent_enumeration_rejects_modified_matching(mutation):
    inputs=opposite();m=s.match(inputs);b=m['blocks'][0]
    if mutation=='size':b['maximum_size']-=1
    elif mutation=='representative':b['representatives']['22'].pop()
    elif mutation=='signature':b['chosen_signature']['materials'].pop()
    elif mutation=='range':b['observed_score_ranges']['22']['W']['maximum']+=1
    elif mutation=='option':b['maximum_options'][0]['variable_W_QP']=False
    else:m['maximal_signature_combinations']+=1
    with pytest.raises(ValueError):oracle.verify_match(inputs,m)


def test_common_law_frequencies_match_raw_permutations_at_every_depth():
    inputs=opposite();m=s.match(inputs);a=s.analyze(m)
    for rows in m['selected'].values():
        h=oracle.raw_histograms(rows)
        for k in ('W','Z'):assert h[k]==s.laws.prior.unpack(a['laws']['quarters_provenance']['histograms'][k])


def test_full_synthetic_readout_and_manifest_integrity(tmp_path):
    data={d:[rows,deepcopy(rows)] for d,rows in opposite().items()};run=tmp_path/'match';run.mkdir();b=runner.Budget(run);b.save('cohorts.json',data)
    for c in range(2):
        m=s.match({d:data[d][c] for d in s.DEPTHS});b.save(f'cohort{c}_match.json',m);b.save(f'cohort{c}_analysis.json',s.analyze(m))
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={p.name:runner.sha(p) for p in run.iterdir()}))
    out=tmp_path/'verify';out.mkdir();v=oracle.check(run,runner.Budget(out));assert v['status']=='verified' and v['enumerated_subsets']==24
    with (run/'cohort0_match.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='artifact'):oracle.check(run,runner.Budget(out))


@pytest.fixture(scope='module')
def certified(tmp_path_factory):
    import hsi_v2_b_cohort_b24_transfer as prev
    from tests.test_cohort_b24_transfer import fixture,prepare
    text,previous=fixture();raw,p,c=prepare(text,previous);folder=tmp_path_factory.mktemp('source')
    prev.select(prev.Budget(folder),raw,p,c,len(previous));chosen=json.loads((folder/'selection.json').read_text())
    out=tmp_path_factory.mktemp('cert');prev.study.certify(prev.Budget(out),raw,p,chosen,c,len(previous))
    return chosen,[json.loads((out/f'cohort{k}_certificate.json').read_text()) for k in range(2)],json.loads((out/'copy_certificate.json').read_text()),json.loads((out/'cohorts.json').read_text())


def test_source_enrichment_binds_literal_and_complete_path(certified):
    chosen,certs,copy,saved=deepcopy(certified);rows=s.enrich(chosen,certs,copy,saved)
    assert [len(v) for v in rows]==[32,32] and all(len(r['context'])==r['R']+1 for v in rows for r in v)


@pytest.mark.parametrize('field',['word','path','saved_weight'])
def test_source_mutations_rejected(certified,field):
    chosen,certs,copy,saved=deepcopy(certified)
    if field=='word':chosen['cohorts'][0][0]['word']+='0'
    elif field=='path':chosen['cohorts'][0][0]['context']['path'][0]['other_max_rank']=99
    else:saved[0][0]['W']+=1
    with pytest.raises(ValueError):s.enrich(chosen,certs,copy,saved)


def test_local_coherence_is_not_an_independent_source_revalidation(certified):
    chosen,certs,copy,saved=deepcopy(certified)
    step=chosen['cohorts'][0][0]['context']['path'][0]
    assert step['unique'] and step['other_max_rank']==0
    step['other_max_rank']=1
    # Both paths are locally consistent. Source truth is bound by the original
    # immutable certificate/selection hashes, not recoverable from R alone.
    rows=s.enrich(chosen,certs,copy,saved)
    assert rows[0][0]['context'][0][2]==1
