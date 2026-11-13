from copy import deepcopy
from fractions import Fraction
from itertools import product
import pytest
import hsi_v2_b_inversion_sensitivity as runner
import hsi_v2_b_inversion_sensitivity_readout as checker
from tests.test_matched_pair_assignments import cohorts,evidence
from tests import test_common_support_bank as source_tests

s=runner.study


def fixture(alternatives=True,duplicates=False,overlap=False,zero_z=False):
    originals=cohorts(zero_z=zero_z);e=evidence(originals);banks={}
    for d,base in e['matched']['selected'].items():
        rows=deepcopy(base)
        for block in range(6):
            if alternatives:
                for j in range(2):
                    r=deepcopy(base[2*block+j]);r['id']+='a';offset=5000
                    r['source']={k:v+offset for k,v in r['source'].items()};r['context']=deepcopy(base[2*block+1-j]['context'])
                    r['context']['stop_parent']={k:v+offset for k,v in r['context']['stop_parent'].items()}
                    r['ancestry']=dict(anchor_depth=int(d),target=list(r['source'].values()),parent=list(r['context']['stop_parent'].values()),route=[],unresolved_beyond_anchor=True)
                    rows.append(r)
            if duplicates and block==0:
                for j in range(2):
                    r=deepcopy(base[j]);r['id']+='d';offset=9000;r['source']={k:v+offset for k,v in r['source'].items()}
                    r['context']['stop_parent']={k:v+offset for k,v in r['context']['stop_parent'].items()}
                    r['ancestry']=dict(anchor_depth=int(d),target=list(r['source'].values()),parent=list(r['context']['stop_parent'].values()),route=[],unresolved_beyond_anchor=True);rows.append(r)
        if overlap:
            target=next(r for r in rows if r['id']==base[0]['id']+'a');target['context']['stop_parent']=deepcopy(base[2]['context']['stop_parent'])
        banks[d]=dict(rows=rows)
    matched=s.support.match({d:b['rows'] for d,b in banks.items()});catalog=s.prepare(banks,matched);reference=s.prior.analyze(originals)
    return banks,matched,catalog,reference,originals


def run(data):
    banks,matched,catalog,reference,original=data;results={d:s.enumerate_cohorts(catalog[d],reference,d) for d in s.DEPTHS}
    analysis=dict(by_depth={d:s.summarize(results[d],reference,original[d],d) for d in s.DEPTHS},block_orientations={d:s.orientations(catalog[d],results[d]) for d in s.DEPTHS},comparisons=s.comparisons(results,reference),historical_p_values=False,independent_samples=False)
    analysis['strict_inversion']=s.strict_inversion(analysis['comparisons'])
    return results,analysis


def test_both_signs_and_all_physical_cohorts_are_retained():
    data=fixture();results,a=run(data)
    for d,r in results.items():
        assert r['attempted']==r['compatible']==64 and r['incompatible']==0 and r['original_exact_cohort_count']==1
        assert a['by_depth'][d]['metrics']['W']['residual_sign_counts']==dict(negative=22,zero=20,positive=22)
        assert not a['by_depth'][d]['metrics']['W']['original_sign_invariant']
    v=checker.verify(*data,results,a);assert v['cohorts_checked']==192 and v['physical_pairs_checked']==36


def test_invariant_original_has_one_physical_cohort_not_64_replicates():
    data=fixture(False);results,a=run(data)
    assert all(r['compatible']==1 for r in results.values()) and all(v['metrics']['W']['original_sign_invariant'] for v in a['by_depth'].values())
    checker.verify(*data,results,a)


def test_repeated_contents_preserve_physical_multiplicities():
    data=fixture(duplicates=True);results,a=run(data)
    assert all(r['compatible']==160 for r in results.values())
    assert any(r['histograms']['W']!=data[3]['orbits'][d]['histograms']['W'] for d,r in results.items())
    assert all(sum(x['count'] for x in r['mask_counts'])==160 for r in results.values())
    checker.verify(*data,results,a)


def test_cross_block_overlaps_break_the_naive_product():
    data=fixture(overlap=True);results,a=run(data)
    assert all(0<r['compatible']<r['attempted']==64 for r in results.values())
    assert all(r['incompatible']>0 and r['original_exact_cohort_count']==1 for r in results.values())
    checker.verify(*data,results,a)


def test_input_order_does_not_change_catalog_or_results():
    banks,matched,catalog,ref,original=fixture()
    for b in banks.values():b['rows'].reverse()
    assert s.prepare(banks,matched)==catalog


def test_secondary_zero_weight_stays_undefined():
    data=fixture(zero_z=True);results,a=run(data)
    for x in a['by_depth'].values():
        assert x['metrics']['Z']['residual_G']==dict(minimum=None,maximum=None,mean=None)
        assert x['metrics']['Z']['original_sign_invariant'] is None
    checker.verify(*data,results,a)


def test_difference_histogram_matches_direct_cohort_pairs():
    data=fixture(duplicates=True);results,a=run(data);ref=data[3]
    for c in a['comparisons']:
        aa=[ref['orbits'][c['before']]['assignments'][r['mask']]['scores']['W'] for r in results[c['before']]['records'] if r['status']=='compatible']
        zz=[ref['orbits'][c['after']]['assignments'][r['mask']]['scores']['W'] for r in results[c['after']]['records'] if r['status']=='compatible']
        values=[z-x for x,z in product(aa,zz)];h=c['metrics']['W']['histogram']
        assert sum(v['count'] for v in h)==len(values) and min(values)==h[0]['score'] and max(values)==h[-1]['score']
        assert c['metrics']['W']['sign_counts']['positive']==sum(v>0 for v in values)


@pytest.mark.parametrize('change',['pairs','record','mask','frequency','sign','difference','original','conflict'])
def test_independent_verifier_rejects_mutations(change):
    data=fixture(overlap=True);results,a=run(data)
    if change=='pairs':data[2]['22']['blocks'][0]['pairs'].pop()
    elif change=='record':results['22']['records'].pop()
    elif change=='mask':next(r for r in results['22']['records'] if r['status']=='compatible')['mask']^=1
    elif change=='frequency':results['22']['histograms']['W'][0]['count']+=1
    elif change=='sign':a['by_depth']['22']['metrics']['W']['residual_sign_counts']['positive']+=1
    elif change=='difference':a['comparisons'][0]['metrics']['W']['sign_counts']['positive']+=1
    elif change=='original':results['22']['original_exact_cohort_count']=2
    else:next(r for r in results['22']['records'] if r['status']!='compatible')['conflict']=[0,0]
    with pytest.raises((ValueError,KeyError)):checker.verify(*data,results,a)


def test_original_cannot_be_dropped_or_silently_replaced():
    banks,m,c,ref,o=fixture();m['blocks'][0]['representatives']['22']=['absent','absent2']
    with pytest.raises(ValueError):s.prepare(banks,m)


def test_saved_pair_count_is_an_integrity_gate():
    banks,m,c,ref,o=fixture();m['blocks'][0]['common_signatures'][0]['physical_pair_counts']['22']+=1
    with pytest.raises(ValueError):s.prepare(banks,m)


def test_complete_cartesian_ceiling_is_enforced():
    banks,m,c,ref,o=fixture();c['22']['blocks'][0]['pairs']*=2000;c['22']['candidate_combinations']=128000
    with pytest.raises(s.Limit,match='ceiling'):s.enumerate_cohorts(c['22'],ref,'22')


def test_all_group_certificate_extends_beyond_the_previous_104_cap(tmp_path):
    text,n=source_tests.fixture();g,raw,index,census=source_tests.setup(text);lengths={d:n for d in s.DEPTHS}
    bank=s.support.bank(g,index,census['T'],n,22);rows=bank['rows'][:112]
    for r in rows:r['ancestry']=s.support.ancestry(r,22,lengths)
    out=tmp_path/'cert';out.mkdir();result=checker.certify(runner.Budget(out),raw,rows,census,lengths,'22')
    assert len(result['certified_ids'])==112 and result['literal_P_calls']>0 and result['checked_source_queries']>0
    changed=deepcopy(rows);changed[0]['context']['path'][-1]['other_max_rank']+=1;bad=tmp_path/'bad';bad.mkdir()
    with pytest.raises(ValueError):checker.certify(runner.Budget(bad),raw,changed,census,lengths,'22')


def test_real_distinct_cohorts_above_old_50000_ceiling():
    banks,matched,catalog,ref,original=fixture(False)
    source=deepcopy(banks['24']['rows']);ordinal=0
    for block,count in enumerate((5,5,5,5,5,20)):
        for j in range(1,count):
            r=deepcopy(source[block*2]);ordinal+=1;offset=10000+100*ordinal;r['id']+=f'-copy{j}'
            r['source']={k:v+offset for k,v in r['source'].items()};r['context']['stop_parent']={k:v+offset for k,v in r['context']['stop_parent'].items()}
            r['ancestry']=dict(anchor_depth=24,target=list(r['source'].values()),parent=list(r['context']['stop_parent'].values()),route=[],unresolved_beyond_anchor=True)
            banks['24']['rows'].append(r)
    matched=s.support.match({d:b['rows'] for d,b in banks.items()});catalog=s.prepare(banks,matched)
    result=s.enumerate_cohorts(catalog['24'],ref,'24')
    assert result['attempted']==62500 and result['compatible']==62500 and result['original_exact_cohort_count']==1
    assert len({tuple(r['pair_indices']) for r in result['records']})==62500


@pytest.mark.parametrize('scores,expected',[([8],True),([9],False),([8,11],False)])
def test_strict_inversion_requires_all_scores_and_excludes_ties(scores,expected):
    data=fixture(False);ref=data[3]
    results={d:dict(histograms={k:[dict(score=v,count=1) for v in values] for k in ('W','Z')}) for d,values in [('22',[10]),('23',[9]),('24',scores)]}
    comparisons=s.comparisons(results,ref)
    assert s.strict_inversion(comparisons)==dict(W=expected,Z=expected)


def test_secondary_undefined_inversion_is_not_a_negative_result():
    data=fixture(False,zero_z=True);results,a=run(data)
    assert a['strict_inversion']['Z'] is None


def test_altered_inversion_verdict_is_rejected():
    data=fixture();results,a=run(data);a['strict_inversion']['W']=not a['strict_inversion']['W']
    with pytest.raises(ValueError,match='strict inversion'):checker.verify(*data,results,a)


def test_fixed_reference_is_not_refitted_to_physical_frequencies():
    data=fixture(duplicates=True);results,a=run(data);ref=data[3]
    for d in s.DEPTHS:
        m=a['by_depth'][d]['metrics']['W'];old=ref['by_depth'][d]['metrics']['W']
        assert m['reference_mean_S']==old['mean']
        assert a['by_depth'][d]['fixed_reference'].startswith('B6cc panel 7')
