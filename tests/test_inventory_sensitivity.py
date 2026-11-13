from copy import deepcopy
from fractions import Fraction
import pytest
import hsi_v2_b_inventory_sensitivity as runner
import hsi_v2_b_inventory_sensitivity_readout as checker
from tests.test_matched_pair_assignments import cohorts,evidence,KEYS

s=runner.study


def fixture(zero_z=False):
    all_rows={d:[] for d in s.DEPTHS};certs={d:dict(status='certified-original-cohort',historical_exchange_executed=False,slots=[]) for d in s.DEPTHS};paths={d:[] for d in s.DEPTHS}
    bundles=[]
    for j in range(9):
        flips={'22':list(range(6)),'23':[0,1,2,3],'24':[]} if j%2 else {'22':[],'23':[0,1],'24':list(range(6))}
        data=cohorts(flips,zero_z)
        for d,rows in data.items():
            for r in rows:
                old=r['source'][0];r['id']=f'{j}-{r["id"]}';r['source']=[v+10000*j for v in r['source']]
                before=r['blocks'][0]+'0'*(3*j);r['blocks'][0]=before;r['material']='('+before+'(0))';r['source'][1]=r['source'][0]+len(r['material']);r['W']+=3*j
                r['ancestry']['target']=r['source'];r['ancestry']['parent']=[r['source'][0]-5,r['source'][0]+40]
        e=evidence(data);bundles.append(e)
        for d in s.DEPTHS:
            all_rows[d]+=e['matched']['selected'][d];certs[d]['slots']+=e['certificates'][d]['slots'];paths[d]+=e['paths'][d]
    words=sorted({r['word'] for rows in all_rows.values() for r in rows});shapes=sorted({s.support.path(r) for rows in all_rows.values() for r in rows})
    matched=dict(status='feasible-pair-support',informative_blocks=6,catalog=dict(words=words,paths=[[list(t) for t in p] for p in shapes]),blocks=[])
    for q,region in KEYS:
        sigs=[]
        for e in bundles:
            part=[r for r in e['matched']['selected']['22'] if (r['quarter'],r['provenance']['region'])==(q,region)]
            sigs.append(dict(material_ids=sorted(words.index(r['word']) for r in part),context_ids=sorted(shapes.index(s.support.path(r)) for r in part),physical_pair_counts={d:1 for d in s.DEPTHS}))
        sigs.sort(key=lambda v:(v['material_ids'],v['context_ids']));matched['blocks'].append(dict(quarter=q,region=region,common_signatures=sigs))
    return {d:dict(rows=rows) for d,rows in all_rows.items()},matched,certs,paths


def run_synthetic(zero_z=False):
    banks,m,c,p=fixture(zero_z);selection=s.select(banks,m);co={};a={}
    for panel in selection['panels']:
        label=str(panel['panel']);co[label]=s.extract(panel,c,p);a[label]=s.prior.analyze(co[label])
    return banks,m,c,p,selection,co,a,s.summarize(selection,a)


def test_fixed_indices_and_distinct_alternatives():
    assert s.indices(540)==[67,134,202,269,336,404,471,539]
    assert s.indices(9)==list(range(1,9))
    with pytest.raises(ValueError):s.indices(8)


def test_selection_and_complete_independent_panel_checks():
    b,m,c,p,sel,co,a,summary=run_synthetic()
    assert len(sel['panels'])==8 and all(len(rows)==96 for rows in sel['rows'].values())
    assert summary['evaluable']==8 and 0<summary['B24_strictly_above_both_count']<8
    v=checker.verify(b,m,sel,c,p,co,a,summary)
    assert v['selected_pairs_checked']==144 and v['physical_assignments']==1536 and v['polynomial_products']==48


def test_each_inventory_has_its_own_reference_and_denominator():
    *_,analyses,summary=run_synthetic()
    refs=[a['by_depth']['22']['metrics']['W'] for a in analyses.values()]
    assert len({x['total_weight'] for x in refs})==8 and len({(x['mean']['numerator'],x['mean']['denominator']) for x in refs})==8
    for a in analyses.values():
        for d in s.DEPTHS:
            x=a['by_depth'][d]['metrics']['W'];mu=Fraction(x['mean']['numerator'],x['mean']['denominator']);res=Fraction(x['position']['observed']-mu,x['total_weight'])
            assert x['residual_G']==s.exact.rational(res)


def test_bank_order_does_not_change_selection():
    b,m,_,_=fixture();sel=s.select(b,m)
    for v in b.values():v['rows'].reverse()
    assert s.select(b,m)==sel


def test_coordinate_first_representative_keeps_later_duplicate_unselected():
    b,m,_,_=fixture();first=s.select(b,m);target=first['panels'][0]['matched']['selected']['22'][0];clone=deepcopy(target)
    clone['id']='later';clone['source']={k:v+1000000 for k,v in clone['source'].items()};clone['context']['stop_parent']={k:v+1000000 for k,v in clone['context']['stop_parent'].items()};b['22']['rows'].append(clone)
    m['blocks'][0]['common_signatures'][1]['physical_pair_counts']['22']+=1
    second=s.select(b,m);assert second['panels'][0]['matched']['selected']['22']==first['panels'][0]['matched']['selected']['22']
    checker.verify_selection(b,m,second)


def test_frozen_pair_count_mismatch_rejected():
    b,m,_,_=fixture();m['blocks'][0]['common_signatures'][1]['physical_pair_counts']['22']+=1
    with pytest.raises(ValueError,match='pair count'):s.select(b,m)


def test_global_overlap_is_retained_without_replacement():
    b,m,c,p=fixture();sel=s.select(b,m);a,z=sel['panels'][0]['matched']['selected']['22'][0:4:2]
    target=next(r for r in b['22']['rows'] if r['id']==z['id']);target['context']['stop_parent']=deepcopy(a['context']['stop_parent'])
    changed=s.select(b,m);assert changed['panels'][0]['status']=='incompatible';checker.verify_selection(b,m,changed)
    assert changed['panels'][0]['matched']['blocks']==sel['panels'][0]['matched']['blocks']
    analyses={}
    for panel in changed['panels']:
        if panel['status']=='incompatible':analyses[str(panel['panel'])]=dict(status='incompatible',conflicts=panel['conflicts'])
        else:analyses[str(panel['panel'])]=s.prior.analyze(s.extract(panel,c,p))
    summary=s.summarize(changed,analyses);assert summary['planned']==8 and summary['incompatible']>=1 and summary['evaluable']<8
    with pytest.raises(ValueError):s.extract(changed['panels'][0],c,p)


def test_zero_secondary_weight_remains_undefined():
    b,m,c,p,sel,co,a,summary=run_synthetic(True)
    assert all(row['residuals']['Z']['24'] is None for row in summary['panels'])
    checker.verify(b,m,sel,c,p,co,a,summary)


def test_ordering_is_not_equivalent_to_old_sign_pattern():
    b,m,c,p,sel,co,a,summary=run_synthetic()
    # A tied-zero B22 can still lie below positive B24; old sign pattern is false.
    altered=deepcopy(co['1']);base=cohorts({'22':[0,1,2],'23':[0,1,2,3],'24':[]})
    result=s.prior.analyze(base);all_a={str(i):result for i in range(1,9)};out=s.summarize(sel,all_a)
    assert out['B24_strictly_above_both_count']==8 and out['original_sign_pattern_count']==0


@pytest.mark.parametrize('change',['index','representative','record','conflict','coverage','catalog'])
def test_selection_mutations_rejected(change):
    b,m,_,_=fixture();sel=deepcopy(s.select(b,m));panel=sel['panels'][0]
    if change=='index':panel['matched']['blocks'][0]['signature_index']=0
    elif change=='representative':panel['matched']['blocks'][0]['representatives']['22'].reverse()
    elif change=='record':panel['matched']['selected']['22'][0]['features']['W']+=1
    elif change=='conflict':panel['conflicts']['22']=[['fake','fake2']]
    elif change=='coverage':sel['rows']['22'].pop()
    else:panel['matched']['catalog']['words'][0]+='0'
    with pytest.raises(ValueError):checker.verify_selection(b,m,sel)


@pytest.mark.parametrize('change',['score','mean','mask','summary','missing','certificate'])
def test_output_mutations_rejected(change):
    b,m,c,p,sel,co,a,summary=run_synthetic();a=deepcopy(a);summary=deepcopy(summary)
    if change=='score':a['1']['orbits']['24']['histograms']['W'][0]['count']+=1
    elif change=='mean':a['1']['by_depth']['22']['metrics']['W']['mean']['numerator']+=1
    elif change=='mask':a['1']['by_depth']['24']['original_mask']^=1
    elif change=='summary':summary['B24_strictly_above_both_count']+=1
    elif change=='missing':a.pop('1')
    else:c=deepcopy(c);c['22']['slots'][0]['features']['W']+=1;c['22']['slots'][1]['features']['W']+=1;c['22']['slots'][12]['features']['W']+=1
    with pytest.raises(ValueError):checker.verify(b,m,sel,c,p,co,a,summary)
