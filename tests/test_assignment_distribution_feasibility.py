from copy import deepcopy
import pytest
import hsi_v2_b_assignment_distribution_feasibility as runner
from tests.test_common_support_bank import row,opposite

s=runner.study


def fixture():
    banks=opposite()
    banks['22'].append(row(2,3,0))
    for d,rows in banks.items():
        for r in rows:
            r['ancestry']=dict(anchor_depth=int(d),target=[r['source']['start'],r['source']['stop']],parent=[r['context']['stop_parent'][k] for k in ('start','stop')],route=[],unresolved_beyond_anchor=True)
            r['context']['termination']='subordinate'
    matched=s.support.match(banks)
    known={d:{rows[0]['id']:['recorded-certificate']} for d,rows in banks.items()}
    return {d:dict(rows=rows) for d,rows in banks.items()},matched,known


def test_full_support_multiplicity_reuse_and_no_scores():
    b,m,k=fixture();c=s.prepare(b,m,k);v=s.verify(b,m,c,k)
    assert v['physical_pairs_checked']==4 and v['common_signatures']==1
    assert v['by_depth']['22']['groups']==3 and v['by_depth']['22']['missing_certificates']==2
    assert all(len(x['blocks'])==12 for x in c['by_depth'].values())
    assert not v['global_cohort_compatibility_checked'] and not v['assignment_frequencies_computed'] and not v['association_scores_computed']


@pytest.mark.parametrize('mutation',['pair','row','batch_missing','batch_duplicate','batch_bytes','reused','signature','block'])
def test_checker_rejects_coverage_corruption(mutation):
    b,m,k=fixture();c=s.prepare(b,m,k);d=c['by_depth']['22']
    if mutation=='pair':d['blocks'][0]['signatures'][0]['pairs'].pop()
    elif mutation=='row':d['rows'].pop()
    elif mutation=='batch_missing':d['batches'][0]['ids'].pop()
    elif mutation=='batch_duplicate':d['batches'][0]['ids'].append(d['batches'][0]['ids'][0])
    elif mutation=='batch_bytes':d['batches'][0]['parent_chars']+=1
    elif mutation=='reused':d['reused_ids']=[]
    elif mutation=='signature':d['blocks'][0]['signatures'][0]['context_ids'].reverse()
    else:d['blocks'].pop()
    with pytest.raises((ValueError,KeyError)):s.verify(b,m,c,k)


def test_overlap_is_excluded_before_batching():
    b,m,k=fixture();b['22']['rows'][2]['context']['stop_parent']=deepcopy(b['22']['rows'][1]['context']['stop_parent'])
    m=s.support.match({d:v['rows'] for d,v in b.items()});c=s.prepare(b,m,k);v=s.verify(b,m,c,k)
    assert v['by_depth']['22']['physical_pairs']==1 and v['by_depth']['22']['groups']==2


def test_empty_common_support_is_reported_not_filled():
    b,m,k=fixture();b['24']['rows']=[];m=s.support.match({d:v['rows'] for d,v in b.items()})
    c=s.prepare(b,m,k);v=s.verify(b,m,c,k)
    assert v['common_signatures']==v['physical_pairs_checked']==0
    assert all(not x['rows'] and not x['batches'] for x in c['by_depth'].values())


def test_coordinate_order_is_stable_and_caps_are_separate():
    rows=[row(i) for i in range(301)];a=s.batches(rows);assert [len(b['ids']) for b in a]==[150,150,1]
    assert s.batches(list(reversed(rows)))==a
    b=s.batches(rows[:5],group_cap=150,byte_cap=44);assert [len(x['ids']) for x in b]==[2,2,1]
    with pytest.raises(s.Limit):s.batches(rows[:1],byte_cap=21)
    with pytest.raises(ValueError):s.batches(rows[:1]*2)


def test_pair_budget_is_not_relaxed():
    b,m,k=fixture()
    with pytest.raises(s.Limit):s.prepare(b,m,k,pair_limit=1)


def bundle():
    b,_,_=fixture();r=b['22']['rows'][0]
    slot=dict(id=r['id'],features=deepcopy(r['features']),quarter=r['quarter'],stop_parent=deepcopy(r['context']['stop_parent']),reach=r['context']['reach'],termination=r['context']['termination'],context_chars=s.parent_size(r))
    p=dict(id=r['id'],path=[list(t) for t in s.support.path(r)],ancestry=deepcopy(r['ancestry']))
    lit=dict(status='certified-original-cohort',historical_exchange_executed=False,slots=[slot],literal_context_bytes=slot['context_chars'])
    summary=dict(status='completed',certified_ids=[r['id']],literal_context_bytes=slot['context_chars'])
    return {r['id']:r},lit,[p],summary


def test_existing_certificate_binding():
    b=bundle();assert set(runner.bind(*b))==set(b[0])


@pytest.mark.parametrize('field',['features','quarter','parent','reach','path','ancestry','status','ids','bytes','duplicate'])
def test_certificate_reuse_requires_exact_identity(field):
    b,lit,paths,summary=bundle();r=lit['slots'][0]
    if field=='features':r['features']['W']+=1
    elif field=='quarter':r['quarter']+=1
    elif field=='parent':r['stop_parent']['start']+=1
    elif field=='reach':r['reach']+=1
    elif field=='path':paths[0]['path']=[]
    elif field=='ancestry':paths[0]['ancestry']['anchor_depth']+=1
    elif field=='status':summary['status']='stopped-resource'
    elif field=='ids':summary['certified_ids']=[]
    elif field=='bytes':summary['literal_context_bytes']+=1
    else:lit['slots'].append(deepcopy(r))
    with pytest.raises((ValueError,KeyError)):runner.bind(b,lit,paths,summary)
