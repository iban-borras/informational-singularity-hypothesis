from copy import deepcopy
from fractions import Fraction
from itertools import permutations
import json
import pytest
import hsi_v2_b_historical_weight_cohort as runner
import hsi_v2_b_historical_weight_cohort_readout as checker

study=runner.study


def fixture(equal_weights=False,missing_quarter=False,zero_reach=False,empty_slot=False):
    text='';starts=[]
    def chain(rank):return '('*rank+'0'+')'*rank
    for quarter in range(4):
        for j in range(4):
            reach=0 if zero_reach else j%3
            left='1'*(2 if equal_weights else quarter+j+1);right='0'*(2 if equal_weights else j+1)
            if empty_slot and quarter==j==0:left=right=''
            target='('+left+'(0)'+right+')';word='('+'('*reach+target+')'*reach+chain(5)+')'
            if not (missing_quarter and quarter==1):starts.append(len(text)+1+reach)
            text+=word+'0'*30
        text+='0'*((quarter+1)*4096-len(text))
    g=runner.engines.literal_graph(text);raw=g.encode(128<<20)
    c=study.vectors.prior.prior.prior.Census();fragment,initial,_=c.parse(raw);census=c.finish(fragment,initial)
    coords=study.vectors.prior.prior.Coordinates(c,fragment)
    rows=[r for r in coords.walk(lambda n:n.rank==2) if r['start'] in starts]
    pool=dict(representative_pools={'2':dict(donor=rows,unique=[],redundant=[])})
    return text,raw,g,pool,census,study.joint.measure(raw)


def test_balanced_deterministic_cohort_selection_and_literal_certificate():
    _,raw,g,pool,c,j=fixture();s=study.select(g,pool,c['T']);cohort=s['cohort']
    assert s['status']=='ready' and len(cohort)==16 and s['coverage']['remaining']==0
    assert [sum(r['quarter']==q for r in cohort) for q in range(4)]==[4]*4
    cert=study.certify(g,cohort,c['T']);assert len(cert['slots'])==16 and cert['literal_P_calls']>0
    assert study.select(g,pool,c['T'])==s


@pytest.mark.parametrize('case',['missing_quarter','equal_weights','zero_reach'])
def test_no_relaxation_after_failed_or_degenerate_admission(case):
    _,raw,g,pool,c,j=fixture(**{case:True});s=study.select(g,pool,c['T'])
    assert s['status']==('bounded-no-cohort' if case=='missing_quarter' else 'degenerate-cohort')


def test_rearrangement_extrema_against_all_small_permutations():
    _,raw,g,pool,c,j=fixture();cohort=study.select(g,pool,c['T'])['cohort'][:4]
    plans=study.assignments(cohort);pred=study.predictions(cohort,plans)
    values=[sum(cohort[src]['features']['W']*cohort[i]['context']['reach'] for i,src in enumerate(p)) for p in permutations(range(4))]
    assert pred['controls']['minimum']['cohort']['sum_WR']==min(values)
    assert pred['controls']['maximum']['cohort']['sum_WR']==max(values)


@pytest.mark.parametrize('label',study.LABELS)
def test_all_vector_permutations_exact_words_and_transported_identities(label):
    text,raw,g,pool,c,j=fixture();cohort=study.select(g,pool,c['T'])['cohort'];p=study.assignments(cohort)[label]
    treated,layout=study.intervene(g,cohort,p);proof=study.independent(raw,treated,cohort,p,layout)
    expected=''.join(text[a:b] for a,b in (s['source'] for s in layout['segments']))
    tg=study.codec.decode(treated,128<<20)
    assert study.vectors.prior.prior.model_text(tg,tg.root,ceiling=20000)==expected
    moved=study.relocate(tg,cohort,layout,c['T']);cert=study.certify(tg,moved,c['T'],treated=True)
    assert proof['parenthesis_order_preserved'] and cert['historical_exchange_executed']
    for i,r in enumerate(moved):
        assert r['features']['W']==cohort[p[i]]['features']['W'] and r['features']['Z']==cohort[p[i]]['features']['Z']
        assert r['context']['reach']==cohort[i]['context']['reach']


def test_end_to_end_five_controls_and_all_saved_tables(tmp_path):
    _,raw,g,pool,c,j=fixture();reference,_=runner.engines.profile.study.measure(runner.engines.compact.study.CompactEngine(g),g.root)
    summary=runner.pilot(runner.Budget(tmp_path),raw,pool,reference,j,c);(tmp_path/'summary.json').write_text(json.dumps(summary))
    def ck(ok,label):assert ok,label
    result=checker.check(tmp_path,runner.Budget(tmp_path),ck)
    assert result['verdict']=='prediction-matched' and result['historical_interventions']==5
    assert all(all(v['checks'].values()) for v in result['comparison']['controls'].values())
    p=tmp_path/'cycle5_joint_tops.json';bad=json.loads(p.read_text());bad['cells'][0]['W']+=1;p.write_text(json.dumps(bad))
    with pytest.raises(AssertionError):checker.check(tmp_path,runner.Budget(tmp_path),ck)


@pytest.mark.parametrize('field',['assignment','source','output','omitted','gap'])
def test_independent_rejects_permutation_tampering(field):
    _,raw,g,pool,c,j=fixture();cohort=study.select(g,pool,c['T'])['cohort'];p=study.assignments(cohort)['cycle1']
    treated,layout=study.intervene(g,cohort,p);bad=deepcopy(layout)
    if field=='assignment':bad['assignment'][0]=bad['assignment'][1]
    elif field=='source':bad['segments'][0]['source'][1]-=1
    elif field=='output':bad['segments'][0]['output'][1]+=1
    elif field=='omitted':bad['segments'].pop()
    else:bad['edits'][0]['destination'][0]+=1
    with pytest.raises(ValueError):study.independent(raw,treated,cohort,p,bad)


def test_quarter_means_use_changed_local_denominators():
    _,raw,g,pool,c,j=fixture();cohort=study.select(g,pool,c['T'])['cohort'];plans=study.assignments(cohort)
    transformed,layout=study.intervene(g,cohort,plans['reverse']);tg=study.codec.decode(transformed,128<<20)
    after=study.relocate(tg,cohort,layout,c['T']);part=[r for r in after if r['quarter']==0];m=study.metrics(part)
    assert m['W']!=study.metrics([r for r in cohort if r['quarter']==0])['W']
    assert Fraction(m['mean_R_W']['numerator'],m['mean_R_W']['denominator'])==Fraction(sum(r['features']['W']*r['context']['reach'] for r in part),sum(r['features']['W'] for r in part))


def test_empty_vector_moves_between_nonempty_cohort_sites():
    _,raw,g,pool,c,j=fixture(empty_slot=True);cohort=study.select(g,pool,c['T'])['cohort'];p=study.assignments(cohort)['cycle1']
    assert cohort[0]['features']['direct_bits']==0
    treated,layout=study.intervene(g,cohort,p);study.independent(raw,treated,cohort,p,layout)
    tg=study.codec.decode(treated,128<<20);after=study.relocate(tg,cohort,layout,c['T']);cert=study.certify(tg,after,c['T'],treated=True)
    assert cert['slots'][1]['blocks']==['','']
