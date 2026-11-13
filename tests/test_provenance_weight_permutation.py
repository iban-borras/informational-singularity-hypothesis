from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import permutations,product
from math import factorial,prod
import json
import pytest
import hsi_v2_b_provenance_weight_permutation as runner
import hsi_v2_b_provenance_weight_permutation_readout as oracle

s=runner.study


def rows(n=32,k=0):
    out=[]
    for i in range(n):
        blocks=['01'*(i%4),'0'*(i%3)]
        out.append(dict(id=f'c{k}s{i:02d}',stratum=i,quarter=i//8,region='copy1' if i<11 else 'copy2' if i<22 else 'outside-two-direct-copies',
            protected=i<22,canonical_target=[k*1000+i*10,k*1000+i*10+5] if i<22 else None,source=[k*10000+i*10,k*10000+i*10+5],
            blocks=blocks,W=1+sum(map(len,blocks)),Z=sum(b.count('1') for b in blocks),R=(i+k)%4))
    return out


def certificates():
    selected=[];certs=[];n=3500
    for k in range(2):
        cohort=[];slots=[]
        for i,r in enumerate(rows(k=k)):
            a=100+i*50+k*1300+(0 if i<11 else n+2 if i<22 else 2*n+2)
            source=dict(start=a,stop=a+10);context=dict(reach=r['R'],termination='subordinate',stop_parent=dict(start=a-1,stop=a+11,rank=r['R']+4))
            f=dict(rank=2,bottom=1,children=1,child_ones=0,value=0,W=r['W'],Z=r['Z'])
            p=s.provenance(source,context,n)
            cohort.append(dict(id=r['id'],quarter=i//8,stratum=i,source=source,context=context,features=f,provenance=p))
            slots.append(dict(id=r['id'],quarter=i//8,features=f,reach=r['R'],termination='subordinate',stop_parent=context['stop_parent'],blocks=r['blocks']))
        selected.append(cohort);certs.append(dict(status='certified-original-cohort',historical_exchange_executed=False,slots=slots))
    return dict(cohorts=selected),certs,dict(predecessor_chars=n)


def test_selected_certificate_extraction_excludes_support_mates():
    selection,certs,copy=certificates();certs[0]['slots'].append(dict(certs[0]['slots'][0],id='unused-mate'))
    extracted=s.extract(selection,certs,copy)
    assert [len(x) for x in extracted]==[32,32]
    assert [len(b['rows']) for b in s.groups(extracted[0],'quarters_provenance')]==[8,3,5,6,2,8]


@pytest.mark.parametrize('field',['quarter','id','weight','bit','provenance','copy-protection','duplicate-site'])
def test_mutated_source_or_certificate_rejected(field):
    selection,certs,copy=certificates();r=selection['cohorts'][0][0]
    if field=='quarter':r['quarter']=1
    elif field=='id':r['id']='mate'
    elif field=='weight':certs[0]['slots'][0]['features']=dict(r['features'],W=99)
    elif field=='bit':certs[0]['slots'][0]['blocks']=['x','']
    elif field=='provenance':r['provenance']['region']='copy2'
    elif field=='copy-protection':r['provenance']['protected']=False
    else:selection['cohorts'][1][0]['source']=deepcopy(r['source'])
    with pytest.raises((ValueError,KeyError)):s.extract(selection,certs,copy)


def test_exact_block_multiplicity_and_full_mass():
    r=rows();blocks=s.groups(r,'quarters');meta=s.cardinality(blocks)
    assert meta['labelled_permutations']==factorial(8)**4
    assert meta['labelled_permutations']==meta['distinct_content_assignments']*meta['content_alias_factor']
    assert s.cardinality(s.groups(r,'quarters_provenance'))['labelled_permutations']==factorial(8)**2*factorial(3)*factorial(5)*factorial(6)*factorial(2)


def brute_product(blocks,k):
    hist=Counter()
    orders=[list(permutations(range(len(b)))) for b in blocks]
    for assignments in product(*orders):
        score=sum(sum(b[j][k]*b[i]['R'] for i,j in enumerate(p)) for b,p in zip(blocks,assignments));hist[score]+=1
    return hist


@pytest.mark.parametrize('family',['ordinary','repeated','constant_reach','constant_weights','zero_Z'])
def test_product_law_exact_and_true_null_scalar_calibration(family):
    r=rows(6)
    for i,v in enumerate(r):v.update(quarter=i//3,region='copy1' if i%3<2 else 'copy2')
    if family=='repeated':
        for v in r:v.update(W=3,Z=1,blocks=['01',''])
    elif family=='constant_reach':
        for v in r:v['R']=2
    elif family=='constant_weights':
        for v in r:v['W']=7
    elif family=='zero_Z':
        for v in r:v['Z']=0
    for name in s.LAWS:
        result=s.law(r,name);blocks=[b['rows'] for b in s.groups(r,name)]
        for k in ('W','Z'):
            h=brute_product(blocks,k);factor=result['cardinality']['reach_alias_factor']
            assert h==Counter({p:v*factor for p,v in s.prior.unpack(result['histograms'][k]).items()})
            raw=[oracle.raw_histograms(b)[k] for b in blocks];assert oracle.polynomial_product(raw)==h
            mass=sum(h.values());cdf={v:Fraction(sum(c for x,c in h.items() if x<=v),mass) for v in h}
            for alpha in {Fraction(0),Fraction(1,100),Fraction(1,20),Fraction(1,10),Fraction(1,2),Fraction(1),*cdf.values()}:
                assert Fraction(sum(c for v,c in h.items() if cdf[v]<=alpha),mass)<=alpha
            expected_mean,expected_var=sum((oracle.moments(b,k)[0] for b in blocks),Fraction()),sum((oracle.moments(b,k)[1] for b in blocks),Fraction())
            mean=sum(v*c for v,c in h.items())/Fraction(mass)
            assert mean==expected_mean and sum(v*v*c for v,c in h.items())/Fraction(mass)-mean*mean==expected_var


def test_polynomial_no_carries_large_integer_coefficients_and_offsets():
    hs=[Counter({-2:2**90,1:5}),Counter({3:7,9:2**77}),Counter({0:11})]
    expected=Counter()
    for a,b,c in product(*[list(h.items()) for h in hs]):expected[a[0]+b[0]+c[0]]+=a[1]*b[1]*c[1]
    assert oracle.polynomial_product(hs)==expected
    with pytest.raises(s.Limit):oracle.polynomial_product(hs,bit_limit=1)
    with pytest.raises(ValueError):oracle.polynomial_product([Counter({1:0})])


def test_constant_blocks_and_exact_nested_balance():
    r=rows(8)
    for i,v in enumerate(r):v.update(quarter=i//4,region='copy1' if i%4<2 else 'copy2',R=i%2)
    cases={name:s.law(r,name) for name in s.LAWS};d=s.decomposition(r,cases)
    for k in ('W','Z'):
        fractions={key:Fraction(v['numerator'],v['denominator']) for key,v in d[k]['S'].items()}
        assert fractions['original_minus_quarter_mean']==fractions['residual_after_provenance']+fractions['provenance_mean_shift']
    for v in r:v['R']=0
    result=s.law(r,'quarters_provenance')
    assert all(result['analysis'][k]['position']['inclusive_lower']['numerator']==result['analysis'][k]['position']['inclusive_lower']['denominator'] for k in ('W','Z'))


def test_no_undeclared_law_or_large_block():
    with pytest.raises(ValueError):s.groups(rows(),'global')
    r=rows(9)
    for v in r:v['quarter']=0
    with pytest.raises(ValueError):s.law(r,'quarters')


def test_complete_synthetic_runner_checker_and_tampering(tmp_path):
    run=tmp_path/'run';run.mkdir();b=runner.Budget(run);result=runner.pilot(b,[rows(k=0),rows(k=1)]);b.save('summary.json',result)
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={p.name:runner.sha(p) for p in run.iterdir()}))
    out=tmp_path/'check';out.mkdir();v=oracle.check(run,runner.Budget(out));assert v['status']=='verified' and v['raw_labelled_block_states']==485536
    p=run/'cohort0_quarters.json';x=json.loads(p.read_text());x['histograms']['W'][0]['count']+=1;p.write_text(json.dumps(x))
    m=run/'manifest.json';value=json.loads(m.read_text());value['artifacts'][p.name]=runner.sha(p);m.write_text(json.dumps(value))
    out2=tmp_path/'bad';out2.mkdir()
    with pytest.raises(ValueError,match='Every labelled full-law'):oracle.check(run,runner.Budget(out2))
