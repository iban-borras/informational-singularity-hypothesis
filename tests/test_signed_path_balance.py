import copy
import pytest
from v2.predictive_growth import signed_path_balance as study
from v2.predictive_growth import signed_path_balance_validation as check


@pytest.mark.parametrize('before,extra,kind,k',[(2,3,'same-sign',0),(-2,-3,'same-sign',0),(2,-3,'opposite-sign',3),(2,-4,'opposite-sign',4),(2,-9,'opposite-sign',4),(-2,9,'opposite-sign',4),(0,3,'one-component-zero',0),(3,0,'one-component-zero',0),(0,0,'both-zero',0)])
def test_signed_cases(before,extra,kind,k):
    # Sufficient positive source/target residuals, independent chosen signedparts.
    n22=100;n23g=300;n23h=100+before;n24h=2*n23h+100+extra
    r=study.scalar(n22,n23g,n23h,n24h)
    assert r['before_delta']==before and r['remainder_delta']==extra and r['final_delta']==2*before+extra
    assert r['classification']==kind and r['cancellation']==k
    s=study.summary([r]);assert s['inherited_L1']+s['remainder_L1']==s['final_L1']+2*k


def fixture():
    counts={}
    for depth,mult in (('22',1),('23',3),('24',8)):
        table=[[mult*(50+7*g+3*c)+int(depth)-22 for c in range(8)] for g in range(7)]
        counts[depth]=dict(table=table,path_counts=[sum(r)+mult*123 for r in table])
    return counts


def test_complete_domain_independent_checker_and_tampering():
    c=fixture();out=study.analyse(c);check.verify(c,out)
    assert len(out['maps'])==5 and sum(len(m['cells']) for m in out['maps'])==40
    assert set(out['strata'])=={'discovery','prespecified'}
    for mutate in ('cell','summary','scope'):
        bad=copy.deepcopy(out)
        if mutate=='cell':bad['maps'][0]['cells'][0]['remainder_delta']+=1
        elif mutate=='summary':bad['literal_summary']['final_L1']+=1
        else:bad['maps'].pop()
        with pytest.raises((ValueError,AssertionError)):check.verify(c,bad)


def test_cancellation_not_additive_and_copy_failures():
    r=study.scalar(100,300,102,300)
    assert r['final_delta']==0 and r['inherited_delta']==4 and r['remainder_delta']==-4
    assert study.summary([r])['inherited_L1']+study.summary([r])['remainder_L1']==8
    with pytest.raises(ValueError):study.scalar(100,199,100,300)
    with pytest.raises(ValueError):study.scalar(100,300,100,199)
    c=fixture();c['24']['table'][0][0]=0
    with pytest.raises((ValueError,AssertionError)):check.verify(c,study.analyse(c))
