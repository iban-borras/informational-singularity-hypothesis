import copy
from fractions import Fraction

import pytest
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import joint_weight_growth as study


def rows(text): return study.joint.measure(engines.literal_graph(text).encode(128<<20))['cells']
def census(text): return study.joint.forest.measure(engines.literal_graph(text).encode(128<<20))
def ck(ok,label): assert ok,label
def cell(b,r,m,s,l,w,z=0): return dict(bottom=b,rank=r,reach=m,termination=s,L=l,W=w,Z=z)
def q(x):return Fraction(x['numerator'],x['denominator'])


def test_exact_four_term_accounting_and_no_imputed_missing_mean():
    a=[cell(1,2,0,'subordinate',2,6),cell(1,2,1,'subordinate',1,5)]
    b=[cell(1,2,0,'subordinate',3,12),cell(2,2,0,'tied_maximum',2,16)]
    c=study.compare(a,b);w=c['mean_changes']['W']
    assert q(w['delta'])==Fraction(28,5)-Fraction(11,3)
    assert q(w['within_common'])==Fraction(3,5)
    assert q(w['composition_common'])==Fraction(-1,5)
    assert q(w['gained_support'])==Fraction(16,5)
    assert q(w['lost_support'])==Fraction(-5,3)
    assert all(r['delta_mean_W'] is None for r in c['cells'] if r['support']!='common')


def test_identical_means_with_changed_composition_and_huge_counts():
    a=[cell(1,2,0,'subordinate',2**80,3*2**80),cell(1,2,1,'subordinate',2**80,5*2**80)]
    b=[dict(a[0],L=3*2**80,W=9*2**80),a[1]]
    w=study.compare(a,b)['mean_changes']['W']
    assert q(w['within_common'])==0 and q(w['composition_common'])==Fraction(-1,2)
    assert study.compare([],a)['mean_changes']['W'] is None
    assert study.compare(a,[])['mean_changes']['W'] is None
    assert study.compare([],[])['before']['mean_W'] is None


@pytest.mark.parametrize('word,suffix',[('((0)(1))',''),('((0)(1))(((0))',')'),('(()(0))','')])
def test_protected_weighted_cells_and_boundary_migration(word,suffix):
    after=word+suffix+'1'+word+suffix
    old=study.joint.forest.subtract_copies(census(word),census(after))
    a,b=rows(word),rows(after);out=study.analyze(a,b,old)
    rest=out['protected_copies']
    assert all(r['termination'] in study.joint.INTERNAL for r in rest['positive_cells'])
    assert all(r['total'][k]==r['inherited'][k]+r['remainder'][k] for r in rest['cells'] for k in study.FIELDS)
    assert not rest['full_joint_remainder_certified'] and not rest['remainder_is_independent_information']
    if suffix:
        aa,bb=study.indexed(a),study.indexed(b)
        assert any(r['termination'] not in study.joint.INTERNAL and bb.get(key,{}).get('L',0)<2*r['L'] for key,r in aa.items())


def test_new_intrinsic_material_and_tampered_remainder():
    word='((0)(1))';after=word*2+'((1)(0))'
    a,b=rows(word),rows(after);old=study.joint.forest.subtract_copies(census(word),census(after))
    out=study.protected_remainder(a,b,old);assert out['positive_cells']
    bad=copy.deepcopy(b)
    row=next(r for r in bad if r['termination'] in study.joint.INTERNAL);row['L']+=1
    with pytest.raises(ValueError):study.protected_remainder(a,bad,old)
    bad_old=copy.deepcopy(old);next(r for r in bad_old['intrinsic_chains'] if r['remainder'])['remainder']+=1
    with pytest.raises(ValueError):study.protected_remainder(a,b,bad_old)


def test_boundary_to_intrinsic_transfer_can_exceed_all_finite_weight_remainder():
    word='(0000000000)';after='('+word+'((0)))'+'1'+'('+word+'((0)))'
    old=study.joint.forest.subtract_copies(census(word),census(after))
    out=study.protected_remainder(rows(word),rows(after),old)
    row=next(r for r in out['rank_boundary_balance'] if r['rank']==1)
    assert row['intrinsic_remainder']['W']==20
    assert row['all_finite_remainder']['W']==2 and row['boundary_net']['W']==-18
    assert row['intrinsic_remainder']['W']>row['all_finite_remainder']['W']
    assert out['boundary_balance_is_signed_marginal_not_joint_remainder']


def test_exact_copy_certificate_rejects_wrong_context_identity():
    before=dict(sha256='A',summary=dict(chars=10));after=dict(sha256='B',summary=dict(chars=30))
    c=dict(status='certified',depth=23,copies_count=2,predecessor_chars=10,predecessor_sha256='A',source_sha256='B',source_summary=after['summary'],
        copies=[dict(start=0,stop=10,method='byte-identical',slice_sha256='A',split_pairs=0),dict(start=12,stop=22,method='byte-identical',slice_sha256='A',split_pairs=0)])
    study.certificate(c,before,after)
    for field,value in [('predecessor_sha256','C'),('copies_count',3)]:
        bad=copy.deepcopy(c);bad[field]=value
        with pytest.raises(ValueError):study.certificate(bad,before,after)
    bad=copy.deepcopy(c);bad['copies'][1]['start']=11
    with pytest.raises(ValueError):study.certificate(bad,before,after)


def test_complete_B23_pilot_checker_and_copy_tamper(tmp_path):
    import json
    import hsi_v2_b_joint_weight_growth as runner
    import hsi_v2_b_joint_weight_growth_readout as checker
    word='((0)(1))(((0))';after=word+')1'+word+')'+'((1)(0))'
    before=study.joint.measure(engines.literal_graph(word).encode(128<<20));reference=census(after)
    old_copy=study.joint.forest.subtract_copies(census(word),reference)
    raw=engines.literal_graph(after).encode(128<<20);b=runner.Budget(tmp_path)
    s=runner.pilot(b,raw,before,reference,study.joint.distribution(reference['histogram']),old_copy);b.save('summary.json',s)
    a=checker.check(tmp_path,b,raw,ck);assert a['method_agreement']
    saved=json.loads((tmp_path/'comparison.json').read_text())
    saved['protected_copies']['cells'][0]['remainder']['W']+=1
    (tmp_path/'comparison.json').write_text(json.dumps(saved),encoding='utf-8')
    with pytest.raises(AssertionError,match='Every exact joint copy'):checker.check(tmp_path,b,raw,ck)
