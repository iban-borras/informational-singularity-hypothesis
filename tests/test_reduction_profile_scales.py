from copy import deepcopy
from itertools import product
from fractions import Fraction
import pytest

from v2.predictive_growth import reduction_profile_scales as study
from v2.predictive_growth import reduction_profile_oracle as oracle
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.operation_state_graph import decode as legacy_decode


def measured(text, max_passes=64):
    g=word(text)
    return study.profile.measure(study.profile.Engine(g),g.root,max_passes=max_passes)[0]


def test_bounded_reader_keeps_original_encoding_and_legacy_summary():
    for text in ('','0','((010)1)','(0)()111',')((0))('):
        for skew in (False,True):
            raw=word(text,skew).encode(1<<20)
            g=study.decode(raw,len(raw));old=legacy_decode(raw,len(raw))
            assert g.encode(len(raw))==raw and g.summaries[g.root]==old.summaries[old.root]
            with pytest.raises(ValueError):study.decode(raw,len(raw)-1)
            for corrupt in (raw[:-1],raw+b'0',b'BROKEN!!'+raw[8:]):
                with pytest.raises(ValueError):study.decode(corrupt,128<<20)


def test_exact_copy_certificate_representation_and_corruption():
    text='((010)1)';raw=word(text,True).encode(1<<20)
    g=word(text+'0('+text+'0)1')
    cert=study.certify_copies(g,raw,len(text),1<<20)
    assert cert['copies_count']==2 and cert['status']=='certified'
    assert any(r['method']=='separate-exact-word-equality' for r in cert['copies'])
    bad=word(text+'0('+text.replace('0','1',1)+'0)1')
    with pytest.raises(ValueError):study.certify_copies(bad,raw,len(text),1<<20)


def test_finite_groups_protected_in_two_arbitrary_contexts():
    for n in range(5):
        for chars in product('01()',repeat=n):
            text=''.join(chars)
            before=measured(text)
            for combined in (text+'0('+text+'0)1',')'+text+'((1)'+text+')(0)'):
                after=measured(combined)
                residual=study.subtract_copies(before,after)
                old=oracle.census(text);new=oracle.census(combined)
                a={r['rank']:r for r in old['ranks']};b={r['rank']:r for r in new['ranks']}
                for row in residual['rows']:
                    for k in ('L','W','Z'):
                        assert row['remainder'][k]==b.get(row['rank'],{}).get(k,0)-2*a.get(row['rank'],{}).get(k,0)


def test_pure_copy_control_for_nonnegative_prefixes():
    for n in range(6):
        for chars in product('0()',repeat=n):
            text=''.join(chars);g=word(text)
            if g.summaries[g.root].low>=0:
                remainder=study.subtract_copies(measured(text),measured(text+text))
                assert remainder['totals']['remainder']==dict(L=0,W=0,Z=0)


def test_new_group_can_consume_inherited_fringe():
    old=measured('(0');new=measured('(00((00)1')
    result=study.subtract_copies(old,new)
    assert result['totals']['inherited']['L']==0 and result['totals']['remainder']['L']>0


def test_exact_distances_and_zero_denominators():
    x=study.tv({1:2,2:1},{1:1,2:2})
    assert Fraction(x['numerator'])/Fraction(x['denominator'])==Fraction(1,3)
    assert study.tv({}, {1:1}) is None and study.fraction(0,0) is None
    assert study.tv({1:2,2:1},{1:4,2:2})['numerator']=='0'


def test_complete_tail_and_negative_remainder_required():
    with pytest.raises(ValueError,match='Complete profile'):
        study.subtract_copies(measured('(((0)))',1),measured('(((0)))'*2))
    with pytest.raises(ValueError,match='Residual'):
        study.subtract_copies(measured('(0)(1)'),measured('(0)'))


def test_full_comparison_and_partial_depth_status():
    texts={22:'(0)',23:'(0)0((0)0)1',24:'(0)0((0)0)10((0)0((0)0)10)1'}
    ps={d:measured(t) for d,t in texts.items()}
    result=study.compare(ps)
    assert result['status']=='complete-comparison' and len(result['distances'])==3
    assert study.compare({22:ps[22],23:ps[23]})['status']=='partial-depth-comparison'
