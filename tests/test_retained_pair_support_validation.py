from itertools import combinations,product
import copy
import pytest

from v2.predictive_growth import retained_pair_support_validation as v
from v2.predictive_growth import retained_pair_support as p
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.historical_rope import Rope
from hsi_v2_b_profile_intensity import literal_graph


def rows(spans):
    return [dict(source=list(s),target=[i,i+1]) for i,s in enumerate(spans)]


def test_sweep_matches_exhaustive_small_integer_coverage():
    intervals=list(combinations(range(-2,7),2))
    for spans in product(intervals,repeat=2):
        r=v.diagnose(rows(spans),[0,4],[0,2])
        multiplicity={i:sum(a<=i<b for a,b in spans) for i in range(-2,6)}
        assert r['missing_chars']==sum(multiplicity[i]==0 for i in range(4))
        assert r['duplicated_source_excess']==sum(max(0,multiplicity[i]-1) for i in range(4))
        assert r['outside_source_mass']==sum(n for i,n in multiplicity.items() if i not in range(4))
        assert r['ordered_source_exact']==(spans[0][0]==0 and spans[0][1]==spans[1][0] and spans[1][1]==4)


def test_same_union_reordered_or_duplicated_is_not_exact():
    for spans in [((2,4),(0,2)),((0,4),(0,4)),((-1,2),(2,5))]:
        r=v.diagnose(rows(spans),[0,4],[0,2])
        assert not r['missing_intervals'] and not r['ordered_source_exact']


def test_target_gap_is_not_source_gap():
    r=rows([(0,2),(2,4)]);r[1]['target']=[2,3]
    d=v.diagnose(r,[0,4],[0,3])
    assert d['ordered_source_exact'] and not d['target_partition_exact']


@pytest.mark.parametrize('source,target,status,reason',[
    ('((11))','(1)','equal',None),
    ('((00))','((00))','different','length'),
    ('((00))','(1)','different','ordered-content'),
])
def test_actual_global_P_comparison(source,target,status,reason):
    rope=Rope();r0=rope.text(source);g=literal_graph(target)
    result=p.compare(rope,r0,g,g.root,[0,len(source)],[0,len(target)])
    assert result['status']==status
    if reason:assert result['reason']==reason


def test_exact_support_does_not_force_P_word_equality():
    word='((00))';rope=Rope();r0=rope.text(word);report=dict(chunks=[
        dict(id=0,input=[0,3],output=[0,3],drop=0),dict(id=1,input=[3,6],output=[3,6],drop=0)],output_counts=dict(chars=6))
    # Cutting inside the original leaf prevents fragmentwise collapse.
    left,_=rope.prune(rope.sub(r0,0,3));right,_=rope.prune(rope.sub(r0,3,6))
    assert rope.expand(rope.join([left,right]))==word
    support=lineage.backward(rope,r0,report,0,6);g=literal_graph(word)
    result=dict(key='0:6',source_span=[0,6],output_span=[0,6],memberships=[0],support=support,
        metrics=p.metrics(support,[0,6],[0,6]),word_comparison=p.compare(rope,r0,g,g.root,[0,6],[0,6]))
    site=dict(key='0:6',pair_status='same-source-pair',open_origin=dict(source=0),close_origin=dict(source=5),output_span=[0,6],memberships=[0])
    checked=v.validate([site],[result],report)
    assert checked['summary']['exact_support']==1
    assert checked['summary']['word_comparisons']=={'different':1}
    bad=copy.deepcopy(result);bad['metrics']['missing_source_chars']=1
    with pytest.raises(ValueError):v.validate([site],[bad],report)


def test_unknown_oracle_failure_is_not_inequality(monkeypatch):
    rope=Rope();r0=rope.text('((00))');g=literal_graph('(0)')
    def fail(*args):raise ValueError('integrity defect')
    monkeypatch.setattr(p.scales,'equal_words',fail)
    with pytest.raises(ValueError,match='integrity defect'):p.compare(rope,r0,g,g.root,[0,6],[0,3])
