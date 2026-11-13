"""B6eb independent small-word coverage oracle, including blocked boundaries."""
import pytest
from hsi_v2_b_profile_intensity import literal_graph
from v2.predictive_growth.compressed_chains import Census
from v2.predictive_growth.joint_cohort import Index


def literal_groups(word):
    stack=[];closed=[]
    for pos,char in enumerate(word):
        if char=='(':stack.append(dict(start=pos,bits=0,children=[]))
        elif char==')' and stack:
            row=stack.pop();ranks=row['children']
            rank=1+max(ranks,default=0) if (row['bits'] or ranks) and all(ranks) else 0
            closed.append(dict(start=row['start'],stop=pos+1,rank=rank))
            if stack:stack[-1]['children'].append(rank)
        elif char in '01' and stack:stack[-1]['bits']+=1
    return sorted(closed,key=lambda r:r['start'])


@pytest.mark.parametrize('word',[
    '(0(1)(01))((1)0)',
    '(()(1))((0)())',
    '))(0(1))((1)(0',
    '((0)(1))(())(()',
    '001101',
])
def test_all_seam_ancestors_match_independent_literal_stack(word):
    g=literal_graph(word);c=Census();fragment,_,_=c.parse(g.encode(1<<20));index=Index(c,fragment)
    expected=literal_groups(word)
    for seam in range(1,len(word)):
        actual=[{k:r[k] for k in ('start','stop','rank')} for r in index.groups(seam,seam+1,contains=seam)]
        assert actual==[r for r in expected if r['start']<seam<r['stop']]


def test_same_physical_group_can_belong_to_multiple_seams():
    word='(0(1)0)';g=literal_graph(word);c=Census();fragment,_,_=c.parse(g.encode(1<<20));index=Index(c,fragment)
    memberships={}
    for seam in (1,3,5):
        for r in index.groups(seam,seam+1,contains=seam):
            memberships.setdefault((r['start'],r['stop']),[]).append(seam)
    assert memberships[(0,len(word))]==[1,3,5]
    assert memberships[(2,5)]==[3]
