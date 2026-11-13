from copy import deepcopy
import pytest

from v2.predictive_growth import inventory_cut_context as design
from v2.predictive_growth import inventory_cut_context_readout as check
from v2.predictive_growth.grammar_module_bank import word


def test_piece_certificate_rejects_wrong_assignment_and_changed_word():
    g=word('('+'((0))1'+')'+'(010)1');ws=[dict(id=0,start=1,stop=7),dict(id=1,start=8,stop=14)]
    root,_=check.core.permute(g,ws,[1,0]);h=check.core.graph.decode(g.encode(1<<20,root),1<<20)
    rows=check.partition_check(g,h,ws,[1,0]);assert len(rows)==4
    assert sum(r['target'][1]-r['target'][0] for r in rows)==14
    with pytest.raises(ValueError,match='unresolved'):check.partition_check(g,h,ws,[0,1])
    with pytest.raises(ValueError,match='unresolved'):check.partition_check(g,word('('+'(000)1'+')'+'((0))1'),ws,[1,0])


def test_arithmetic_check_rejects_wrong_component_and_coverage():
    values=[]
    for text in ('((01)0)(101)1','((01)0)((101)1)'):
        g=word(text);following,rows=check.core.next_snapshot(g,0,(17,7,2))
        values.append(check.core.observed(check.core.summary(following),rows,g.summaries[g.root].bits))
    a,b=values;c=design.compare(a,b,True)
    assert check.comparison_check(a,b,c)==1+3*len(c['rows'])
    bad=deepcopy(c);bad['rows'][0]['excess_difference']['numerator']+=1
    with pytest.raises(ValueError,match='arithmetic'):check.comparison_check(a,b,bad)
    bad=deepcopy(c);bad['missing_prefixes']=[]
    with pytest.raises(ValueError,match='coverage'):check.comparison_check(a,b,bad)
