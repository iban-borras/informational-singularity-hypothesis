from copy import deepcopy
from itertools import product
import pytest
from v2.predictive_growth import certified_trim as study
from v2.predictive_growth import ordered_composition_oracle as literal
from v2.predictive_growth.grammar_module_bank import word
from tests.test_first_divergence import literal_check,counts


def literal_adjusted(text,old,new):
    reduced=lambda a,b:literal.prune(literal.labelled(text[a:b],a),1)
    support=lambda seq:[(u.symbol,u.start,u.stop) for u in seq]
    o=old['dispatch']['geometry'][2];previous=None;output=''
    for chunk,row in zip(old['chunks'],new['rows']):
        a,b=chunk['input_chars'];units=reduced(a,b);drop=chunk['removed']['chars'];eligible=False
        if chunk['nonfirst']:
            u,p,prior,prior_drop=previous;v=reduced(a,p);ell=len(v)
            eligible=(support(prior)==support(reduced(u,a)+v) and support(units)==support(v+reduced(p,b))
                and len(units)>o and len(prior)-ell>=prior_drop)
            if eligible:
                assert support(prior[-ell:])==support(units[:ell])==support(v)
                assert all(unit.start>=p for unit in units[ell:drop])
                drop=ell
        assert row['eligible']==eligible and row['new_drop']==drop
        output+=''.join(u.symbol for u in units[drop:]);previous=(a,b,units,chunk['removed']['chars'])
    assert counts(output)==new['adjusted_output']
    return output


@pytest.mark.parametrize('geometry',[(100,15,5),(17,7,3),(9,5,3)])
def test_literal_ancestry_graph_rope_all_127_words(geometry):
    words=[''.join(w) for n in range(5) for w in product('0()',repeat=n)]
    words+=['((01)0)(101)1(0011)((0))10'*3,'(()0))((01)1('*3,'0'*30,'()'*20,
        '1'*10+'(000)'+'01'*5,'1'*10+'00000'+'01'*5]
    assert len(words)==127
    for text in words:
        g=word(text);e=study.trace.Engine(g);_,old=study.trace.pass_report(e,g.root,geometry,[])
        literal_check(text,geometry,[],old)
        new=study.contrast(e,g.root,old);literal_adjusted(text,old,new)
        rope=study.trace.core.Rope();root=study.trace.core.graph_to_rope(g,rope);er=study.trace.Engine(rope,True)
        assert study.contrast(er,root,old)==new


def test_positive_stitch_and_zero_contraction_control():
    for overlap,restored in [('(000)',4),('00000',0)]:
        g=word('1'*10+overlap+'01'*5);e=study.trace.Engine(g)
        _,old=study.trace.pass_report(e,g.root,(100,15,5),[]);new=study.contrast(e,g.root,old)
        assert new['complete_trim_coverage'] and new['eligible_unions']==1
        assert new['restored']['bits']==restored
        assert new['adjusted_output']==old['whole_prune']
        same=study.factorial(dict.fromkeys(('00','01','10','11'),new))
        assert all(v==0 for part in same['interaction'].values() for v in part.values())


def test_previously_trimmed_overlap_is_not_a_retained_duplicate():
    text='1111(0)00001111';g=word(text);e=study.trace.Engine(g)
    _,old=study.trace.pass_report(e,g.root,(100,7,3),[]);new=study.contrast(e,g.root,old)
    row=new['rows'][2]
    assert not row['eligible'] and row['failures']==['left_image_retained']
    assert row['new_drop']==row['old_drop']==3
    literal_adjusted(text,old,new)


@pytest.mark.parametrize('defect',['domain','schedule','pruned','removed','retained','output'])
def test_historical_binding_rejects_corruption(defect):
    g=word('1'*10+'(000)'+'01'*5);e=study.trace.Engine(g)
    _,old=study.trace.pass_report(e,g.root,(100,15,5),[]);bad=deepcopy(old)
    if defect=='domain':bad['input']['chars']+=1
    elif defect=='schedule':bad['chunks'][1]['input_chars'][0]+=1
    elif defect=='output':bad['output']['bits']+=1
    else:bad['chunks'][1][defect]['bits']+=1
    with pytest.raises(ValueError):study.contrast(e,g.root,bad)


def rows_fixture():
    rows=[]
    for c in study.CONTROLS:
        for p in ('original','shifted'):
            rows.append(dict(label=c+'_'+p,control=c,policy=p,all_four_cells_fully_certified=False,
                effects={n:dict(historical_output={'bits':100},adjusted_output={'bits':20},restored={'bits':-80}) for n in ('plan_on_reference','plan_on_control')}))
    return rows


def test_attenuation_edges_and_partial_coverage_are_separate():
    rows=rows_fixture();s=study.score(rows)
    assert s['all_four_event_effects_attenuated_80pct'] and not s['all_event_cells_fully_certified']
    rows[4]['effects']['plan_on_reference']['adjusted_output']['bits']=-20
    assert study.score(rows)['all_four_event_effects_attenuated_80pct']
    rows[4]['effects']['plan_on_reference']['adjusted_output']['bits']=-21
    assert not study.score(rows)['all_four_event_effects_attenuated_80pct']
    with pytest.raises(ValueError):study.score(rows[:-1])
