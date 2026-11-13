from copy import deepcopy
from fractions import Fraction
from itertools import product

import pytest

from v2.predictive_growth import terminal_excess as core
from v2.predictive_growth.policy_cross import analyse as factorial, SUBJECTS, POLICIES
from v2.predictive_growth.equal_pass import fraction


def observation(depth, n, values, initial_chars):
    rows=[]; chars=initial_chars
    for j,value in enumerate(values):
        out=value+4
        rows.append(dict(pass_number=j+1,input_chars=chars,output_chars=out,output_bits=value,
                         output_ones=0,had_changes=j<len(values)-1))
        chars=out
    mass=sum(values[:-1]); bits=2*n+3+mass
    return dict(depth=depth,chars=bits+2,bits=bits,ones=0,delta=0,low=0,passes=len(rows),
        predecessor_bits=n,direct_inherited_bits=2*n,literal_bits=3,transformed_bits=mass,
        terminal_bits=values[-1],terminal_ones=0,pass_curve=rows)


def cells():
    out=[]
    for i,subject in enumerate(SUBJECTS):
        for hi,h in enumerate(POLICIES):
            source=observation(23,100,[20+i+hi,3,3],204)
            for pi,p in enumerate(POLICIES):
                values=[13+i,7+hi,9+pi,9+pi] if i%2 else [13+i,9+pi,9+pi]
                obs=observation(24,source['bits'],values,source['chars']+4)
                out.append(dict(subject=subject,inherited=h,current=p,status='verified-observables',reused=h==p,
                    source_sha256=f'{subject}:{h}',source_terminal_state=0,terminal_state=0,
                    source_observation=source,observation=obs,inherited_intervals=[],direct_lineages=[]))
    return out


def test_signed_excess_and_own_stopping_counts():
    data=cells(); old=factorial(data); report=core.analyse(data,old)
    assert core.verify(report,data,old)==34*len(report['rows'])+20
    assert any(r['negative_excess_passes'] for r in report['cells'])
    row=next(r for r in report['rows'] if r['subject']=='A_rotate' and r['k']=='stopped')
    assert row['included_pass_counts']['OO']==dict(control=3,baseline=2)
    o=observation(24,100,[5,5,5],20)
    assert core.components(o,2)==dict(total=Fraction(1,10),terminal_reference=Fraction(1,10),excess=0)
    with pytest.raises(ValueError):core.components(o,3)


def test_zero_total_with_nonzero_cancelling_components():
    a=core.components(observation(24,100,[9,3,3],20),2)
    b=core.components(observation(24,100,[7,5,5],20),2)
    assert a['total']-b['total']==0
    assert a['terminal_reference']-b['terminal_reference']==Fraction(-4,100)
    assert a['excess']-b['excess']==Fraction(4,100)


@pytest.mark.parametrize('defect',['fraction','decimal','sign','contrast','count','row','coverage','terminal','diagnostic'])
def test_report_corruption_rejected(defect):
    data=cells(); old=factorial(data); report=core.analyse(data,old); row=report['rows'][0]
    if defect=='fraction':row['parts']['excess']['effects']['OO']['numerator']+=1
    if defect=='decimal':row['parts']['excess']['effects']['OO']['decimal']+=1
    if defect=='sign':row['parts']['excess']['signs']['OO']=9
    if defect=='contrast':row['parts']['terminal_reference']['contrasts']['interaction']['numerator']+=1
    if defect=='count':row['included_pass_counts']['OO']['control']+=1
    if defect=='row':report['rows'].pop()
    if defect=='coverage':report['common_k']+=1
    if defect=='terminal':report['cells'][0]['terminal_bits']+=1
    if defect=='diagnostic':report['cells'][0]['negative_excess_passes']=[99]
    with pytest.raises(ValueError):core.verify(report,data,old)


@pytest.mark.parametrize('defect',['terminal','denominator','pass','prior'])
def test_source_corruption_rejected(defect):
    data=cells(); old=factorial(data)
    if defect=='terminal':data[0]['observation']['terminal_bits']+=1
    if defect=='denominator':data[0]['observation']['predecessor_bits']=0
    if defect=='pass':data[0]['observation']['pass_curve'][0]['pass_number']=2
    if defect=='prior':old['rows'][0]['cells']['OO']['effect']['numerator']+=1
    with pytest.raises(ValueError):core.analyse(data,old)


def mask(text):return ''.join('*' if c in '01' else c for c in text)


@pytest.mark.parametrize('geometry',[(10000,10000,1),(17,7,2),(9,5,1)])
def test_mask_factorization_two_generations_three_engines(geometry):
    from v2.predictive_growth import interiteration_lineages as engines
    from v2.predictive_growth.grammar_module_bank import word
    from v2.predictive_growth.historical_bridge_certificate import model_text
    from tests.test_interiteration_lineages import literal_next
    templates=[''.join(t) for n in range(1,4) for t in product('*()',repeat=n) if '*' in t]
    templates+=['(**)(**)','((**)*)(*)','(**)*)(**)(*']
    for template in templates:
        expected_masks=None
        for assignment in product('01',repeat=template.count('*')):
            for initial in (0,1):
                it=iter(assignment); text=''.join(next(it) if c=='*' else c for c in template)
                state=initial; trajectory=[]
                for _ in range(2):
                    literal,rows,next_state=literal_next(text,state,geometry)
                    g=word(text); graph,actual=engines.next_snapshot(g,state,geometry)
                    rope=engines.Rope(); node=engines.graph_to_rope(g,rope)
                    node,replay,replay_state=engines.rope_next(rope,node,state,geometry)
                    assert actual==replay==rows and replay_state==next_state
                    assert model_text(graph,graph.root)==rope.expand(node)==literal
                    trajectory.append((mask(literal),[{k:v for k,v in r.items() if k!='output_ones'} for r in rows]))
                    text,state=literal,next_state
                if expected_masks is None:expected_masks=trajectory
                assert trajectory==expected_masks


def test_content_witness_equal_mask_equal_counts():
    from v2.predictive_growth.historical_rope import Rope,legacy_hybrid_pass
    from v2.predictive_growth.grammar_module_bank import word
    from v2.predictive_growth.interiteration_lineages import graph_to_rope
    outputs=[]
    for text in ('(00)(11)','(01)(01)'):
        r=Rope(); node=graph_to_rope(word(text),r); following,_,_=legacy_hybrid_pass(r,node,10000,10000,1)
        outputs.append(r.expand(following))
    assert outputs==['01','00'] and [len(s) for s in outputs]==[2,2]
