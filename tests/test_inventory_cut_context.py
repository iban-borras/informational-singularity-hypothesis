from copy import deepcopy
from fractions import Fraction
from itertools import product
import pytest

from v2.predictive_growth import inventory_cut_context as design
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.historical_bridge_certificate import model_text
from tests.test_interiteration_lineages import literal_next
from v2.predictive_growth import ordered_composition_oracle as literal


@pytest.mark.parametrize('geometry',[(10000,10000,1),(17,7,2),(9,5,1)])
def test_descriptors_match_rope_and_literal_dispatch(geometry):
    texts=[''.join(chars) for n in range(1,5) for chars in product('0()',repeat=n)]
    texts+=['((01)0)(101)1(0011)((0))10'*9,'(()0))((01)1('*7]
    for text in texts:
        g=word(text);root,offset=design.embedding(g,g.root,0)
        assert offset==1
        frame='('+text+'0)1';d=design.descriptor(g,root,geometry,2)
        r=core.Rope();node=core.graph_to_rope(g,r)
        root_r=r.join([r.literals['('],node,r.literals['0'],r.literals[')'],r.literals['1']])
        assert design.rope_descriptor(r,root_r,geometry,2)==d
        chunks=literal.dispatch(frame,*geometry)
        assert [tuple(c) for c in d['schedule']['inner']]==chunks
        for row in d['contexts']:
            p=row['point'];a=row['start'];b=row['stop']
            assert row['depth']==frame[:p].count('(')-frame[:p].count(')')
            assert row['mask']==design.mask(frame[a:b])


@pytest.mark.parametrize('width',[1,2,4,8])
def test_allowed_starts_equal_exhaustive_interval_filter(width):
    for forbidden in ([],[(0,3)],[(8,14)],[(3,5),(4,9)],[(20,25)],[(0,50)]):
        spans=design.allowed_starts(2,18,width,forbidden)
        actual=[x for a,b in spans for x in range(a,b+1)]
        expected=[x for x in range(2,18-width+1) if all(max(x,a)>=min(x+width,b) for a,b in forbidden)]
        assert actual==expected


def test_same_inventory_same_initial_descriptor_different_transient():
    text='('+'((0))1'+')'+'(010)1';g=word(text);geometry=(10000,10000,1)
    windows=[dict(id=0,start=1,stop=7),dict(id=1,start=8,stop=14)]
    changed,ledger=core.permute(g,windows,[1,0]);counter=model_text(g,changed)
    assert counter=='('+'(010)1'+')'+'((0))1'
    source_frame,_=design.embedding(g,g.root,0);changed_frame,_=design.embedding(g,changed,0)
    assert design.descriptor(g,source_frame,geometry,1)==design.descriptor(g,changed_frame,geometry,1)
    outputs=[]
    for value in (text,counter):
        w=word(value);expected,rows,state=literal_next(value,0,geometry)
        following,actual=core.next_snapshot(w,0,geometry)
        r=core.Rope();node=core.graph_to_rope(w,r);node,replay,replay_state=core.rope_next(r,node,0,geometry)
        assert rows==actual==replay and model_text(following,following.root)==r.expand(node)==expected and state==replay_state
        outputs.append(dict(depth=24,**core.observed(core.summary(following),rows,w.summaries[w.root].bits)))
    result=design.compare(outputs[1],outputs[0],True,horizon=3)
    assert result['context_transient_counterexample']
    assert not result['context_terminal_counterexample']
    assert result['terminal_bit_difference']==0
    assert any(r['total_difference']['numerator']!=0 for r in result['rows'])


def test_source_only_fixed_selection_and_admission():
    text='((01)0)(101)1(0011)((0))10'*70;g=word(text)
    geos={'original':(127,41,3),'shifted':(127,43,3)}
    result=design.admit(g,0,geos,half=1,width=8,count=4,max_pairs=16)
    ws=result['windows'];assert len(ws)==8 and all(a['stop']<=b['start'] for a,b in zip(ws,ws[1:]))
    assert {w['family'] for w in ws}=={'interior','boundary'}
    for family,entry in result['accepted'].items():
        changed=model_text(g,entry['root'],ceiling=10000)
        assert changed!=text and sorted(changed)==sorted(text)
        for i,w in enumerate(ws):
            source=ws[entry['assignment'][i]]
            assert changed[w['start']:w['stop']]==text[source['start']:source['stop']]
        for policy in geos:
            assert entry['descriptors'][policy]['schedule']==result['baseline_descriptors'][policy]['schedule']
            assert (entry['descriptors'][policy]==result['baseline_descriptors'][policy])==(family=='interior')
    assert result['status']=='admitted' and set(result['accepted'])=={'interior','boundary'}
    assert all(r['trial']<=16 for r in result['attempts'])


def test_immobile_admission_and_source_errors():
    g=word('0'*1000);geos={'original':(127,41,3),'shifted':(127,43,3)}
    result=design.admit(g,0,geos,half=1,width=8,count=4,max_pairs=16)
    assert result['status']=='bounded-feasibility-stop' and not result['accepted'] and not result['attempts']
    with pytest.raises(ValueError,match='Geometry'):design.schedule(g,g.root,(10,3,4))
    with pytest.raises(ValueError,match='seams'):design.windows(1000,{'original':{'schedule':{'inner':[]}}},count=4)


@pytest.mark.parametrize('defect',['terminal','count','order','chain','stop'])
def test_response_corruption_rejected(defect):
    g=word('((01)0)(101)1');following,rows=core.next_snapshot(g,0,(17,7,2))
    obs=dict(depth=24,**core.observed(core.summary(following),rows,g.summaries[g.root].bits));bad=deepcopy(obs)
    if defect=='terminal':bad['terminal_bits']+=1
    if defect=='count':bad['predecessor_bits']+=1
    if defect=='order':bad['pass_curve'][0]['pass_number']+=1
    if defect=='chain':bad['pass_curve'][1]['input_chars']+=1
    if defect=='stop':bad['pass_curve'][0]['had_changes']=False
    with pytest.raises(ValueError):design.compare(bad,obs,True)


def test_prefix_coverage_and_exact_components():
    observations=[]
    for text in ('((01)0)(101)1','((01)0)((101)1)'):
        g=word(text);following,rows=core.next_snapshot(g,0,(17,7,2))
        observations.append(dict(depth=24,**core.observed(core.summary(following),rows,g.summaries[g.root].bits)))
    a,b=observations;result=design.compare(a,b,False)
    assert result['missing_prefixes']
    for row in result['rows']:
        n=a['predecessor_bits'];ka=row['control_included'];kb=row['baseline_included']
        da=sum(x['output_bits'] for x in a['pass_curve'][:ka]);db=sum(x['output_bits'] for x in b['pass_curve'][:kb])
        def q(name):v=row[name];return Fraction(v['numerator'],v['denominator'])
        assert q('total_difference')==Fraction(da-db,n)
        assert q('total_difference')==q('terminal_reference_difference')+q('excess_difference')


def test_four_small_trajectories_and_descriptor_replay(tmp_path,monkeypatch):
    import hsi_v2_b_inventory_cut_context as run
    text='((01)0)(101)1(0011)((0))10'*70;g=word(text)
    geometries={'original':(127,41,3),'shifted':(127,43,3)}
    monkeypatch.setattr(run,'GEOMETRIES',geometries)
    monkeypatch.setitem(run.LIMITS,'halo',1)
    admission=design.admit(g,0,geometries,half=1,width=8,count=4,max_pairs=16)
    b=run.Budget(tmp_path);index=0
    for family,entry in admission['accepted'].items():
        payload=g.encode(1<<20,entry['root']);value=model_text(g,entry['root'],ceiling=10000)
        run.rope_check(b,family,payload,0,entry['descriptors'],entry['summary'])
        for policy,geometry in geometries.items():
            index+=1;obs=run.evolve(b,family+'_'+policy,payload,0,geometry,entry['summary'],index)
            expected,rows,state=literal_next(value,0,geometry)
            assert obs['pass_curve']==rows
            assert obs['bits']==sum(c in '01' for c in expected) and obs['ones']==expected.count('1')
            assert obs['chars']==len(expected)
    assert index==4
