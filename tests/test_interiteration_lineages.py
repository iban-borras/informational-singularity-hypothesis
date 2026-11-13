from itertools import product
import pytest

from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth import ordered_provenance_oracle as literal
from v2.predictive_growth.historical_bridge_certificate import model_text


def literal_next(text,state,geometry):
    base=text+str(state);frame='('+base+')1';parts=[base];rows=[]
    for number in range(1,101):
        parts.append(frame)
        tokens,schedule=literal.hybrid(literal.source(frame,'x'),geometry,'H')
        following=''.join(t['symbol'] for t in tokens)
        changed=any(literal.MATCH.search(frame[r[3]:r[4]]) for r in schedule)
        rows.append(dict(pass_number=number,input_chars=len(frame),output_chars=len(following),
            output_bits=sum(c in '01' for c in following),output_ones=following.count('1'),had_changes=changed))
        if not changed or len(following)<=1:return ''.join(parts),rows,int('0' not in following)
        frame=following
    raise AssertionError('Literal pass ceiling')


@pytest.mark.parametrize('geometry',[(10000,10000,1),(17,7,2),(9,5,1)])
def test_two_iterations_literal_graph_and_rope(geometry):
    for n in range(1,4):
        for chars in product('01()',repeat=n):
            text=''.join(chars);g=word(text);rope=core.Rope();node=core.graph_to_rope(g,rope);state=0
            for _ in range(2):
                expected,rows,next_state=literal_next(text,state,geometry)
                following,actual=core.next_snapshot(g,state,geometry)
                node,independent,terminal=core.rope_next(rope,node,state,geometry)
                assert actual==independent==rows
                assert model_text(following,following.root)==rope.expand(node)==expected
                assert terminal==next_state
                observation=core.observed(core.summary(following),actual,g.summaries[g.root].bits)
                assert observation['transformed_bits']==sum(r['output_bits'] for r in rows[:-1])
                text,g,state=expected,following,next_state


def test_structural_control_is_active_in_asymmetric_context():
    text='('+'((0))1'+')'+'(010)1';g=word(text)
    windows=[dict(id=0,start=1,stop=7),dict(id=1,start=8,stop=14)]
    controls=core.controls(g,windows);assert controls[0]['assignment']==[1,0]
    root,ledger=core.permute(g,windows,[1,0]);changed=core.graph.decode(g.encode(1<<20,root),1<<20)
    assert model_text(changed,changed.root)=='('+'(010)1'+')'+'((0))1'
    original,rows=core.next_snapshot(g,0,(10000,10000,1))
    counter,other=core.next_snapshot(changed,0,(10000,10000,1))
    assert rows!=other and original.summaries[original.root].bits!=counter.summaries[counter.root].bits
    assert ledger[0]['origin']==1


def test_selector_bounds_determinism_and_no_overlap():
    windows=core.selection(90362617148)
    assert windows==core.selection(90362617148) and len(windows)==16
    for w in windows:assert w['stratum'][0]<=w['start']<w['stop']<=w['stratum'][1]
    assert all(a['stop']<=b['start'] for a,b in zip(windows,windows[1:]))
    with pytest.raises(ValueError):core.selection(10)


def test_immobile_control_and_invalid_assignment():
    g=word('(0)11)');ws=[dict(id=0,start=0,stop=3),dict(id=1,start=3,stop=6)]
    assert all(c['assignment']==[0,1] for c in core.controls(g,ws))
    with pytest.raises(ValueError):core.permute(g,ws,[1,0])
    with pytest.raises(ValueError):core.permute(g,ws,[0,0])


def test_lossless_conversions_and_large_uniform_run():
    for text in ('((010)11)0)(','0','(()1'):
        g=word(text);r=core.Rope();node=core.graph_to_rope(g,r);back=core.rope_to_graph(r,node)
        assert model_text(back,back.root)==r.expand(node)==text
    g=core.graph.Graph();g.root=g.add(core.graph.RUN,(1<<30,0));r=core.Rope()
    node=core.graph_to_rope(g,r);assert r.nodes[node].chars==1<<30 and len(r.nodes)<50


def test_separate_exact_binding_rejects_wrong_word():
    import hsi_v2_b_interiteration_lineages as runner
    from types import SimpleNamespace
    b=SimpleNamespace(guard=lambda:None)
    a=word('((0101))',skew=False).encode(1<<20)
    z=word('((0101))',skew=True).encode(1<<20)
    assert runner.equal_payloads(a,z,b)['method']=='separate-exact-word-equality'
    with pytest.raises(ValueError):runner.equal_payloads(a,word('((0110))').encode(1<<20),b)


def test_rope_wrapper_preserves_node_ceiling():
    import hsi_v2_b_interiteration_lineages as runner
    from types import SimpleNamespace
    rope=runner.make_rope(SimpleNamespace(guard=lambda:None));rope.max_nodes=1
    with pytest.raises(RuntimeError,match='ceiling'):rope.guard()
