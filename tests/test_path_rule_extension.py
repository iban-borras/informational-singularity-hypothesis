import json
import random
from pathlib import Path

import pytest
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import path_rule_extension as study
from v2.predictive_growth import path_rule_extension_validation as check

VIEW=Path(__file__).resolve().parents[1]/'results/hsi_v2/balanced_context_forecasts/B22_train_B23_B24_balanced_two1024_20261106/old_copy1_22_view.json'
V=json.loads(VIEW.read_text())
V['paths'] += [study.transform(V['paths'][i]) for i in (0,2)]


def oracle(text):
    """Literal stack and parent chains, independent of compressed forest summaries."""
    groups=[];stack=[]
    for j,char in enumerate(text):
        if char=='(':
            g=dict(start=j,parent=stack[-1] if stack else None,children=[],bits=0,ones=0,rank=0,bottom=0,stop=None,W=0,Z=0,value=0)
            if stack:stack[-1]['children'].append(g)
            groups.append(g);stack.append(g)
        elif char==')':
            if not stack:continue
            g=stack.pop();g['stop']=j+1;cs=g['children'];w=g['bits']+len(cs)
            if w and all(c['rank'] for c in cs):
                high=max((c['rank'] for c in cs),default=0);mx=[c for c in cs if c['rank']==high]
                g['rank']=high+1;g['bottom']=mx[0]['bottom'] if len(mx)==1 else g['rank']
                g['W']=w;g['value']=int(g['ones']+sum(c['value'] for c in cs)==w);g['Z']=g['ones']+sum(c['value'] for c in cs)-g['value']
        elif stack:stack[-1]['bits']+=1;stack[-1]['ones']+=int(char)
    out=dict(table=[[0]*8 for _ in range(7)],path_counts=[0]*7,content_counts=[0]*8,rank2=dict(L=0,W=0,Z=0),eligible_rank2=0)
    for g in groups:
        if g['rank']!=2:continue
        for k,val in (('L',1),('W',g['W']),('Z',g['Z'])):out['rank2'][k]+=val
        ok=g['bottom']==1 and len(g['children'])==1 and sum(c['value'] for c in g['children'])==0 and g['value']==0
        word=text[g['start']:g['stop']];ci=V['contents'].index(word) if word in V['contents'] else None
        if ci is not None:assert ok;out['content_counts'][ci]+=1
        if not ok:continue
        out['eligible_rank2']+=1;path=[];child=g;parent=g['parent']
        while parent and parent['rank']:
            others=[c['rank'] for c in parent['children'] if c is not child];rival=max(others,default=0)
            unique=child['rank']>rival;path.append([child['rank'],parent['rank'],rival,unique])
            if not unique:break
            child=parent;parent=parent['parent']
        if path in V['paths']:
            p=V['paths'].index(path);out['path_counts'][p]+=1
            if ci is not None:out['table'][p][ci]+=1
    return out


def compressed(text,raw=None):
    c=study.ExactCensus(V['contents'],V['paths']);f,_,_=c.parse(engines.literal_graph(text).encode(128<<20) if raw is None else raw)
    a=study.measure(c,f);assert a==check.measure(c,f);study.coverage(a)
    return a,c


def compare(text,raw=None):
    a,c=compressed(text,raw);assert a==oracle(text)
    return a,c


def branch(rank):return '('*rank+'0'+')'*rank


def wrap(word,path):
    for child,parent,rival,unique in path:word='('+word+branch(rival)+')'
    return word


@pytest.mark.parametrize('g',range(7))
def test_all56_types(g):
    for j,word in enumerate(V['contents']):
        a,_=compare(wrap(word,V['paths'][g]));assert a['table'][g][j]==1


def test_wrong_rivals_ties_multiple_children_and_bit_order():
    word=V['contents'][0];path=V['paths'][0]
    wrong=[row[:] for row in path];wrong[0][2]=0
    # No rival at first prefix; group rank remains3 but exactpath must fail.
    candidate='('+word+')'
    for row in path[1:]:candidate='('+candidate+branch(row[2])+')'
    a,_=compare(candidate);assert not any(map(sum,a['table']))
    tied='('+word+word+')';compare('('+tied+branch(5)+')')
    a,_=compare('('+word+word+branch(3)+')');assert a['table'][3][0]==2
    altered=word.replace('0010','0100',1);assert altered!=word and altered.count('1')==word.count('1')
    a,c=compare(wrap(word,V['paths'][3])+wrap(altered,V['paths'][3]));assert a['table'][3][0]==1 and a['path_counts'][3]==2
    assert c.run(2,0)!=c._run(2,1,'01') and c._run(2,1,'01')!=c._run(2,1,'10')
    with pytest.raises(ValueError):c.run(2,1)


def test_blocked_and_open_parents_and_literal_cap():
    w=wrap(V['contents'][-1],V['paths'][0])
    for text in (w,')'+w+'(',w[:-1],'(()'+w+')','('+w,'('+w+')','((0))','()','',')(()0('):compare(text)
    _,c=compare(w);assert all((s<=281)==(v is not None) for s,v in zip(c.sizes,c.words))
    assert len(V['contents'][-1])==281


def test_reassociation_and_copies():
    text='0'+wrap(V['contents'][2],V['paths'][0])+')('+wrap(V['contents'][3],V['paths'][2])
    a,c=compare(text);rng=random.Random(61106)
    for _ in range(8):
        c=study.ExactCensus(V['contents'],V['paths']);parts=[]
        for char in text:parts.append((0,0,-1) if char=='(' else (-1,0,0) if char==')' else (0,c.run(1,int(char)),0))
        while len(parts)>1:
            i=rng.randrange(len(parts)-1);parts[i:i+2]=[c.join(parts[i],parts[i+1])]
        assert study.measure(c,parts[0])==check.measure(c,parts[0])==a
    unit=wrap(V['contents'][0],V['paths'][0]);g=engines.literal_graph(unit)
    for _ in range(32):g.root=g.cat(g.root,g.root)
    actual,c=compressed('',g.encode(128<<20));expected=oracle(unit)
    def scale(v):return {k:scale(x) for k,x in v.items()} if isinstance(v,dict) else [scale(x) for x in v] if isinstance(v,list) else v*2**32
    assert actual==scale(expected);assert len(c.nodes)<500
    assert study.residual(expected,oracle(unit+unit))=={k:([ [0]*8 for _ in range(7)] if k=='table' else [0]*len(v) if isinstance(v,list) else dict(L=0,W=0,Z=0) if k=='rank2' else 0) for k,v in expected.items()}
    with pytest.raises(ValueError):study.residual(expected,expected)


def test_random_bounded_literal_fragments():
    rng=random.Random(611062)
    for _ in range(60):
        text=''.join(rng.choices('01()',k=80))+wrap(rng.choice(V['contents']),rng.choice(V['paths']))+''.join(rng.choices('01()',k=80))
        compare(text)


def test_exact_copy_identity_gate():
    import copy
    import hsi_v2_b_global_type_census as runner
    before=dict(sha256='old',summary=dict(chars=10,bits=4,ones=2,delta=0,low=0))
    after=dict(sha256='new',summary=dict(chars=30,bits=12,ones=6,delta=0,low=0))
    cert=dict(status='certified',copies_count=2,predecessor_chars=10,predecessor_sha256='old',source_sha256='new',source_summary=after['summary'],copies=[dict(start=s,stop=s+10,method='byte-identical',slice_sha256='old',split_pairs=0) for s in (0,12)])
    runner.check_copy(cert,before,after)
    for key,value in (('slice_sha256','wrong'),('start',11),('split_pairs',1),('method','summary-equal')):
        bad=copy.deepcopy(cert);bad['copies'][1][key]=value
        with pytest.raises(ValueError):runner.check_copy(bad,before,after)


def test_new_prefix_exact_rival_and_stop7():
    w=V['contents'][0];path=V['paths'][5]
    for rival in (2,3,4,5):
        p=[row[:] for row in path];p[2][2]=rival
        a,_=compare(wrap(w,p));assert a['table'][5][0]==int(rival==3)
    prefix=wrap(w,path[:-1]);a,_=compare('('+prefix+prefix+branch(6)+')');assert a['table'][5][0]==2
    for text in (wrap(w,path)[:-1],'('+prefix+'())','('+prefix,')'+wrap(w,path)+'('):compare(text)


def test_old40_reproduced_on_extended_fixture():
    from v2.predictive_growth import global_type_census as old
    text=''.join(wrap(w,p) for p in V['paths'] for w in V['contents'])
    raw=engines.literal_graph(text).encode(128<<20);new,_=compare(text)
    c=old.ExactCensus(V['contents'],V['paths'][:5]);f,_,_=c.parse(raw);previous=old.measure(c,f)
    for k in ('rank2','eligible_rank2','content_counts'):assert previous[k]==new[k]
    assert previous['table']==new['table'][:5] and previous['path_counts']==new['path_counts'][:5]


def evaluation_fixture():
    old={d:dict(table=[[10000]*8 for _ in range(5)],path_counts=[100000]*5) for d in ('22','23','24')}
    pred=study.contract(dict(contents=V['contents'],paths=V['paths'][:5]),old)
    counts={d:dict(table=[[10000]*8 for _ in range(7)],path_counts=[100000]*7) for d in ('22','23','24')}
    return pred,counts


def test_fixed_criteria_exact_boundary_direction_and_baseline():
    import copy
    pred,counts=evaluation_fixture();counts['23']['table'][5][0]-=8
    out=study.evaluate(pred,counts);check.validate_evaluation(pred,counts,out);assert out['primary_pass_count']==4 and out['cases'][0]['relative_L1']==dict(numerator=1,denominator=10000)
    counts['23']['table'][5][0]-=1
    out=study.evaluate(pred,counts);check.validate_evaluation(pred,counts,out);assert out['primary_pass_count']==3 and out['primary_verdict']=='does-not-pass-prespecified-criterion'
    pred,counts=evaluation_fixture();counts['23']['table'][5][0]+=1
    out=study.evaluate(pred,counts);check.validate_evaluation(pred,counts,out);assert out['primary_pass_count']==4 and out['directional_verdict']=='nonpositive-direction-does-not-hold' and out['direction_counts']['positive']==1
    pred,counts=evaluation_fixture();counts['22']['table'][5]=[5000]*8
    out=study.evaluate(pred,counts);check.validate_evaluation(pred,counts,out);assert out['cases'][0]['precision_pass'] and not out['cases'][0]['strictly_beats_copy'] and out['primary_pass_count']==3
    pred,counts=evaluation_fixture();counts['23']['table'][5][0]=0
    out=study.evaluate(pred,counts);check.validate_evaluation(pred,counts,out);assert out['cases'][0]['zero_observed_cells']==1 and not out['cases'][0]['primary_pass']
    pred,counts=evaluation_fixture();pred['cases'][0]['prediction']=[0]*8
    with pytest.raises(ValueError):study.evaluate(pred,counts)
