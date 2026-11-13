from copy import deepcopy
from itertools import product
import pytest
from v2.predictive_growth import trim_ancestry as study
from v2.predictive_growth import ordered_composition_oracle as literal
from v2.predictive_growth.grammar_module_bank import word
from tests.test_first_divergence import counts


def oracle(units,p):
    parts=dict(overlap=[],outside=[],mixed=[])
    for u in units:
        key='overlap' if u.stop<=p else 'outside' if u.start>=p else 'mixed'
        parts[key].append(u)
    return {k:counts(''.join(u.symbol for u in v)) for k,v in parts.items()}


def engines(text):
    g=word(text);r=study.trace.core.Rope();rr=study.trace.core.graph_to_rope(g,r)
    return [(study.trace.Engine(g),g.root),(study.trace.Engine(r,True),rr)]


def test_all_seams_and_removed_prefixes_1365_short_words():
    words=[''.join(w) for n in range(6) for w in product('01()',repeat=n)]
    assert len(words)==1365
    for text in words:
        if len(text)<2:continue
        units=literal.prune(literal.labelled(text),1)
        for e,root in engines(text):
            node=e.prune(root)
            for p in range(1,len(text)):
                for drop in range(len(units)+1):
                    result=study.classify(e,root,0,p,len(text),node,drop)
                    assert result['categories']==oracle(units[:drop],p)
                    crosses=[u for u in units if u.start<p<u.stop]
                    assert len(crosses)<=1
                    assert result['support']==([crosses[0].start,crosses[0].stop] if crosses else None)
                    assert result['pruned_offset']==sum(u.stop<=p for u in units)


@pytest.mark.parametrize('geometry',[(100,15,5),(17,7,3),(9,5,3)])
def test_complete_census_literal_127_words_and_b6aq_subset(geometry):
    words=[''.join(w) for n in range(5) for w in product('0()',repeat=n)]
    words+=['((01)0)(101)1(0011)((0))10'*3,'(()0))((01)1('*3,'0'*30,'()'*20,
        '1'*10+'(000)'+'01'*5,'1'*10+'00000'+'01'*5]
    for text in words:
        (e,root),(er,rr)=engines(text)
        _,old=study.trace.pass_report(e,root,geometry,[]);aq=study.prior.contrast(e,root,old)
        new=study.census(e,root,old,aq)
        assert new==study.census(er,rr,old,aq)
        totals={k:counts('') for k in study.KINDS};previous=None
        for chunk,row in zip(old['chunks'],new['rows']):
            a,b=chunk['input_chars'];units=literal.prune(literal.labelled(text[a:b],a),1);drop=chunk['removed']['chars']
            expected=oracle(units[:drop],previous) if chunk['nonfirst'] else {k:counts('') for k in study.KINDS}
            assert row['categories']==expected
            for k in study.KINDS:
                for f in study.FIELDS:totals[k][f]+=expected[k][f]
            previous=b
        assert new['categories']==totals
        assert new['outside_restored_counts']=={f:old['output'][f]+totals['outside'][f] for f in study.FIELDS}
        same=study.factorial(dict.fromkeys(('00','01','10','11'),new))
        assert all(v==0 for part in same['interaction'].values() for v in part.values())


def test_mixed_syntactic_support_even_when_all_operands_on_one_side():
    for text,p in [('(111)',1),('(111)',4),('(001)',2)]:
        for e,root in engines(text):
            r=study.classify(e,root,0,p,len(text),e.prune(root),1)
            assert r['categories']['mixed']==counts('0' if '0' in text else '1')
            assert r['categories']['outside']==r['categories']['overlap']==counts('')


def test_crossed_plan_census():
    a='((01)0)(101)1(0011)((0))10'*3;b=a[::-1]
    for geometry in [(17,7,3),(100,15,5)]:
        e,root=engines(a)[0];other,br=engines(b)[0]
        schedule=other.descriptor(br,geometry,lambda:None)['schedule']
        _,old=study.trace.pass_report(e,root,geometry,[],forced=schedule)
        aq=study.prior.contrast(e,root,old);new=study.census(e,root,old,aq)
        for row in new['rows']:
            x,y=row['input_chars'];units=literal.prune(literal.labelled(a[x:y],x),1)
            if row['nonfirst']:assert row['categories']==oracle(units[:row['drop']],row['proof']['point'])


@pytest.mark.parametrize('defect',['input','schedule','pruned','removed','retained','output','aq_subset','aq_seam'])
def test_rejects_historical_and_certified_corruption(defect):
    e,root=engines('1'*10+'(000)'+'01'*5)[0]
    _,old=study.trace.pass_report(e,root,(100,15,5),[]);aq=study.prior.contrast(e,root,old)
    if defect=='input':old['input']['chars']+=1
    elif defect=='schedule':old['chunks'][1]['input_chars'][0]+=1
    elif defect=='output':old['output']['bits']+=1
    elif defect=='aq_subset':aq['rows'][1]['restored']['bits']+=1
    elif defect=='aq_seam':aq['rows'][1]['proof']['right_seam']['crosses']=True
    else:old['chunks'][1][defect]['bits']+=1
    with pytest.raises(ValueError):study.census(e,root,old,aq)


def score_fixture():
    return [dict(label=c+'_'+p,control=c,policy=p,
        effects={n:dict(historical_output={'bits':100},outside_restored_counts={'bits':20}) for n in ('plan_on_reference','plan_on_control')},
        mixed_treatment_envelopes={n:[19,21] for n in ('plan_on_reference','plan_on_control')})
        for c in study.CONTROLS for p in ('original','shifted')]


def test_signed_threshold_and_mixed_envelope_edges():
    rows=score_fixture();s=study.score(rows)
    assert s['all_four_attenuate'] and not s['all_four_robust_to_mixed_treatment']
    rows[4]['effects']['plan_on_reference']['outside_restored_counts']['bits']=-21
    rows[4]['mixed_treatment_envelopes']['plan_on_reference']=[-22,-21]
    s=study.score(rows);assert not s['all_four_attenuate'] and s['event_checks'][0]['no_mixed_choice_attenuates']
    rows[4]['mixed_treatment_envelopes']['plan_on_reference']=[-22,1]
    assert not study.score(rows)['event_checks'][0]['no_mixed_choice_attenuates']
    with pytest.raises(ValueError):study.score(rows[:-1])
