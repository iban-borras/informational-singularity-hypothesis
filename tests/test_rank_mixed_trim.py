import copy
import json
import random

import pytest

from tests.test_rank_trim_counterfactual import prepare
from tests.test_rank_group_lineage import literal_h
from v2.predictive_growth import rank_mixed_trim as p
from v2.predictive_growth.grammar_module_bank import word


def fixture(bit='1',changes_pair=True):
    text=list('000('+'(01)'*180+')')
    if changes_pair:text[104:108]='(111'
    text[196:208]='('+bit+'1'*9+')';text[704:708]='001)'
    return ''.join(text)


def literal_matched(text,start,stop):
    depth=0
    for c in text[start+1:stop-1]:
        depth+=(c=='(')-(c==')')
        if depth<0:return False
    return depth==0 and text[start]=='(' and text[stop-1]==')'


@pytest.mark.parametrize('bit',['0','1'])
@pytest.mark.parametrize('changes_pair',[False,True])
def test_two_policies_match_literal_oracle_and_may_preserve_or_break_pair(bit,changes_pair):
    text=fixture(bit,changes_pair);rope,root,factual,report,admitted=prepare(text)
    cert,policies=p.policies(rope,root,report,admitted,4)
    assert cert['mixed_bit']==bit and cert['source_leaf']==[196,208]
    expected,atoms=literal_h(text,(1000,56,8));assert rope.expand(factual)==expected
    assert cert['previous_partial_leaf']=='('+bit+'11'
    words={};reports={}
    for name,rows in policies.items():
        out,modified,counts=p.assemble(rope,root,report,rows)
        drops={r['chunk']:r['new_drop'] for r in rows}
        oracle=''.join(r['atom'][0] for r in atoms if r['q']>=drops.get(r['chunk'],report['chunks'][r['chunk']]['drop']))
        words[name]=rope.expand(out);reports[name]=modified
        assert words[name]==oracle and modified['schedule']==report['schedule']
        images,span=p.strict.endpoint_pair(rope,root,modified,[3,len(text)-1])
        matched=p.lineage.matched(rope,out,*span)
        assert matched['matched']==literal_matched(oracle,*span)==(not changes_pair)
        assert matched['interior_delta']==int(changes_pair)
        assert counts['inserted_totals']['delta']==int(changes_pair)
        assert all(r['restored_source_summary']['delta']==r['inserted_summary']['delta'] for r in rows)
        assert all(i[0]['status']=='copied-retained' for i in images)
    q=reports['remove_mixed']['chunks'][4]['output'][0]
    assert words['keep_mixed']==words['remove_mixed'][:q]+bit+words['remove_mixed'][q:]
    assert policies['keep_mixed'][-1]['restored_source'][0]==196
    assert policies['remove_mixed'][-1]['restored_source'][0]==208


def test_random_bits_keep_exact_literal_support_and_word():
    rng=random.Random(61106)
    for _ in range(20):
        text=list(fixture())
        for i,c in enumerate(text):
            if c in '01':text[i]=rng.choice('01')
        text=''.join(text);rope,root,_,report,admitted=prepare(text)
        cert,policies=p.policies(rope,root,report,admitted,4)
        _,atoms=literal_h(text,(1000,56,8))
        assert cert['mixed_bit']==str(int('0' not in text[197:207]))
        for rows in policies.values():
            out,_,_=p.assemble(rope,root,report,rows);drops={r['chunk']:r['new_drop'] for r in rows}
            assert rope.expand(out)==''.join(r['atom'][0] for r in atoms if r['q']>=drops.get(r['chunk'],report['chunks'][r['chunk']]['drop']))


def test_wrong_mixed_support_and_wrong_insertion_stop():
    rope,root,_,report,admitted=prepare(fixture())
    bad=copy.deepcopy(admitted);bad['rows'][-1]['right_seam']['left_tail']+=1
    with pytest.raises(ValueError):p.policies(rope,root,report,bad,4)
    bad=copy.deepcopy(admitted);bad['rows'][0]['eligible']=False
    with pytest.raises(ValueError,match='Exactly one'):p.policies(rope,root,report,bad,4)
    _,policies=p.policies(rope,root,report,admitted,4)
    bad=copy.deepcopy(policies['keep_mixed']);bad[-1]['inserted_text']='1'+bad[-1]['inserted_text']
    with pytest.raises(ValueError,match='Exact declared'):p.assemble(rope,root,report,bad)
    def stop():raise RuntimeError('bounded stop')
    with pytest.raises(RuntimeError,match='bounded stop'):p.policies(rope,root,report,admitted,4,stop)


@pytest.mark.parametrize('changes_pair',[False,True])
def test_producer_and_separate_saved_word_checks(tmp_path,changes_pair):
    import hsi_v2_b_rank_mixed_trim as runner
    import hsi_v2_b_rank_mixed_trim_readout as checker
    text=fixture(changes_pair=changes_pair);rope,root,factual,report,admitted=prepare(text)
    factual_text=rope.expand(factual);_,span=p.strict.endpoint_pair(rope,root,report,[3,len(text)-1])
    g=word(text+factual_text);src=g.sub(g.root,0,len(text));ref=g.sub(g.root,len(text),len(text)+len(factual_text))
    targets=dict(source_endpoints=[3,len(text)-1],target_factual_F3=span,factual_group_rank=1,
                 expected_interior_delta=123)
    result=runner.execute_case(runner.Budget(tmp_path),g,src,ref,targets,report,selected=(2,3,4))
    assert result['status']=='completed'
    assert all(not v['conditional_expectation_agrees'] for v in result['policies'].values())
    assert all(v['pair']['matched']==(not changes_pair) for v in result['policies'].values())
    assert (result['additional_global_P_calls']==0)==changes_pair
    out=tmp_path/'readout';out.mkdir();b=runner.Budget(out)
    policies=json.loads((tmp_path/'insertions.json').read_text());mixed=json.loads((tmp_path/'mixed_certificate.json').read_text())
    checks=[]
    def ck(ok,label):
        assert ok,label
        checks.append(label)
    checker.verify_words(b,tmp_path,result,policies,mixed,ck)
    assert len(checks)>=10
    factual_raw=(tmp_path/'factual_F3.bin').read_bytes()
    with pytest.raises(ValueError):p.strict.verify_saved_insertions(factual_raw,factual_raw,policies['keep_mixed'],1<<20)
