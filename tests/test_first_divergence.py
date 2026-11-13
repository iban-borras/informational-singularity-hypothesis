from copy import deepcopy
from itertools import product
import re
import pytest

from v2.predictive_growth import first_divergence as study
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth import ordered_composition_oracle as literal


def counts(text):return dict(chars=len(text),bits=sum(c in '01' for c in text),ones=text.count('1'))
def prune(text):return re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),text)


def literal_check(text,geometry,marks,report,forced=None):
    chunks=forced['inner'] if forced else literal.dispatch(text,*geometry)
    assert [tuple(r['input_chars']+[r['nonfirst']]) for r in report['chunks']]==[tuple(c) for c in chunks]
    assert report['whole_prune']==counts(prune(text))
    out='';images=[];changed=False
    for i,(a,b,nonfirst) in enumerate(chunks):
        units=literal.prune(literal.labelled(text[a:b],a),1)
        reduced=''.join(u.symbol for u in units);changed|=reduced!=text[a:b]
        drop=geometry[2] if nonfirst and len(reduced)>geometry[2] else 0
        row=report['chunks'][i]
        assert row['input']==counts(text[a:b]) and row['pruned']==counts(reduced)
        assert row['removed']==counts(reduced[:drop]) and row['retained']==counts(reduced[drop:])
        assert row['output_chars']==[len(out),len(out)+len(reduced)-drop]
        for mark in marks:
            p=mark['point']
            if not a<=p<=b:continue
            crossing=next(((j,u) for j,u in enumerate(units) if u.start<p<u.stop),None)
            if crossing:j,u=crossing;support=[u.start,u.stop];width=1
            else:j=sum(u.stop<=p for u in units);support=None;width=0
            image=dict(label=mark['label'],input_point=p,chunk_chars=[a,b],kind='AND-token' if crossing else 'boundary',
                support=support,local_depth=text[a:p].count('(')-text[a:p].count(')'),
                local_mask=study.cuts.mask(text[max(a,p-512):min(b,p+512)]),pruned_offset=j,drop=drop,
                retained=j>=drop,output_chars=[len(out)+j-drop,len(out)+j-drop+width] if j>=drop else None,chunk=i)
            images.append(image)
        out+=reduced[drop:]
    assert report['landmarks']==images
    assert report['output']==counts(out) and report['had_changes']==changed
    return out


@pytest.mark.parametrize('geometry',[(1000,1000,1),(17,7,2),(9,5,1)])
def test_two_pass_graph_rope_and_literal_accounting_and_join_images(geometry):
    words=[''.join(c) for n in range(5) for c in product('0()',repeat=n)]
    words+=['((01)0)(101)1(0011)((0))10'*3,'(()0))((01)1('*3,'000000000000','()'*20]
    for text in words:
        g=word(text);r=study.core.Rope();rn=study.core.graph_to_rope(g,r)
        eg,er=study.Engine(g),study.Engine(r,True);gn=g.root
        marks=[dict(label=str(p),point=p) for p in range(len(text)+1)]
        for _ in range(2):
            gn,a=study.pass_report(eg,gn,geometry,marks);rn,b=study.pass_report(er,rn,geometry,marks)
            assert a==b
            out=literal_check(text,geometry,marks,a)
            assert eg.text(gn,10000)==er.text(rn,10000)==out
            text=out;marks=study.next_marks(a)


def test_fixed_dispatch_is_separate_from_autonomous_schedule():
    geometry=(11,7,2);text='(001)00101(101)0010';other='((01)001010101)0010'
    a=word(text);b=word(other)
    _,baseline=study.pass_report(study.Engine(a),a.root,geometry,[])
    actual_root,actual=study.pass_report(study.Engine(b),b.root,geometry,[])
    fixed_root,fixed=study.pass_report(study.Engine(b),b.root,geometry,[],forced=baseline['dispatch'])
    assert actual['dispatch']!=fixed['dispatch']
    assert study.Engine(b).text(fixed_root,10000)==literal_check(other,geometry,[],fixed,baseline['dispatch'])
    r=study.core.Rope();node=study.core.graph_to_rope(b,r)
    _,replay=study.pass_report(study.Engine(r,True),node,geometry,[],forced=baseline['dispatch'])
    assert replay==fixed


def test_frame_binding_and_contrast_corruption():
    g=word('((01)0)(101)1');geometry=(17,7,2)
    e,root=study.graph_engine(g);r=study.core.Rope();er,rr=study.rope_engine(g,r)
    assert e.text(root,1000)==er.text(rr,1000)=='(((01)0)(101)10)1'
    reports=[]
    for number in (1,2):
        root,report=study.pass_report(e,root,geometry,[]);reports.append(report)
        saved=dict(pass_number=number,input_chars=report['input']['chars'],had_changes=report['had_changes'],
            **{'output_'+k:v for k,v in report['output'].items()})
        study.bound_pass(report,saved)
        saved['output_bits']+=1
        with pytest.raises(ValueError,match='binding'):study.bound_pass(report,saved)
    same=study.contrast(reports,reports,reports[1]);assert same['fixed_dispatch_is_factual_alias']
    assert same['second_pass_dispatch_selection_effect']['bits']==0
    bad=deepcopy(reports);bad[1]['removed']['bits']+=1
    with pytest.raises(ValueError,match='accounting'):study.contrast(reports,bad,reports[1])


def test_large_descriptor_metadata_is_bound_not_rejected_by_old_two_mib_limit(tmp_path):
    import json
    import hsi_v2_b_first_divergence as run
    path=tmp_path/'descriptor.json';path.write_text(json.dumps({'mask':'*'*(3<<20)}))
    b=run.Budget(tmp_path);result=b.read(path,run.sha(path))
    assert len(result['mask'])==3<<20
    with pytest.raises(ValueError,match='identity'):b.read(path,'0'*64)
