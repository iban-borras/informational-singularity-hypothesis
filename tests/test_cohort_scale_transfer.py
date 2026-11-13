from copy import deepcopy
import json
import pytest
import hsi_v2_b_profile_intensity as engines
import hsi_v2_b_cohort_scale_transfer as runner
import hsi_v2_b_cohort_scale_transfer_readout as checker
from tests.test_provenance_weight_permutation import certificates

s=runner.study


def fixture():
    blocks=[]
    for k in range(128):
        t='((0)'+'1'*(k%4+1)+')'
        blocks.append('('+t+'(((0)1)1))' if k%2 else '(('+t+'1)((((0)1)1)1))')
    predecessor=''.join(blocks);return predecessor+'0('+predecessor+'0)1'+predecessor,predecessor


def prepare(text,previous):
    g=engines.literal_graph(text);raw=g.encode(128<<20);p=engines.literal_graph(previous).encode(128<<20)
    c=s.selection.coordinates.prior.Census();fragment,initial,_=c.parse(raw)
    return raw,p,c.finish(fragment,initial)


def test_exact_predecessor_binding_rejects_equal_counts_wrong_content():
    previous='((01)1)';text=previous+'0('+previous+'0)1'
    raw,p,c=prepare(text,previous);cert,_,_=s.copies(raw,p,len(previous))
    assert cert['status']=='exact-two-copies-of-archived-predecessor'
    wrong=engines.literal_graph(previous.replace('01','10')).encode(128<<20)
    with pytest.raises(ValueError):s.copies(raw,wrong,len(previous))
    with pytest.raises(ValueError):s.copies(raw,p,len(previous)+1)


def test_extraction_reproduces_b22_and_does_not_impose_its_coverage():
    chosen,certs,copy=certificates();n=copy['predecessor_chars']
    assert s.extract(chosen,certs,n)==s.laws.extract(chosen,certs,copy)
    r=chosen['cohorts'][0][22];a=n+42;r['source']=dict(start=a,stop=a+10)
    r['context']['stop_parent']=dict(start=a-1,stop=a+11,rank=4)
    certs[0]['slots'][22]['stop_parent']=r['context']['stop_parent']
    r['provenance']=s.selection.provenance(r['source'],r['context'],n)
    out=s.extract(chosen,certs,n)
    assert sum(r['region']=='copy2' for r in out[0])==12
    with pytest.raises(ValueError):s.laws.extract(chosen,certs,copy)


def test_cross_cohort_site_repeats_are_retained():
    chosen,certs,copy=certificates();a=chosen['cohorts'][0][0];z=chosen['cohorts'][1][0]
    z['source']=deepcopy(a['source']);z['context']['stop_parent']=deepcopy(a['context']['stop_parent']);certs[1]['slots'][0]['stop_parent']=z['context']['stop_parent']
    z['provenance']=s.selection.provenance(z['source'],z['context'],copy['predecessor_chars'])
    out=s.extract(chosen,certs,copy['predecessor_chars'])
    assert len(out[0])==len(out[1])==32 and out[0][0]['source']==out[1][0]['source']


def test_in_copy_unprotected_context_is_not_discarded_or_relabeled():
    chosen,certs,copy=certificates();r=chosen['cohorts'][0][0]
    r['context']['stop_parent']['stop']=copy['predecessor_chars']+1
    r['provenance']=s.selection.provenance(r['source'],r['context'],copy['predecessor_chars'])
    out=s.extract(chosen,certs,copy['predecessor_chars'])
    assert out[0][0]['region']=='copy1' and not out[0][0]['protected']


def test_partial_cohort_does_not_enter_law_calculation():
    chosen,certs,copy=certificates();chosen['cohorts'][0].pop()
    with pytest.raises(ValueError):s.extract(chosen,certs,copy['predecessor_chars'])


def test_b23_hash_namespace_is_used_without_changing_the_selector(tmp_path,monkeypatch):
    text,prev=fixture();raw,p,c=prepare(text,prev);seen=[];original=s.selection.draw
    def draw(depth,*args):seen.append(depth);return original(depth,*args)
    monkeypatch.setattr(s.selection,'draw',draw)
    result=runner.select(runner.Budget(tmp_path),raw,p,c,len(prev))
    assert result['eligible_for_laws'] and seen and set(seen)=={23}


def test_empty_selection_certifies_partial_and_stops(tmp_path):
    prev='(0)';text=prev+'0('+prev+'0)1'+prev;raw,p,c=prepare(text,prev)
    selected=tmp_path/'select';selected.mkdir();b=runner.Budget(selected);result=runner.select(b,raw,p,c,len(prev))
    assert not result['eligible_for_laws']
    chosen=json.loads((selected/'selection.json').read_text());out=tmp_path/'certify';out.mkdir()
    verified=s.certify(runner.Budget(out),raw,p,chosen,c,len(prev))
    assert verified['status']=='completed' and not verified['eligible_for_laws'] and not (out/'cohorts.json').exists()


def test_four_phase_synthetic_pipeline_and_manifest_binding(tmp_path):
    text,prev=fixture();raw,p,c=prepare(text,prev)
    selected=tmp_path/'select';selected.mkdir();b=runner.Budget(selected);result=runner.select(b,raw,p,c,len(prev));b.save('summary.json',result)
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={f.name:runner.sha(f) for f in selected.iterdir()}))
    out=tmp_path/'certify';out.mkdir();b=runner.Budget(out);read=runner.stage_read(b,tmp_path,'select',runner.sha(selected/'manifest.json'))
    verified=s.certify(b,read('reference.bin',True),read('predecessor.bin',True),read('selection.json'),read('reference_census.json'),read('predecessor_length.json')['n'])
    assert verified['eligible_for_laws']
    rows=json.loads((out/'cohorts.json').read_text());laws=tmp_path/'laws';laws.mkdir();b=runner.Budget(laws);result=runner.laws(b,rows);b.save('summary.json',result)
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={f.name:runner.sha(f) for f in laws.iterdir()}))
    final=tmp_path/'verify';final.mkdir();check=checker.check(laws,runner.Budget(final));assert check['status']=='verified' and len(check['cases'])==4
    # Integrity failures stop before using changed source records.
    with (selected/'coverage.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='Stage artifact'):runner.stage_read(runner.Budget(out),tmp_path,'select',runner.sha(selected/'manifest.json'))
