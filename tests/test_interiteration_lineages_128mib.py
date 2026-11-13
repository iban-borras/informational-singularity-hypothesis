import json
import pytest

import hsi_v2_b_interiteration_lineages_128mib as runner
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.grammar_module_bank import word


def test_independent_reader_budget_and_legacy_compatibility():
    from v2.predictive_growth import source_provenance_verify as old
    for text in ('0','((010)1)','(0)()111'):
        raw=word(text).encode(1<<20);a=old.Arena();b=old.Arena()
        assert runner.binary(raw,a,len(raw))==old.binary(raw,b)
        assert a.nodes==b.nodes and a.sums==b.sums
        with pytest.raises(ValueError,match='Independent binary size'):
            runner.binary(raw,old.Arena(),len(raw)-1)
        for corrupt in (raw[:-1],raw+b'0',b'BROKEN!!'+raw[8:]):
            with pytest.raises(ValueError):runner.binary(corrupt,old.Arena(),128<<20)


def test_revised_binding_rejects_changed_word():
    from types import SimpleNamespace
    b=SimpleNamespace(guard=lambda:None)
    original=word('((0101))',skew=False).encode(1<<20)
    same=word('((0101))',skew=True).encode(1<<20)
    assert runner.equal_payloads(original,same,b)['method']=='separate-exact-word-equality'
    with pytest.raises(ValueError):runner.equal_payloads(original,word('((0110))').encode(1<<20),b)


def test_pending_record_survives_binary_limit(tmp_path,monkeypatch):
    g=word('((010)1)');b=runner.Budget(tmp_path)
    needed=len(g.encode(1<<20));monkeypatch.setitem(runner.LIMITS,'payload_bytes',needed-1)
    obs=dict(depth=24,bits=g.summaries[g.root].bits)
    with pytest.raises(core.graph.Unresolved,match=f'required={needed} bytes; allowed={needed-1} bytes'):
        runner.checkpoint_payload(b,'baseline',g,obs,[dict(origin=0,chars=[0,1])],0)
    record=json.loads((tmp_path/'baseline_B24_pending.json').read_text())
    assert record['status']=='provisional-unverified' and record['observation']==obs
    assert not (tmp_path/'baseline_B24.bin').exists()
    assert json.loads((tmp_path/'codec_sizes.jsonl').read_text())['required_bytes']==needed


@pytest.mark.parametrize('text',['0','((010)1)','(0)()111'])
def test_successful_codec_is_unchanged(tmp_path,text):
    g=word(text);b=runner.Budget(tmp_path)
    raw=runner.checkpoint_payload(b,'control',g,dict(depth=23),[],0)
    assert raw==g.encode(1<<20)==(tmp_path/'control_B23.bin').read_bytes()
    metrics=json.loads((tmp_path/'codec_sizes.jsonl').read_text())
    assert metrics['required_bytes']==len(raw) and metrics['allowed_bytes']==128<<20


def test_complete_small_five_case_pipeline(tmp_path,monkeypatch):
    text='((010)1)(101)0'*4;original=word(text);n=len(text)
    g23,r23=core.next_snapshot(original,0)
    g24,r24=core.next_snapshot(g23,int(r23[-1]['output_bits']==r23[-1]['output_ones']))
    fake_rows=[dict(pass_number=1,input_chars=n,output_chars=n,output_bits=original.summaries[original.root].bits,
                    output_ones=original.summaries[original.root].ones,had_changes=False)]
    def recovery(rope,notify):return core.graph_to_rope(original,rope),fake_rows,0
    selection=core.selection
    monkeypatch.setattr(core,'recover_b22',recovery)
    monkeypatch.setattr(core,'selection',lambda size:selection(size,width=1,count=16))
    monkeypatch.setattr(runner,'N22',n)
    sources={23:g23,24:g24}
    def read(path,expected,binary=False):
        if path==runner.HISTORY:
            return [dict(depth=22,structural=n,observable=original.summaries[original.root].bits,
                         ones=original.summaries[original.root].ones,passes=fake_rows)]
        if path.name=='manifest.json':return dict(artifacts={f'sources/B{d}.{ext}':'fixture' for d in (23,24) for ext in ('bin','json')})
        d=int(path.stem[1:]);g=sources[d]
        return g.encode(1<<20) if binary else dict(summary=core.summary(g))
    b=runner.Budget(tmp_path);b.read=read;state=[];runner.run(b,state)
    assert len(state)==5 and all(e['status']=='verified-observables' for e in state)
    for e in state:
        name=e['case']['name']
        assert [len(e['direct_lineages'][str(n)]) for n in (22,23,24)]==[16,32,64]
        assert (tmp_path/f'{name}_producer.jsonl').read_bytes()==(tmp_path/f'{name}_oracle.jsonl').read_bytes()
        for depth in (23,24):
            pending=json.loads((tmp_path/f'{name}_B{depth}_pending.json').read_text())
            assert pending['observation']==e['observations'][depth-23]
        assert (tmp_path/f'{name}_producer_passes.jsonl').exists()
    assert len(state[0]['verification'])==2
    assert (tmp_path/'baseline_B24_binding.json').exists()
