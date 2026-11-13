from dataclasses import asdict
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth import operation_state_graph as old
from v2.predictive_growth import compressed_context as reference
from v2.predictive_growth.historical_symbolic_preflight import preflight
from v2.predictive_growth.known_historical_update import BUDGET, configured, compare_known
from v2.predictive_growth.symbolic_context_evaluation import literal_h

ROOT=Path(__file__).resolve().parents[1]


def source(text):
    g=old.Graph()
    atoms={c:g.add(old.RUN,(1,int(c))) if c in '01' else g.add(old.OPEN if c=='(' else old.CLOSE) for c in '01()'}
    g.root=g.join([atoms[c] for c in text])
    return g


def symbolic(g):
    data=g.encode(4<<20)
    receipt=dict(state_bytes=len(data),state_sha256=sym.digest(data),summary=asdict(g.summaries[g.root]))
    with configured():
        report,payload=preflight(data,receipt)
    assert report['accepted_state']
    return payload


@pytest.mark.parametrize('fail',[False,True])
def test_configuration_restores_both_engines(fail):
    for engine in (sym,reference):
        try:
            with configured(engine):
                assert (engine.MAX_BYTES,engine.MAX_NODES)==(4<<20,500000)
                if fail:
                    raise RuntimeError('fixture')
        except RuntimeError:
            pass
        assert (engine.MAX_BYTES,engine.MAX_NODES)==(262144,100000)


def test_nested_or_unknown_configuration_rejected_without_corrupting_defaults():
    with configured():
        with pytest.raises(ValueError,match='unexpected engine defaults'):
            with configured():
                pass
    assert sym.MAX_BYTES==262144


@pytest.mark.parametrize('geometry',[(5,3,1),(13,5,2),(8,5,4)])
def test_tiny_known_h_matches_reference_and_literal(geometry):
    texts=[''.join(chars) for n in range(5) for chars in itertools.product('01()',repeat=n)]
    texts+=['(001)1(111111)0((01))','))0101((111)01','((000)1)1(01)(111)']
    for text in texts:
        g=source(text)
        with configured():
            prediction=sym.update(dict(state=symbolic_unconfigured(g).hex(),geometry=list(geometry)))
        with configured(reference):
            expected=reference.update(dict(state=g.encode(4<<20).hex(),geometry=list(geometry)))
        proof=compare_known(bytes.fromhex(prediction['context']['state']),bytes.fromhex(expected['context']['state']))
        assert proof['entire_word_equal']
        word,blocks,schedule=literal_h(text,geometry)
        assert prediction['blocks']==expected['blocks']==blocks
        assert prediction['schedule']==expected['schedule']==schedule
        with configured():
            output=sym.decode(bytes.fromhex(prediction['context']['state']))
        words={}
        for i in output.order():
            tag,data=output.nodes[i]
            words[i]=(words[data[0]]+words[data[1]] if tag==sym.CONCAT else
                      str(data[0])*data[1] if tag==sym.RUN else
                      {sym.EMPTY:'',sym.OPEN:'(',sym.CLOSE:')'}[tag])
        assert words[output.root]==word


def symbolic_unconfigured(g):
    data=g.encode(4<<20)
    report,payload=preflight(data,dict(state_bytes=len(data),state_sha256=sym.digest(data),summary=asdict(g.summaries[g.root])))
    assert report['accepted_state']
    return payload


def test_equal_counts_and_different_words_do_not_pass_certificate():
    a,b=source('(01)'),source('(10)')
    proof=compare_known(symbolic(a),b.encode(4<<20))
    assert proof['symbolic_counts']==proof['reference_counts']
    assert not proof['entire_word_equal']


def test_checker_does_not_pretend_to_solve_arbitrary_reassociation():
    g=old.Graph()
    x,y,z=g.add(old.RUN,(1,0)),g.add(old.RUN,(1,1)),g.add(old.OPEN)
    g.root=g.cat(g.cat(x,y),z)
    left=symbolic(g)
    g.root=g.cat(x,g.cat(y,z))
    proof=compare_known(left,g.encode(4<<20))
    assert proof['status']=='unresolved-normal-form-difference'


def test_larger_state_is_admitted_only_inside_new_configuration():
    g=sym.Graph()
    g.root=g.join([g.add(sym.RUN,(i%2,i+1)) for i in range(20000)])
    with pytest.raises(ValueError,match='state byte ceiling'):
        g.encode()
    with configured():
        payload=g.encode()
        assert len(payload)>262144 and sym.decode(payload).encode()==payload
    with pytest.raises(ValueError,match='state bytes/header'):
        sym.decode(payload)


def test_future_fields_remain_rejected():
    context=dict(state=symbolic(source('(01)')).hex(),geometry=[13,5,2],future_schedule=[])
    with configured(),pytest.raises(ValueError,match='context fields'):
        sym.update(context)


@pytest.mark.parametrize('mode',['symbolic','reference'])
def test_real_fresh_workers_are_isolated_and_match(mode):
    g=source('(01)111(11)')
    payload=symbolic(g) if mode=='symbolic' else g.encode(4<<20)
    context=dict(state=payload.hex(),geometry=[13,5,2])
    run=subprocess.run([sys.executable,'-B',str(ROOT/'hsi_v2_b_known_historical_update.py'),'--worker',mode],
        input=sym.wire(context),capture_output=True,timeout=30,cwd=ROOT)
    assert run.returncode==0,run.stderr.decode()
    record=json.loads(run.stdout)
    assert record['status']=='completed' and record['filesystem_open_probe_denied']
    assert not record['forbidden_imports'] and record['engine_defaults_restored']
    assert record['input_sha256']==sym.digest(sym.wire(context))


def test_larger_transport_boundary_old_rejects_new_accepts():
    context=dict(state=symbolic(source('(01)')).hex(),geometry=[13,5,2])
    raw=sym.wire(context)+b' '*(1<<20)
    before=subprocess.run([sys.executable,'-B',str(ROOT/'hsi_v2_b_symbolic_context.py'),'--worker'],
        input=raw,capture_output=True,timeout=30,cwd=ROOT)
    assert before.returncode!=0 and b'worker input ceiling' in before.stderr
    after=subprocess.run([sys.executable,'-B',str(ROOT/'hsi_v2_b_known_historical_update.py'),'--worker','symbolic'],
        input=raw,capture_output=True,timeout=30,cwd=ROOT)
    assert after.returncode==0 and json.loads(after.stdout)['status']=='completed'


def test_worker_oversize_transport_is_explicit_resource_stop():
    run=subprocess.run([sys.executable,'-B',str(ROOT/'hsi_v2_b_known_historical_update.py'),'--worker','symbolic'],
        input=b' '*(BUDGET['wire_bytes']+1),capture_output=True,timeout=30,cwd=ROOT)
    assert run.returncode==0
    record=json.loads(run.stdout)
    assert record['status']=='resource-stop' and 'transport ceiling' in record['reason']
    assert 'result' not in record and record['engine_defaults_restored']
