from copy import deepcopy
from fractions import Fraction
import pytest

from v2.predictive_growth import partition_crossover as study
from v2.predictive_growth.grammar_module_bank import word
from tests.test_first_divergence import literal_check


@pytest.mark.parametrize('geometry',[(11,7,2),(100,8,2),(9,5,1)])
def test_complete_literal_graph_rope_schedule_factorial(geometry):
    texts=['(001)00101(101)0010','((01)001010101)0010']
    # Equal lengths are sufficient for transplantation; admission below separately
    # requires equal characters/bits/ones for the historical contrast.
    graphs=[word(t) for t in texts];engines=[study.trace.Engine(g) for g in graphs]
    factual=[study.trace.pass_report(e,g.root,geometry,[])[1] for e,g in zip(engines,graphs)]
    reports={}
    for x in (0,1):
        for y in (0,1):
            e,g=engines[x],graphs[x];schedule=factual[y]['dispatch']
            node,r=study.trace.pass_report(e,g.root,geometry,[],forced=schedule)
            output=literal_check(texts[x],geometry,[],r,schedule)
            assert e.text(node,1000)==output
            rope=study.trace.core.Rope();root=study.trace.core.graph_to_rope(g,rope)
            _,other=study.trace.pass_report(study.trace.Engine(rope,True),root,geometry,[],forced=schedule)
            assert r==other
            reports[str(x)+str(y)]=r
            c=study.components(r)
            for k in study.FIELDS:
                assert c[k]['T']==c[k]['B']+c[k]['O']-c[k]['S']-c[k]['R']
            assert study.forecast(factual[0],schedule)['delta_q']==study.boundary_count(schedule)-study.boundary_count(factual[0]['dispatch'])
    study.factorial(reports,study.forecast(reports['00'],reports['11']['dispatch']))


def test_short_chunks_need_not_trim_and_bad_domain_rejected():
    g=word('00(000)');e=study.trace.Engine(g)
    _,r=study.trace.pass_report(e,g.root,(100,5,3),[])
    assert any(c['nonfirst'] and c['removed']['chars']==0 for c in r['chunks'])
    study.components(r)
    bad=deepcopy(r['dispatch']);bad['input_chars']+=1
    with pytest.raises(ValueError,match='domain'):study.forecast(r,bad)
    bad=deepcopy(r);bad['output']['bits']+=1
    with pytest.raises(ValueError,match='conservation'):study.components(bad)


def test_exact_factorial_and_identity_aliases():
    # Exact schedule aliases must retain the factual output.
    text='(001)00101(101)0010';g=word(text);e=study.trace.Engine(g);geo=(11,7,2)
    _,a=study.trace.pass_report(e,g.root,geo,[])
    p=study.forecast(a,a['dispatch']);f=study.factorial(dict.fromkeys(('00','01','10','11'),a),p)
    assert all(v==0 for v in f['interaction'].values())
    assert all(v['T']==0 for effect in f['effects'].values() for v in effect.values())
    bad=deepcopy(p);bad['predictions']['K'][0]+=1
    with pytest.raises(ValueError,match='forecast'):study.factorial(dict.fromkeys(('00','01','10','11'),a),bad)
    bad=deepcopy(a);bad['dispatch']['inner'][0][0]+=1
    with pytest.raises(ValueError,match='schedules'):study.factorial({'00':a,'01':a,'10':bad,'11':a},p)


def rows_fixture():
    rows=[]
    for c in study.CONTROLS:
        for p in ('original','shifted'):
            event=c in ('d05','d09') and p=='original';actual=100 if event else 0
            effects={name:{'bits':{'T':value}} for name,value in dict(plan_on_reference=actual,plan_on_control=actual,
                input_on_reference_plan=0,input_on_control_plan=0,factual=actual).items()}
            prediction={'predictions':{m:study.rational(v) for m,v in dict(K=80 if event else 0,OT=1 if event else 0,Z=0).items()}}
            rows.append(dict(label=c+'_'+p,control=c,policy=p,event=event,delta_q=-1 if event else 0,effects=effects,prediction=prediction,
                plan_residuals={m:{n:study.rational(Fraction(*v)-actual) for n in ('plan_on_reference','plan_on_control')} for m,v in prediction['predictions'].items()}))
    return rows


def test_rational_gate_edges_signs_and_class_separation():
    rows=rows_fixture();s=study.score(rows)
    assert s['event_prediction_20pct']==dict(OT=False,K=True,Z=False)
    assert s['event_dispatch_dominance_20pct'] and s['class_separation']
    assert s['metrics']['event']['K']['mae']==[20,1]
    bad=deepcopy(rows);bad[4]['plan_residuals']['K']['plan_on_reference']=[-20001,1000]
    assert not study.score(bad)['event_prediction_20pct']['K']
    bad=deepcopy(rows);bad[0]['effects']['plan_on_reference']['bits']['T']=100
    assert not study.score(bad)['class_separation']
    bad=deepcopy(rows);bad[4]['effects']['input_on_reference_plan']['bits']['T']=21
    assert not study.score(bad)['event_dispatch_dominance_20pct']
    bad=deepcopy(rows);bad[4]['effects']['plan_on_reference']['bits']['T']=-100
    assert not study.score(bad)['event_prediction_20pct']['K']
    with pytest.raises(ValueError,match='paired'):study.score(rows[:-1])
