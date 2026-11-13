from fractions import Fraction
import json
import pytest

import hsi_v2_b_cohort_cut_contrast as experiment
import hsi_v2_b_cohort_cut_contrast_readout as readout
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.grammar_module_bank import word


def test_reconciliation_replays_fixed_pairing_and_rejects_corruption(tmp_path,monkeypatch):
    g=word('((010)1)(101)0'*8);n=g.summaries[g.root].chars
    cohorts=experiment.selection(n,1,4);old=core.selection(n,1,4)
    geometries={'original':(17,7,2),'shifted':(17,8,2)};obs=[];node=g;state=0
    for depth in (23,24):
        predecessor=node.summaries[node.root].bits
        node,rows=core.next_snapshot(node,state,geometries['original'])
        state=int(rows[-1]['output_ones']==rows[-1]['output_bits'])
        obs.append(dict(depth=depth,**core.observed(core.summary(node),rows,predecessor)))
    baseline=dict(status='verified-observables',initial_summary=core.summary(g),observations=obs,
                  verification=[dict(depth=23),dict(depth=24)])
    b=experiment.Budget(tmp_path);b.save('selection_before_payload.json',cohorts)
    cases=experiment.study(b,g,g.encode(1<<20),cohorts,0,baseline,geometries)
    assert all(c['status']=='verified-observables' for c in cases)
    summary=dict(status='completed',cases=9,verified_cases=9,invalid_cases=0)
    b.save('summary.json',summary)
    artifacts={p.name:readout.sha(p) for p in tmp_path.iterdir() if p.is_file()}
    manifest=dict(schema='b6ah-cohort-cut-v1',status='completed',artifacts=artifacts,code={},inputs={},geometries=geometries)
    b.save('manifest.json',manifest);digest=readout.sha(tmp_path/'manifest.json')
    monkeypatch.setattr(experiment,'N22',n);monkeypatch.setattr(experiment,'GEOMETRIES',geometries)
    monkeypatch.setattr(experiment,'selection',lambda size:cohorts);monkeypatch.setattr(core,'selection',lambda size:old)
    result=readout.reconcile(tmp_path,digest)
    assert result['scientific_status']=='completed-descriptive' and len(result['effects'])==8
    for row in result['effects']:
        a=row['original']['gain_difference'];b=row['shifted']['gain_difference'];d=row['interaction']
        assert Fraction(d['numerator'],d['denominator'])==Fraction(b['numerator'],b['denominator'])-Fraction(a['numerator'],a['denominator'])
    path=tmp_path/'A_rotate_original_result.json';data=json.loads(path.read_text());data['status']='corrupted'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Artifact:'):
        readout.reconcile(tmp_path,digest)
