import json
from pathlib import Path
import subprocess
import sys

import pytest

from v2.predictive_growth import relational_bank as bank, relational_evaluation as evaluation
from v2.predictive_growth import boundary_support_oracle as oracle

ROOT = Path(__file__).resolve().parents[1]


def worker(states):
    return subprocess.run([sys.executable,'-B',str(ROOT/'hsi_v2_b_relational_state.py'),'--worker'],
        input=json.dumps(dict(states=states)),text=True,capture_output=True,cwd=ROOT,timeout=30)


def test_bank_counts():
    cases=bank.cases()
    from collections import Counter
    assert Counter(c['panel'] for c in cases)==dict(E=16,U=45,D=4,exhaustive=576,scale=32,cut_pairs=12)
    assert len({c['name'] for c in cases})==685
    assert max(c['horizons'] for c in cases)==7
    assert max(len(c['text']) for c in cases)==1032


def test_isolated_worker_and_independent_evaluation():
    cases=[next(c for c in bank.cases() if c['panel']==p) for p in ('E','U','D','exhaustive','scale','cut_pairs')]
    p=worker(evaluation.inputs(cases))
    assert p.returncode==0,p.stderr
    output=json.loads(p.stdout)
    assert output['filesystem_open_probe_denied'] and output['forbidden_imports']==[]
    for i,c in enumerate(cases):
        result=evaluation.evaluate_case(c,output['records'][3*i:3*i+3],oracle.trace(c['text'],c['geometry'],c['horizons']))
        assert result['models']['relational']['totals'].get('excess',0)==0
    altered=output['records'][:3]
    altered[1]['rows'][2]['events'][0]['values']=[0,1]
    with pytest.raises(ValueError,match='not exact'):
        c=cases[0]; evaluation.evaluate_case(c,altered,oracle.trace(c['text'],c['geometry'],c['horizons']))


def test_worker_rejects_extra_source_and_future_fields():
    states=evaluation.inputs(bank.cases()[:1])
    states[0]['literal']='secret source must not be accepted'
    p=worker(states)
    assert p.returncode!=0 and 'entry fields' in p.stderr
