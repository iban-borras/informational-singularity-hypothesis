from copy import deepcopy
import json

import pytest

import hsi_v2_b_chain_interventions as runner
import hsi_v2_b_chain_interventions_readout as check
from v2.predictive_growth import maximum_chains as chains


def checked(ok,label):assert ok,label


def prepared(text):
    g=chains.prior.forest(text)
    return chains.prepare(text,g,chains.census(g))


@pytest.mark.parametrize('wrapped',[False,True],ids=['root-donor','shared-finite-donor'])
def test_two_fixed_arms_complete_profiles_identities_and_independent_checker(tmp_path,wrapped):
    text=chains.fixture();text='('+text+')' if wrapped else text;p=prepared(text)
    result=runner.pilot(runner.Budget(tmp_path),text,p);a=check.check_run(tmp_path,checked)
    assert result['status']=='completed' and result['verdict']==a['verdict']=='prediction-matched'
    assert result['historical_interventions']==2 and result['engine_cases']==6
    assert result['observed_M']=={'short':1,'long':2}
    short,long=(a['arms'][k] for k in ('short','long'))
    assert short['D']==long['D']==2 and short['TV']==long['TV']
    assert short['contrast']['per_rank']!=long['contrast']['per_rank']
    assert not a['paired_long_minus_short']['same_group_count_profile']
    for role in ('short','long'):
        arm=a['arms'][role]
        assert arm['changed_source_ids']==sorted(p['control']['predictions'][role]['changed_source_ids'])
        assert arm['barrier']['before_rank']==arm['barrier']['after_rank'] and all(arm['prediction_checks'].values())
    original=deepcopy(a)
    for field in ('rank_steps','TV','barrier','prediction_checks'):
        bad=deepcopy(original);bad['arms']['long'][field]=None
        (tmp_path/'comparison.json').write_text(json.dumps(bad))
        with pytest.raises(AssertionError,match='arithmetic'):check.check_run(tmp_path,checked)
    (tmp_path/'comparison.json').write_text(json.dumps(original))
    f=tmp_path/'long_Rope_profile.json';bad=json.loads(f.read_text());bad['ranks'][0]['L']+=1;f.write_text(json.dumps(bad))
    with pytest.raises(AssertionError,match='profiles'):check.check_run(tmp_path,checked)


def test_false_prediction_preserved_as_refuted_not_as_measured_truth(tmp_path):
    text=chains.fixture();p=prepared(text);p['control']['predictions']['long']['M']=999
    result=runner.pilot(runner.Budget(tmp_path),text,p);a=check.check_run(tmp_path,checked)
    assert result['status']=='completed' and result['verdict']==a['verdict']=='prediction-refuted'
    assert a['arms']['long']['M']==2 and not a['arms']['long']['prediction_checks']['M']
    assert json.loads((tmp_path/'prepared.json').read_text())['control']['predictions']['long']['M']==999


@pytest.mark.parametrize('kind',['source','descriptor','ancestors','path','status'])
def test_invalid_prepared_input_rejected_before_treatment(kind):
    text=chains.fixture();p=prepared(text)
    if kind=='source':p['source_sha256']='0'*64
    elif kind=='descriptor':p['control']['short']['stop']+=1
    elif kind=='ancestors':p['control']['predictions']['short']['ancestors']=[]
    elif kind=='path':p['control']['predictions']['long']['changed_source_ids']=[]
    else:p['status']='no-match'
    with pytest.raises(ValueError):runner.study.bind(text,p)
    with pytest.raises(AssertionError):check.binding(text,p,checked,lambda:None)


def test_non_neutral_donor_is_not_silently_substituted():
    text=chains.fixture()+'((0))';p=prepared(text);g=chains.prior.forest(text);c=chains.census(g)
    d=text.rfind('(0)');n=next(x for x in c['nodes'] if x['start']==d);path=next(x for x in c['paths'] if x['id']==n['chain']);item=g[d]
    p['control']['donor']=dict(start=d,stop=item['stop'],rank=item['rank'],parent=item['parent'],value=item['value'],
        chars=item['stop']-d,sha256=chains.prior.digest(text[d:item['stop']]),chain=n['chain'],remaining_edges=n['remaining_edges'],termination=path['termination'])
    assert g[item['parent']]['rank']==2
    with pytest.raises(ValueError,match='Neutral'):runner.study.bind(text,p)
    with pytest.raises(AssertionError,match='Neutral'):check.binding(text,p,checked,lambda:None)
