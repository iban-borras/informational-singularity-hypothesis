"""Saved-evidence reconciliation for B6ao v0.2; no H, predictor fit or tuning."""
import json
import math
from . import block_profile_readout as prior

read,sha,require,close=prior.read,prior.sha,prior.require,prior.close
FAMILIES=('near','far')


def verify_scores(rows,families,saved):
    names=prior.NAMES;require(len(rows)==24 and len(families)==12,'Complete bounded cohort')
    def error(selected,m):return math.fsum(abs(r['predictions'][m]-r['target']) for r in selected)/len(selected)
    metrics={}
    for policy in ('all','original','shifted'):
        selected=rows if policy=='all' else [r for r in rows if r['policy']==policy];require(len(selected)==(24 if policy=='all' else 12),'Policy coverage');metrics[policy]={}
        for m in names:
            e=[r['predictions'][m]-r['target'] for r in selected]
            values=dict(mae=error(selected,m),rmse=math.sqrt(math.fsum(v*v for v in e)/len(e)),maximum=max(map(abs,e)),bias=math.fsum(e)/len(e),
                sign_errors=sum((r['predictions'][m]>0)-(r['predictions'][m]<0)!=(r['target']>0)-(r['target']<0) for r in selected if r['target']))
            metrics[policy][m]=values
            for k,v in values.items():close(v,saved['metrics'][policy][m][k])
    fs={f:{m:error([r for r in rows if families[r['control']]==f],m) for m in names} for f in FAMILIES}
    cs={c:{m:error([r for r in rows if r['control']==c],m) for m in names} for c in families}
    ds={c:{m:error([r for r in rows if r['control']!=c],m) for m in names} for c in families}
    for name,actual in [('family_mae',fs),('control_mae',cs),('leave_one_control_out_mae',ds)]:
        require(set(saved[name])==set(actual),'Grouping coverage')
        for group in actual:
            for m in names:close(actual[group][m],saved[name][group][m])
    for m in ('E','P8'):
        families_won=[f for f in FAMILIES if fs[f][m]<fs[f]['C']];controls_won=[c for c in families if cs[c][m]<cs[c]['C']]
        conditions=dict(overall_20pct=all(metrics['all'][b]['mae']>0 and metrics['all'][m]['mae']<=.8*metrics['all'][b]['mae'] for b in ('Z','C','G')),
            no_policy_worsening=all(metrics[p][m]['mae']<=metrics[p][b]['mae'] for p in ('original','shifted') for b in ('Z','C','G')),
            distributed_families=len(families_won)==2,distributed_controls=len(controls_won)>=8,
            survives_every_deletion=all(d[m]<=d['C'] for d in ds.values()))
        s=saved['gates'][m];require(conditions==s['conditions'] and s['passed']==all(conditions.values()),'Robustness gate')
        require(set(controls_won)==set(s['won_controls']) and families_won==s['won_families'],'Distributed wins')
    incremental=metrics['all']['E']['mae']>0 and metrics['all']['P8']['mae']<=.8*metrics['all']['E']['mae'] and all(metrics[p]['P8']['mae']<=metrics[p]['E']['mae'] for p in ('original','shifted'))
    require(incremental==saved['incremental_P8_over_E'],'Incremental profile gate')


def verify_admission(a):
    if not a['windows']:
        require(a['status']=='bounded-feasibility-stop' and not a['accepted'],'Empty-selector stop');return
    ws=a['windows'];require(len(ws)==64 and all(w['id']==i for i,w in enumerate(ws)),'Source window inventory')
    require(all(u['stop']<=v['start'] for u,v in zip(ws,ws[1:])),'Window disjointness')
    used=set();size=a['source_summary']['chars']
    for r in a['accepted']:
        u,v=(ws[i] for i in r['pair']);require(not used.intersection(r['pair']),'Reused accepted support');used.update(r['pair'])
        require(u['delta']==v['delta'] and u['mask_sha256']!=v['mask_sha256'],'Pair eligibility')
        d=abs(u['start']-v['start']);family=('near' if 8*d<=size else 'far' if 3*d>=size else 'middle')
        require(family==r['family'] and family in FAMILIES,'Source family')
        for k in ('chars','bits','ones','delta'):require(r['summary'][k]==a['source_summary'][k],'Inventory count')
        require(r['summary']['low']>=0,'Prefix validity')
        attempt=next(t for t in a['attempts'] if t['pair']==r['pair'] and t['accepted'])
        require(attempt['same_initial_D1']==dict(original=True,shifted=True),'D1 admission certificate')
    require(len(a['attempts'])==12 and len(a['window_checks'])==24,'Fixed admission coverage')
    require(len({w['id'] for w in a['window_checks']})==24,'Window check uniqueness')
    for w in a['window_checks']:require(all(ws[w['id']][k]==v for k,v in w.items()),'Window digest certificate')
    require([t['pair'] for t in a['attempts']]==[p['pair'] for p in a['fixed_pairs']],'No pair replacement')


def reconcile(root,folder,digest,source,model_digest):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');manifest=read(folder/'manifest.json')
    for name,d in manifest['artifacts'].items():require(sha(folder/name)==d,'Artifact identity')
    for name,d in manifest['code'].items():require(sha(root/name)==d,'Frozen producer identity')
    for name,d in manifest['inputs'].items():require(sha(name)==d['sha256'],'Source identity')
    require((folder/'models.json').read_bytes()==(source/'models.json').read_bytes() and sha(folder/'models.json')==model_digest,'Exact frozen model')
    a=read(folder/'admission.json');summary=read(folder/'summary.json');verify_admission(a)
    require(a['fixed_pairs']==read(folder/'fixed_proposal.json')['diagnostic_pairs'],'Previously disclosed pair list')
    if summary['status']=='bounded-feasibility-stop':
        require(manifest['status']==a['status']==summary['status'] and summary['new_response_cells']==0 and not list(folder.glob('*_result.json')),'No evolution after infeasibility')
        return dict(status='verified-feasibility-stop',admitted={f:sum(r['family']==f for r in a['accepted']) for f in FAMILIES},run_summary=summary,failed_pairs=[r for r in a['attempts'] if not r['accepted']],new_H_passes_recomputed=0)
    require(manifest['status']==summary['status']=='completed' and a['status']=='admitted','Complete run')
    require(summary['new_fit_rows']==0 and len(a['accepted'])==12,'No new fit; full controls')
    families={r['label']:r['family'] for r in a['accepted']};require(all(sum(f==v for v in families.values())==6 for f in FAMILIES),'Family quotas')
    rows=read(folder/'evaluation.json');models=read(folder/'models.json');scores=read(folder/'scores.json');cert=read(folder/'source_certificate.json')
    require(len(rows)==24 and {r['label'] for r in rows}=={c+'_'+p for c in families for p in ('original','shifted')},'Evaluation coverage')
    phases=[json.loads(line)['phase'] for line in (folder/'events.jsonl').read_text().splitlines()];freeze=phases.index('B6an models frozen byte-for-byte; no fit')
    checked=0;base={};sizes=[]
    for p in ('original','shifted'):
        profile=read(folder/('baseline_'+p+'_profile.json'));result=read(folder/('baseline_'+p+'_result.json'));base[p]=(profile,result)
        require(result['target_counts']==read(source/('baseline_'+p+'_result.json'))['target_counts'],'Baseline target binding')
        require(profile['first']['output']==read(source/('baseline_'+p+'_profile.json'))['first']['output'],'Baseline H1 binding')
        checked+=prior.verify_report(profile['first'])
    for row in rows:
        label=row['label'];policy=row['policy'];profile=read(folder/(label+'_profile.json'))
        require(row==read(folder/(label+'_result.json')) and row['status']=='verified','Individual row binding')
        require(row['source_sha256']==cert['control_payload_sha256'][row['control']] and row['profile_sha256']==sha(folder/(label+'_profile.json')),'Source/profile identity')
        checked+=prior.verify_report(profile['first']);prior.verify_features(profile,base[policy][0],row['control'],policy)
        require(profile['features']['vectors']==row['vectors'],'Feature projection')
        prior.verify_forecast(row,read(folder/(label+'_prediction.json')),models,model_digest,base[policy][1])
        require(freeze<phases.index(label+': prediction persisted before H2')<phases.index(label+': Graph H2 target')<phases.index(label+': Rope H2 target'),'Forecast ordering')
        sizes.append(dict(label=label,descriptor_bytes=prior.serialized_bytes(profile['descriptor']),vector_bytes={m:prior.serialized_bytes(row['vectors'][m]) for m in ('E','P8')}))
    verify_scores(rows,families,scores)
    for k,v in scores['graph_cost_seconds'].items():close(v,sum(r['timings']['Graph'].get(k,0) for r in rows))
    costs=scores['graph_cost_seconds'];require(scores['conditional_compute_saving']==(costs['feature_extraction']+costs['inference']<costs['second_pass_oracle']),'Cost flag')
    return dict(status='verified-readout',integer_equalities_checked=checked,predictions_checked=24,new_H_passes_recomputed=0,new_model_fits=0,
        run_summary=summary,scores=scores,serialized_sizes=sizes,model_bytes=(folder/'models.json').stat().st_size,
        input_support=prior.support_diagnostics(models,read(source/'calibration.json'),rows))
