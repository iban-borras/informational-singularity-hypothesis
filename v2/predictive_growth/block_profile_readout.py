"""Reconcile frozen B6an predictions and scores without running H or fitting a new model."""
import hashlib
import json
import math
import re

from .first_divergence_readout import read,sha,require,verify_report

NAMES=('Z','C','G','E','J','P8','P32','Ps32')
W=1<<20


def close(a,b):
    require(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7),'Numerical reconciliation')


def serialized_bytes(x):return len(json.dumps(x,sort_keys=True,separators=(',',':')).encode())


def verify_features(profile,baseline,label,policy):
    a,b=profile['first'],baseline['first'];require(a['dispatch']==b['dispatch'],'Initial dispatch')
    vectors=profile['features']['vectors'];g=[int(policy=='shifted')]+[(a['output'][k]-b['output'][k])/W for k in ('chars','bits','ones')]
    def edges(d):
        return [len(d['schedule']['inner']),sum(c['depth'] for c in d['contexts'])/len(d['contexts']),
            sum(len(m.group())-3 for c in d['contexts'] for m in re.finditer(r'\(\*+\)',c['mask']))/W]
    def joins(rows):
        supports=set();unknown=0
        for r in rows:
            q=r['point']-r['start'];mask=r['mask'];left=[i for i,c in enumerate(mask[:q]) if c in '()'];right=[i for i in range(q,len(mask)) if mask[i] in '()']
            unresolved=not left or not right;unknown+=unresolved;support=None
            if not unresolved and mask[left[-1]]=='(' and mask[right[0]]==')' and right[0]-left[-1]>1:
                support=[r['start']+left[-1],r['start']+right[0]+1];supports.add(tuple(support))
            require(r['unresolved']==unresolved and r['support']==support,'Join input support')
        return sum(v-u-3 for u,v in supports),unknown
    labels={r['label'] for r in a['landmarks']};u=joins(profile['joins']['records']);v=joins([r for r in baseline['joins']['records'] if r['label'] in labels])
    require(u==(profile['joins']['leaf_savings'],profile['joins']['unresolved']),'Join totals')
    e=g+[x-y for x,y in zip(edges(profile['descriptor']),edges(baseline['descriptor']))]
    j=e+[(u[0]-v[0])/W,u[1]-v[1]];expected=dict(G=g,E=e,J=j);profiles={}
    def moments(rows):
        k=len(rows);cumulative=[sum(v[0] for v in rows[:i+1]) for i in range(k)]
        return [sum((i+.5)/k*v[n] for i,v in enumerate(rows))/W for n in (0,1)]+[sum(map(abs,cumulative))/(k*W),max(map(abs,cumulative))/W]
    for k in (8,32):
        rows=[[0,0] for _ in range(k)]
        for x,y in zip(a['chunks'],b['chunks']):
            u0,u1=x['input_chars'];i=min(k-1,((u0+u1)*k)//(2*a['input']['chars']))
            for n,key in enumerate(('chars','bits')):rows[i][n]+=x['retained'][key]-y['retained'][key]
        require(rows==profile['features']['profiles'][str(k)],'Spatial bin aggregation')
        profiles[k]=rows;expected['P'+str(k)]=j+moments(rows)
    order=sorted(range(32),key=lambda i:hashlib.sha256(f'B6an-shuffle:{label}:{i}'.encode()).digest())
    require(order==profile['features']['shuffle_order'],'Input-only shuffle order')
    expected['Ps32']=j+moments([profiles[32][i] for i in order])
    require(set(vectors)==set(expected),'Feature model coverage')
    for name in expected:
        require(len(vectors[name])==len(expected[name]),'Feature length')
        for x,y in zip(vectors[name],expected[name]):close(x,y)


def verify_models(models,training):
    import numpy as np
    require(models['training_labels']==[r['label'] for r in training] and all(r['split']=='calibration' for r in training),'Fit split/labels')
    y=np.array([r['target'] for r in training],float)
    for policy in ('original','shifted'):close(models['constants'][policy],sum(r['target'] for r in training if r['policy']==policy)/sum(r['policy']==policy for r in training))
    require(models['lambda_value']==1 and set(models['models'])==set(NAMES[2:]),'Frozen ridge design')
    for name,m in models['models'].items():
        x=np.array([r['vectors'][name] for r in training],float);mean=x.mean(0);std=x.std(0);std[std==0]=1;z=(x-mean)/std
        # Augmented least squares verifies the saved normal-equation solution.
        coef=np.linalg.lstsq(np.vstack((z,np.eye(x.shape[1]))),np.r_[y-y.mean(),np.zeros(x.shape[1])],rcond=None)[0]
        for saved,expected in ((m['mean'],mean),(m['scale'],std),(m['coefficients'],coef)):
            require(len(saved)==len(expected),'Model dimension')
            for u,v in zip(saved,expected):close(u,float(v))
        close(m['intercept'],float(y.mean()))


def verify_forecast(row,saved,models,digest,baseline):
    require(saved['before_second_pass'] and saved['model_sha256']==digest and saved['policy']==row['policy'],'Forecast model identity')
    require(saved['vectors']==row['vectors'] and saved['predictions']==row['predictions'],'Persisted forecast equality')
    require(row['target']==row['target_counts']['output']['bits']-baseline['target_counts']['output']['bits'],'Target subtraction')
    predicted={'Z':0.,'C':models['constants'][row['policy']]}
    for name,m in models['models'].items():
        predicted[name]=m['intercept']+sum(c*(x-u)/s for c,x,u,s in zip(m['coefficients'],row['vectors'][name],m['mean'],m['scale']))
    for name in NAMES:close(predicted[name],row['predictions'][name])


def verify_scores(rows,saved):
    metrics={}
    for group in ('all','original','shifted'):
        selected=rows if group=='all' else [r for r in rows if r['policy']==group];require(selected,'Policy coverage');metrics[group]={}
        for name in NAMES:
            errors=[r['predictions'][name]-r['target'] for r in selected];n=len(errors)
            m=dict(mae=sum(map(abs,errors))/n,rmse=math.sqrt(sum(v*v for v in errors)/n),maximum=max(map(abs,errors)),bias=sum(errors)/n,
                sign_errors=sum(math.copysign(1,r['target'])!=(0 if r['predictions'][name]==0 else math.copysign(1,r['predictions'][name])) for r in selected if r['target']))
            metrics[group][name]=m
            for key in m:close(m[key],saved['metrics'][group][name][key])
    for key,comparators in [('combined_profile_usefulness',('Z','C','G','E')),('spatial_profile_contribution',('J','Ps32'))]:
        passed=all(metrics['all'][m]['mae']>0 and metrics['all']['P32']['mae']<=.8*metrics['all'][m]['mae'] for m in comparators)
        passed &= all(metrics[p]['P32']['mae']<=metrics[p][m]['mae'] for p in ('original','shifted') for m in comparators)
        require(passed==saved[key],'Score gate')
    return metrics


def support_diagnostics(models,training,evaluation):
    """Post-hoc input coverage description only; never alters a predictor or gate."""
    import numpy as np
    result={}
    for name,m in models['models'].items():
        x=np.array([r['vectors'][name] for r in training]);z=(x-np.array(m['mean']))/np.array(m['scale'])
        lo,hi=x.min(0),x.max(0)
        result[name]=dict(features=x.shape[1],calibration_centered_numerical_rank=int(np.linalg.matrix_rank(z)),
            constant_features=int(sum(lo==hi)),evaluation_rows_outside_calibration_coordinate_ranges=[r['label'] for r in evaluation if np.any(np.array(r['vectors'][name])<lo) or np.any(np.array(r['vectors'][name])>hi)])
    return result


def reconcile(root,folder,digest):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');manifest=read(folder/'manifest.json')
    for name,d in manifest['artifacts'].items():require(sha(folder/name)==d,'Artifact identity: '+name)
    for name,d in manifest['code'].items():require(sha(root/name)==d,'Frozen code identity')
    for name,d in manifest['inputs'].items():require(sha(name)==d['sha256'],'Input identity')
    summary=read(folder/'summary.json');admission=read(folder/'admission.json')
    if summary['status']=='bounded-feasibility-stop':
        require(manifest['status']==summary['status'] and summary['new_response_cells']==0 and admission['status']==summary['status'],'Feasibility stop')
        require(not list(folder.glob('*_result.json')),'No response after infeasibility')
        return dict(status='verified-feasibility-stop',admitted={p:sum(r['split']==p for r in admission['accepted']) for p in ('calibration','evaluation')},run_summary=summary)
    require(manifest['status']==summary['status']=='completed' and admission['status']=='admitted','Completed pilot')
    train,test=read(folder/'calibration.json'),read(folder/'evaluation.json');models=read(folder/'models.json');scores=read(folder/'scores.json')
    require(len(train)==len(test)==16 and len({r['label'] for r in train+test})==32,'Row coverage')
    controls={r['label']:r for r in admission['accepted']};require(len(controls)==16,'Control coverage')
    require({r['label'] for r in train+test}=={c+'_'+p for c in controls for p in ('original','shifted')},'Admitted response coverage')
    certificate=read(folder/'source_certificate.json')
    for row in train+test:
        require(row['split']==controls[row['control']]['split'],'Admitted cohort identity')
        require(row['source_sha256']==certificate['control_payload_sha256'][row['control']],'Admitted source identity')
    verify_models(models,train);model_digest=sha(folder/'models.json');checked=0;sizes=[]
    baseline={p:read(folder/('baseline_'+p+'_result.json')) for p in ('original','shifted')}
    base_profiles={p:read(folder/('baseline_'+p+'_profile.json')) for p in baseline}
    phases=[json.loads(line)['phase'] for line in (folder/'events.jsonl').read_text().splitlines()]
    freeze=phases.index('Models frozen before evaluation targets')
    for p,profile in base_profiles.items():checked+=verify_report(profile['first'])
    for row in train+test:
        label=row['label'];policy=row['policy'];profile=read(folder/(label+'_profile.json'))
        require(row==read(folder/(label+'_result.json')) and row['status']=='verified','Individual result binding')
        require(sha(folder/(label+'_profile.json'))==row['profile_sha256'],'Profile binding')
        checked+=verify_report(profile['first']);verify_features(profile,base_profiles[policy],row['control'],policy)
        require(row['vectors']==profile['features']['vectors'],'Saved feature projection')
        require(row['target']==row['target_counts']['output']['bits']-baseline[policy]['target_counts']['output']['bits'],'Response target')
        if row in test:
            verify_forecast(row,read(folder/(label+'_prediction.json')),models,model_digest,baseline[policy])
            require(freeze<phases.index(label+': prediction persisted before H2')<phases.index(label+': Graph H2 target')<phases.index(label+': Rope H2 target'),'Forecast-before-target event order')
        else:require(phases.index(label+': Rope H2 target')<freeze,'Calibration before fit')
        sizes.append(dict(label=label,descriptor_bytes=serialized_bytes(profile['descriptor']),profiles_bytes={k:serialized_bytes(v) for k,v in profile['features']['profiles'].items()},vector_bytes={k:serialized_bytes(v) for k,v in row['vectors'].items()}))
    verify_scores(test,scores)
    costs={k:sum(r['timings']['Graph'].get(k,0) for r in test) for k in scores['evaluation_cost_seconds']}
    for k,v in costs.items():close(v,scores['evaluation_cost_seconds'][k])
    require(scores['conditional_compute_saving']==(costs['feature_extraction']+costs['inference']<costs['second_pass_oracle']),'Compute-saving flag')
    return dict(status='verified-readout',integer_equalities_checked=checked,run_summary=summary,scores=scores,serialized_sizes=sizes,model_bytes=(folder/'models.json').stat().st_size,
        predictions_checked=16,model_reconciliation='Augmented least squares; saved ridge parameters unchanged',new_H_passes_recomputed=0,
        posthoc_input_support=support_diagnostics(models,train,test))
