"""Saved-report B6ap reconciliation; no producer arithmetic or H execution."""
from fractions import Fraction
from .first_divergence_readout import read,sha,require,verify_report,FIELDS

CONTROLS=('d01','d02','d05','d09')
PLAN_EFFECTS=('plan_on_reference','plan_on_control')


def pair(v):
    v=Fraction(v);return [v.numerator,v.denominator]


def verify_cell(reports,row,prediction):
    checked=0;parts={}
    for key,r in reports.items():
        checked+=verify_report(r);parts[key]={}
        for k in FIELDS:
            overlap=sum(c['input'][k] for c in r['chunks'])-r['input'][k]
            whole=r['whole_prune'][k];correction=r['pretrim'][k]-whole
            v=dict(B=whole,O=overlap,S=overlap-correction,R=r['removed'][k],K=r['output'][k]-whole,T=r['output'][k])
            require(v==row['components'][key][k],'Component decomposition');checked+=6
            parts[key,k]=v
    for a,b in [('00','01'),('10','11')]:
        require(reports[a]['input']==reports[b]['input'] and reports[a]['whole_prune']==reports[b]['whole_prune'],'Same-input invariant')
    require(reports['00']['input']==reports['10']['input'],'Equal-count admission')
    require(reports['00']['dispatch']==reports['10']['dispatch'] and reports['01']['dispatch']==reports['11']['dispatch'],'Crossed schedule identity')
    links=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
    for name,(a,b) in links.items():
        for k in FIELDS:
            require(row['effects'][name][k]=={v:parts[b,k][v]-parts[a,k][v] for v in parts[a,k]},'Factorial effect');checked+=6
    for k in FIELDS:
        values={key:r['output'][k] for key,r in reports.items()}
        require(row['interaction'][k]==values['11']-values['10']-values['01']+values['00'],'Factorial interaction');checked+=1
    q0=sum(c[2] for c in reports['00']['dispatch']['inner']);q1=sum(c[2] for c in reports['11']['dispatch']['inner'])
    c=parts['00','bits'];coefs=dict(OT=Fraction(c['O']-c['R'],q0),K=Fraction(c['K'],q0),Z=Fraction(0))
    expected=dict(delta_q=q1-q0,reference_q=q0,coefficients={k:pair(v) for k,v in coefs.items()},predictions={k:pair((q1-q0)*v) for k,v in coefs.items()})
    require(prediction==row['prediction']==expected,'Frozen reference forecast')
    require(row['delta_q']==q1-q0 and row['event']==(q1-q0==-1),'Event class')
    for model,v in expected['predictions'].items():
        for effect in PLAN_EFFECTS:
            require(row['plan_residuals'][model][effect]==pair(Fraction(*v)-row['effects'][effect]['bits']['T']),'Prediction residual');checked+=1
    return checked


def verify_scores(rows,saved):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Row coverage')
    events=[r for r in rows if r['event']];others=[r for r in rows if not r['event']]
    require({r['label'] for r in events}=={'d05_original','d09_original'},'Event coverage')
    conditions={}
    for m in ('OT','K','Z'):
        failures=[]
        for r in events:
            for p in PLAN_EFFECTS:
                actual=r['effects'][p]['bits']['T'];pred=Fraction(*r['prediction']['predictions'][m])
                failures.append(actual<=0 or abs(pred-actual)>Fraction(abs(actual),5))
        conditions[m]=not any(failures)
    require(saved['event_prediction_20pct']==conditions,'Event prediction gate')
    dominance=all(abs(r['effects']['factual']['bits']['T'])>0 and abs(r['effects'][p]['bits']['T'])<=Fraction(abs(r['effects']['factual']['bits']['T']),5)
        for r in events for p in ('input_on_reference_plan','input_on_control_plan'))
    require(saved['event_dispatch_dominance_20pct']==dominance,'Dispatch dominance gate')
    amplitudes=lambda subset:[abs(r['effects'][p]['bits']['T']) for r in subset for p in PLAN_EFFECTS]
    require(saved['class_separation']==(min(amplitudes(events))>max(amplitudes(others))),'Class separation gate')
    for name,subset in [('all',rows),('event',events),('non_event',others),('original',[r for r in rows if r['policy']=='original']),('shifted',[r for r in rows if r['policy']=='shifted'])]:
        for m in ('OT','K','Z'):
            pairs=[(Fraction(*r['prediction']['predictions'][m]),r['effects'][p]['bits']['T']) for r in subset for p in PLAN_EFFECTS]
            errors=[abs(x-y) for x,y in pairs]
            expected=dict(mae=pair(sum(errors)/len(errors)),maximum=pair(max(errors)),effects=len(pairs),
                sign_errors=sum((x>0)-(x<0)!=(y>0)-(y<0) for x,y in pairs))
            require(saved['metrics'][name][m]==expected,'Metric reconciliation')


def reconcile(root,folder,digest,source):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');m=read(folder/'manifest.json');require(m['status']=='completed','Incomplete run')
    for name,d in m['artifacts'].items():require(sha(folder/name)==d,'Artifact identity')
    for name,d in m['code'].items():require(sha(root/name)==d,'Code identity')
    for name,d in m['inputs'].items():require(sha(name)==d['sha256'],'Input identity')
    binding=read(folder/'source_binding.json');forecasts=read(folder/'forecasts.json');rows=read(folder/'factorials.json');scores=read(folder/'scores.json')
    import json
    events=[json.loads(line)['phase'] for line in (folder/'events.jsonl').read_text().splitlines()]
    frozen=[i for i,p in enumerate(events) if p=='All 8 forecasts frozen before crossed responses']
    crossed=[i for i,p in enumerate(events) if '_01 H2 chunks' in p or '_10 H2 chunks' in p]
    require(len(frozen)==1 and crossed and frozen[0]<min(crossed),'Forecasts persisted before all crossed targets')
    require(binding['controls']==list(CONTROLS) and set(forecasts)=={r['label'] for r in rows},'Fixed controls and forecast coverage')
    checked=0;new=0;aliases=0
    for row in rows:
        label=row['label'];c,p=row['control'],row['policy'];reports={k:read(folder/name) for k,name in row['files']['Graph'].items()}
        for key,r in reports.items():require(r==read(folder/row['files']['Rope'][key]),'Complete Graph/Rope report')
        for subject,key in [('baseline','00'),(c,'11')]:
            profile=read(source/f'{subject}_{p}_profile.json');saved=read(source/f'{subject}_{p}_result.json')
            for engine in ('Graph','Rope'):
                h=read(folder/f'{subject}_{p}_{engine}_H1_binding.json')
                require(h['counts']==profile['first']['output'] and h['had_changes']==profile['first']['had_changes'] and h['descriptor']==profile['descriptor'],'Saved H1 replay binding')
                require(h['source_sha256']==binding['payload_sha256'][subject],'Source payload binding')
            require(reports[key]['descriptor']==profile['descriptor'] and reports[key]['input']==profile['first']['output'],'Report input binding')
            require(reports[key]['output']==saved['target_counts']['output'] and reports[key]['had_changes']==saved['target_counts']['had_changes'],'Factual H2 binding')
        for key,subject in [('01','baseline'),('10',c)]:
            require(reports[key]['descriptor']==read(source/f'{subject}_{p}_profile.json')['descriptor'],'Crossed natural descriptor')
        same=reports['00']['dispatch']==reports['11']['dispatch']
        for cross,factual in [('01','00'),('10','11')]:
            require((row['files']['Graph'][cross]==row['files']['Graph'][factual])==same,'Exact alias rule')
            require(reports[cross]['forced_dispatch']==(not same),'Forced dispatch flag')
        aliases+=2*same;new+=2*(not same)
        checked+=verify_cell(reports,row,forecasts[label])
    verify_scores(rows,scores)
    require(new==12 and aliases==4,'Cross and alias coverage')
    summary=read(folder/'summary.json');require(summary['new_crossed_cells']==new and summary['aliased_crossed_cells']==aliases,'Summary binding')
    require(summary['gates']=={k:scores[k] for k in ('event_prediction_20pct','event_dispatch_dominance_20pct','class_separation')},'Summary gates')
    return dict(status='verified-readout',integer_equalities_checked=checked,factorials_verified=len(rows),new_H_passes=0,new_fits=0,
        scores=scores,rows=rows,run_summary=summary)
