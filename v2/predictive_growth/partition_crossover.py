"""B6ap exact accounting and fixed reference-cost forecasts; no source I/O."""
from fractions import Fraction
from . import first_divergence as trace

require=trace.require
FIELDS=trace.FIELDS
CONTROLS=('d01','d02','d05','d09')


def rational(value):
    value=Fraction(value)
    return [value.numerator,value.denominator]


def boundary_count(schedule):return sum(bool(c[2]) for c in schedule['inner'])


def components(report):
    result={}
    for k in FIELDS:
        x=report['input'][k];b=report['whole_prune'][k]
        o=sum(c['input'][k] for c in report['chunks'])-x
        s=sum(c['input'][k]-c['pruned'][k] for c in report['chunks'])-(x-b)
        r=report['removed'][k];t=report['output'][k]
        require(t==b+o-s-r,'B+O-S-R conservation')
        result[k]=dict(B=b,O=o,S=s,R=r,K=o-s-r,T=t)
    return result


def forecast(reference,schedule):
    base=reference['dispatch'];require(base['input_chars']==schedule['input_chars'] and base['geometry']==schedule['geometry'],'Equal crossover domain')
    q=boundary_count(base);require(q>0,'Positive reference boundary count')
    dq=boundary_count(schedule)-q;c=components(reference)['bits']
    return dict(delta_q=dq,reference_q=q,coefficients={m:rational(v) for m,v in
        dict(OT=Fraction(c['O']-c['R'],q),K=Fraction(c['K'],q),Z=Fraction(0)).items()},
        predictions={m:rational(v) for m,v in dict(OT=Fraction(dq*(c['O']-c['R']),q),K=Fraction(dq*c['K'],q),Z=Fraction(0)).items()})


def factorial(reports,prediction):
    require(set(reports)=={'00','01','10','11'},'Complete factorial')
    a,b,c,d=(reports[k] for k in ('00','01','10','11'))
    require(a['input']==b['input'] and c['input']==d['input'],'Fixed input counts')
    require(a['dispatch']==c['dispatch'] and b['dispatch']==d['dispatch'],'Fixed schedules')
    require(a['input']==c['input'],'Equal input count admission')
    require(prediction==forecast(a,d['dispatch']),'Frozen forecast binding')
    parts={name:components(report) for name,report in reports.items()};effects={}
    for name,left,right in [('plan_on_reference','00','01'),('plan_on_control','10','11'),
            ('input_on_reference_plan','00','10'),('input_on_control_plan','01','11'),('factual','00','11')]:
        effects[name]={k:{v:parts[right][k][v]-parts[left][k][v] for v in ('B','O','S','R','K','T')} for k in FIELDS}
    interaction={k:d['output'][k]-c['output'][k]-b['output'][k]+a['output'][k] for k in FIELDS}
    for k in FIELDS:
        require(effects['factual'][k]['T']==effects['plan_on_reference'][k]['T']+effects['input_on_control_plan'][k]['T']==
            effects['input_on_reference_plan'][k]['T']+effects['plan_on_control'][k]['T'],'Two factorial paths')
        require(effects['plan_on_reference'][k]['B']==effects['plan_on_control'][k]['B']==0,'Whole prune independent of dispatch')
    return dict(delta_q=prediction['delta_q'],event=prediction['delta_q']==-1,components=parts,effects=effects,interaction=interaction,
        plan_residuals={m:{p:rational(Fraction(*v)-effects[p]['bits']['T']) for p in ('plan_on_reference','plan_on_control')}
            for m,v in prediction['predictions'].items()})


def score(rows):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Eight paired rows')
    require({r['label'] for r in rows if r['event']}=={'d05_original','d09_original'} and all(r['delta_q'] in (-1,0) for r in rows),'Fixed event classes')
    plan=('plan_on_reference','plan_on_control');events=[r for r in rows if r['event']];other=[r for r in rows if not r['event']]
    event_accuracy={m:all(r['effects'][p]['bits']['T']>0 and 5*abs(Fraction(*r['plan_residuals'][m][p]))<=abs(r['effects'][p]['bits']['T'])
        for r in events for p in plan) for m in ('OT','K','Z')}
    dominance=all(r['effects']['factual']['bits']['T']!=0 and 5*abs(r['effects'][p]['bits']['T'])<=abs(r['effects']['factual']['bits']['T'])
        for r in events for p in ('input_on_reference_plan','input_on_control_plan'))
    separation=min(abs(r['effects'][p]['bits']['T']) for r in events for p in plan)>max(abs(r['effects'][p]['bits']['T']) for r in other for p in plan)
    metrics={}
    for group,selected in [('all',rows),('event',events),('non_event',other),('original',[r for r in rows if r['policy']=='original']),('shifted',[r for r in rows if r['policy']=='shifted'])]:
        metrics[group]={}
        for m in ('OT','K','Z'):
            errors=[Fraction(*r['plan_residuals'][m][p]) for r in selected for p in plan]
            pairs=[(r['effects'][p]['bits']['T'],Fraction(*r['prediction']['predictions'][m])) for r in selected for p in plan]
            metrics[group][m]=dict(mae=rational(sum(map(abs,errors))/len(errors)),maximum=rational(max(map(abs,errors))),
                sign_errors=sum((x>0)-(x<0)!=(y>0)-(y<0) for x,y in pairs),effects=len(errors))
    return dict(event_prediction_20pct=event_accuracy,event_dispatch_dominance_20pct=dominance,class_separation=separation,metrics=metrics)
