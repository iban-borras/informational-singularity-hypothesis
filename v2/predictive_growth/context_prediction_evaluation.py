"""B6dr: exact scoring of frozen forecasts; no fitting or sampling."""
from fractions import Fraction as F
from .context_prediction_preparation import require


def ready(f):
    expected={f'{bank}:copy{c}:{d}' for bank in ('old','new') for c in (1,2) for d in (22,23,24)}
    require(set(f['cells'])==expected and f['status']=='forecasts-ready' and f['target_original_scores_computed']==0,'All forecasts frozen before target opening')
    require((f['cohorts'],f['development_cohorts'],f['target_cohorts'])==(12,4,8),'Fixed cohort counts')
    for key,cell in f['cells'].items():
        require(len(cell['batches'])==2 and all(b['quality'] for b in cell['batches']),'Every cohort/batch qualified')
        require(cell['status']==('qualified-development' if key.endswith(':22') else 'qualified-forecast'),'Consistent qualification status')
        for batch_index,batch in enumerate(cell['batches']):
            require(batch['null']['full_support']>=32 and batch['null']['quality'],'Uniform support gate')
            if key.endswith(':22'):
                require(cell['original'] is not None and batch['constant'] is not None,'Defined development')
                require(F(batch['constant'])==F(cell['original'])-F(batch['null']['mean']),'Development constant identity')
            else:
                require(cell['coverage']['seen_path_sites']>0 and cell['coverage']['seen_content_sites']>0,'Development coverage gate')
                require(not cell['target_original_computed'] and 'original' not in cell and 'original_bins' not in cell,'Closed targets')
                m=batch['model'];require(m['full_support']>=32 and m['quality'] and F(m['ess'])>=32 and F(m['max_normalized_weight'])<=F(1,10),'Model quality gates')
                require(F(batch['prediction'])==F(m['mean'])-F(batch['null']['mean']),'Frozen forecast identity')
                require(cell['development']==':'.join(key.split(':')[:2])+':22','Matching development cohort')
                dev=f['cells'][cell['development']];require(batch['development_constant']==dev['batches'][batch_index]['constant'],'Frozen comparator')
    targets=sorted(k for k in expected if not k.endswith(':22'));g=f['dependency_graph'];components=g['components']
    flat=[k for c in components for k in c]
    require(len(flat)==len(targets) and set(flat)==set(targets) and all(components),'Complete component partition')
    weights={k:F(1,len(components)*len(c)) for c in components for k in c}
    require({k:F(v) for k,v in g['weights'].items()}==weights and sum(weights.values())==1,'Known component weights')
    return targets,weights


def sign(x):return (x>0)-(x<0)


def evaluate(f,originals):
    targets,weights=ready(f);require(set(originals)==set(targets),'All eight originals required')
    rows={};missing=[]
    for key in targets:
        value=originals[key];s=None if value is None else F(value)
        require(s is None or 0<=s<=1,'Original score range')
        if s is None:missing.append(key)
        batches=[]
        for b in f['cells'][key]['batches']:
            pred,mu,constant=F(b['prediction']),F(b['null']['mean']),F(b['development_constant'])
            delta=None if s is None else s-mu
            errors=None if s is None else dict(model=abs(delta-pred),zero=abs(delta),development=abs(delta-constant))
            if errors is not None:require(errors['model']==abs(s-F(b['model']['mean'])),'Cancellation identity')
            batches.append(dict(observed_deviation=None if delta is None else str(delta),prediction=str(pred),development_constant=str(constant),
                uniform_mean=str(mu),model_mean=b['model']['mean'],observed_sign=None if delta is None else sign(delta),prediction_sign=sign(pred),
                absolute_errors=None if errors is None else {k:str(v) for k,v in errors.items()}))
        rows[key]=dict(original=value,weight=str(weights[key]),batches=batches)
    if missing:return dict(status='not-evaluable',criterion_met=None,missing_support_cohorts=missing,cohorts=rows,batches=[],subsets_dropped=False)
    groups={'all':targets,**{bank:[k for k in targets if k.startswith(bank+':')] for bank in ('old','new')},
            **{region:[k for k in targets if k.split(':')[1]==region] for region in ('copy1','copy2')}}
    batches=[]
    for batch in range(2):
        aggregates={}
        for label,keys in groups.items():
            total=sum(weights[k] for k in keys)
            mae={method:sum((weights[k]*F(rows[k]['batches'][batch]['absolute_errors'][method]) for k in keys),F())/total for method in ('model','zero','development')}
            absolute={method:mae[method]-mae['model'] for method in ('zero','development')}
            relative={method:None if mae[method]==0 else absolute[method]/mae[method] for method in absolute}
            passes={method:(relative[method] is not None and relative[method]>=F(1,10)) if label=='all' else absolute[method]>0 for method in absolute}
            aggregates[label]=dict(keys=keys,normalized_weights={k:str(weights[k]/total) for k in keys},mae={k:str(v) for k,v in mae.items()},
                absolute_gains={k:str(v) for k,v in absolute.items()},relative_gains={k:None if v is None else str(v) for k,v in relative.items()},passes=passes)
        passed=all(ok for a in aggregates.values() for ok in a['passes'].values())
        batches.append(dict(aggregates=aggregates,criterion_met=passed))
    passed=all(b['criterion_met'] for b in batches)
    return dict(status='criterion-met' if passed else 'criterion-not-met',criterion_met=passed,missing_support_cohorts=[],cohorts=rows,batches=batches,subsets_dropped=False)
