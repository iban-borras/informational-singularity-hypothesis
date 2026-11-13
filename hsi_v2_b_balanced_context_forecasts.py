"""B6dp: equivalent conditional model law with a balanced sampling proposal."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_context_prediction_preparation as preparation
import hsi_v2_b_certified_context_forecasts as previous
from v2.predictive_growth import balanced_context_forecasts as balanced
import hsi_v2_b_context_certificate_coverage as coverage

ROOT,REPO=preparation.ROOT,preparation.REPO
BASE=REPO/'results/hsi_v2/balanced_context_forecasts'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dp_Balanced_Context_Forecasts_v0.1.md'
AUTH=preparation.AUTH
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='30A8CFD7EF934AB1A3EC6960FADC8DBF3868A17D47F8BCC05354DB3E6F97F9A9'
REFERENCE=coverage.BASE/'B22_B23_B24_fixed922_20261106'
VALIDATION=BASE/'validation_20261106.json'
RESULT_AUDIT=ROOT/'docs/HSI_v2_B6dn_Result_Validation_20261106.md'
CODE=list(dict.fromkeys([Path(__file__),Path(balanced.__file__),REPO/'tests/test_balanced_context_forecasts.py',*previous.CODE]))
study,F,require=balanced,preparation.F,preparation.require
sha=preparation.sha
LIMITS={**preparation.LIMITS,'estimated_execution_seconds':250,'attempts_per_batch':1024,'max_attempts':40960,'int_max_str_digits':20000,'new_source_queries':0,'new_group_certificates':0}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(preparation.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify immutable B6do package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        path=ROOT/e['path'];require(path.stat().st_size==e['bytes'] and sha(path)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda path:b.read(path,ids[path.relative_to(ROOT).as_posix()])
    ref=previous.BASE/'B22_train_B23_B24_two512_20261106';m=read(ref/'manifest.json');s=read(ref/'forecasts.json')
    require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen completed B6do')
    checked=read(previous.BASE/'result_validation_receipt_20261106.json')
    require(checked['status']=='validated' and checked['manifest_sha256']==sha(ref/'manifest.json'),'Validated B6do output')
    require(s['status']=='preparation-insufficient' and s['attempts']==20480 and s['target_original_scores_computed']==0,'No target truth opened in B6do')
    return previous.inputs(b)


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New stage output directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved immutable forecast stage')
    for file,h in v['evidence'].items():require(sha(ROOT/file)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+250+30<=900 and (preparation.CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Prior, full estimate, reserve and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dp | same922 sites and model law; at most40,960 new fixed draws; target scores closed\nOutput:{folder}\n900s/4GiB/128MiB including prior{prior}s;30s/20MiB closure reserve. New B6dp-v1 seeds; balanced proposal, same model law; no pooling/retry/top-up/resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen implementation after run');b.guard();status='completed'
        print('Completed: '+result['status']+'. Target scores remain closed; audit forecasts and quality before evaluation.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve incomplete output; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-balanced-context-forecasts-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
             command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
             elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
             artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


# B6dm execution structure; new fixed1024 lots and explicit proposal diagnostics.

def execute(b):
    banks,catalogs,inventories,lengths=inputs(b); b.begin('Prefix cohorts, purge ancestry overlap',12)
    cells,graph=study.select(banks,catalogs,inventories,lengths,b.guard); b.guard()
    audit={key:{**{k:v for k,v in c.items() if k!='rows'},'retained_ids':[r['id'] for r in c['rows']]} for key,c in cells.items()}
    b.save('cohorts.json',audit); b.save('dependency_graph.json',graph); b.save('inventories.json',inventories)
    results={}; models={}; views={}; attempts=0; every=True
    for key,c in cells.items():
        b.guard(); b.progress(len(results),12)
        if not c['selection_ok']:
            results[key]=dict(status='selection-insufficient',eligible=len(c['eligible_ids']),retained=len(c['rows'])); every=False; continue
        v=study.mask(c['rows'],inventories); study.validate(v); views[key]=v; b.save(key.replace(':','_')+'_view.json',v)
        if c['depth'] != 22: continue
        a=study.fit(c['rows'],v); models[key]=a; b.save(key.replace(':','_')+'_affinities.json',a)
        # This is the only original-score call: explicitly development B22.
        require(c['depth']==22,'Development-only score gate')
        recipe=[v['contents'].index(r['word']) for r in c['rows']]
        bins=study.count_join(v,recipe); require(bins==study.count_pairs(recipe,study.compile_pairs(v),20),'Development original independent bins')
        original=study.score(bins); batches=[]
        for batch in range(2):
            label=f'{key} development batch{batch}'; b.begin(label,1024)
            null=study.sample(v,[[1]*len(v['contents']) for _ in v['paths']],study.seed(c['bank'],c['region'],22,batch),1024,False,b.guard,b.progress)
            attempts+=1024; b.save(key.replace(':','_')+f'_batch{batch}_null.json',null)
            mu=null['summary']['mean']; qualified=original is not None and null['summary']['quality']
            batches.append(dict(null=null['summary'],constant=str(original-F(mu)) if original is not None and mu is not None else None,quality=qualified))
        ok=all(x['quality'] for x in batches); every &= ok
        results[key]=dict(status='qualified-development' if ok else 'development-insufficient',sites=len(c['rows']),original=None if original is None else str(original),original_bins=bins,batches=batches)
    # Target views have no assignments. Run each target even if another cell fails.
    for key,c in cells.items():
        if c['depth']==22 or not c['selection_ok']:continue
        dev=f'{c["bank"]}:{c["region"]}:22'
        if dev not in models:
            results[key]=dict(status='development-selection-insufficient'); every=False;continue
        v=views[key]; a=models[dev]; dev_v=views[dev]
        seen_paths={g for g in dev_v['site_paths']}; seen_contents={i for i,n in enumerate(dev_v['counts']) if n}
        coverage=dict(seen_path_sites=sum(g in seen_paths for g in v['site_paths']),unseen_path_sites=sum(g not in seen_paths for g in v['site_paths']),
                      seen_content_sites=sum(n for i,n in enumerate(v['counts']) if i in seen_contents),sites=len(v['site_paths']),
                      seen_paths=sorted(seen_paths),seen_contents=sorted(seen_contents))
        batches=[]
        for batch in range(2):
            result=study.predict(v,a,study.seed(c['bank'],c['region'],c['depth'],batch),1024,b.guard,
                                 lambda name:b.begin(f'{key} batch{batch} {name}',1024),b.progress)
            attempts+=1024 if result['rank1'] else 2048
            b.save(key.replace(':','_')+f'_batch{batch}_scaling.json',result['scaling'])
            for law in ('null','model'):
                if law=='model' and result['rank1']:continue
                b.save(key.replace(':','_')+f'_batch{batch}_{law}.json',result[law])
            qualified=result['quality'] and results[dev]['batches'][batch]['quality'] and coverage['seen_path_sites']>0 and coverage['seen_content_sites']>0
            batches.append(dict(null=result['null']['summary'],model=result['model']['summary'],rank1=result['rank1'],prediction=result['prediction'],
                                development_constant=results[dev]['batches'][batch]['constant'],quality=qualified))
        ok=all(x['quality'] for x in batches);every &= ok
        results[key]=dict(status='qualified-forecast' if ok else 'forecast-insufficient',sites=len(v['site_paths']),development=dev,coverage=coverage,batches=batches,target_original_computed=False)
        b.save('partial_'+key.replace(':','_')+'.json',results[key])
    require(len(results)==12 and attempts<=40960,'Whole domain accounted')
    summary=dict(status='forecasts-ready' if every else 'preparation-insufficient',cells=results,attempts=attempts,
                 target_original_scores_computed=0,cohorts=12,development_cohorts=4,target_cohorts=8,
                 independent_historical_validation=False,quality_is_error_guarantee=False,dependency_graph=graph)
    b.save('forecasts.json',summary); return summary


if __name__=='__main__':main()
