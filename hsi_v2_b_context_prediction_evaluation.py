"""B6dr: gated evaluation of frozen contextual forecasts against all originals."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_context_forecast_completion as previous
from v2.predictive_growth import context_prediction_evaluation as metric

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/context_prediction_evaluation'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dr_Context_Prediction_Evaluation_v0.1.md'
AUTH=previous.AUTH
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='17E80BBE0F310E6AB1C95C250A8BD6D3F3144768D94DD42363F52C91F7176511'
REFERENCE=previous.BASE/'two_pending_balanced_two4096_20261106'
MASKED=previous.REFERENCE
CATALOG=previous.previous.coverage.BASE/'B22_B23_B24_fixed922_20261106/cohort_catalogs.json'
VALIDATION=BASE/'validation_20261106.json'
CODE=list(dict.fromkeys([Path(__file__),Path(metric.__file__),REPO/'tests/test_context_prediction_evaluation.py',*previous.CODE]))
sha,require,study=previous.sha,previous.require,previous.study
CHECKPOINT=previous.CHECKPOINT
LIMITS={**previous.LIMITS,'attempts_per_batch':0,'max_attempts':0,'target_original_scores':8,'estimated_execution_seconds':120}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify frozen forecast package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        path=ROOT/e['path'];require(path.stat().st_size==e['bytes'] and sha(path)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda path:b.read(path,ids[path.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');receipt_path=previous.BASE/'result_validation_receipt_20261106.json';receipt=read(receipt_path)
    require(manifest['status']=='completed' and manifest['failure'] is None and manifest['code']==previous.code(),'Frozen complete forecast run')
    require(receipt['status']=='validated' and receipt['manifest_sha256']==sha(REFERENCE/'manifest.json'),'Forecast result validated')
    forecasts=read(REFERENCE/'forecasts.json');targets,weights=metric.ready(forecasts)
    cohorts=read(MASKED/'cohorts.json');inventories=read(MASKED/'inventories.json');graph=read(MASKED/'dependency_graph.json')
    require(forecasts['dependency_graph']==graph and sum(len(c['retained_ids']) for c in cohorts.values())==922,'Exact cohort and dependency identity')
    views={k:read(MASKED/(k.replace(':','_')+'_view.json')) for k in targets}
    b.guard()
    b.save('forecast_lock.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),forecasts_sha256=sha(REFERENCE/'forecasts.json'),
        manifest_sha256=sha(REFERENCE/'manifest.json'),validation_receipt_sha256=sha(receipt_path),package_sha256=PACKAGE_SHA,
        code=code(),targets=targets,weights={k:str(v) for k,v in weights.items()},dependency_graph=graph,target_scores_opened=False))
    print('Forecast lock saved; all gates passed. Opening only certified original assignments for the eight fixed targets.',flush=True)
    catalogs=read(CATALOG)
    rows={}
    for k in targets:
        bank,region,d=k.split(':');allrows=catalogs[bank]['by_depth'][d]['rows'];index={r['id']:r for r in allrows}
        require(len(index)==len(allrows),'Unique certified IDs')
        rows[k]=[index[i] for i in cohorts[k]['retained_ids']]
        require(study.mask(rows[k],inventories)==views[k],'Exact frozen target view before scoring')
    return forecasts,views,rows


def execute(b):
    forecasts,views,rows=inputs(b);originals={};details={};b.begin('Evaluate eight original assignments',8)
    for i,key in enumerate(sorted(rows),1):
        b.guard();v=views[key];study.validate(v);recipe=[v['contents'].index(r['word']) for r in rows[key]]
        require([recipe.count(c) for c in range(len(v['counts']))]==v['counts'],'Original margins')
        bins=study.count_pairs(recipe,study.compile_pairs(v),len(v['inventories']))
        require(bins==study.count_join(v,recipe),'Separate original bin counts')
        score=study.score(bins);originals[key]=None if score is None else str(score)
        details[key]=dict(ids=[r['id'] for r in rows[key]],recipe=recipe,bins=bins,score=originals[key],
            denominators={str(x['id']):sum(bins[2*j:2*j+2]) for j,x in enumerate(v['inventories'])},
            lost=[x['id'] for j,x in enumerate(v['inventories']) if not sum(bins[2*j:2*j+2])])
        b.progress(i,8)
    b.save('originals.json',details);result=metric.evaluate(forecasts,originals)
    result.update(target_original_scores_computed=8,forecasts_sha256=sha(REFERENCE/'forecasts.json'),
        forecast_lock_sha256=sha(b.folder/'forecast_lock.json'),retrospective=True,independent_historical_validation=False,
        new_draws=0,refit=False,quality_is_error_guarantee=False)
    b.save('evaluation.json',result);return result


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New evaluation directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved evaluation')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+120+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Full estimate and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dr | eight fixed originals, frozen forecasts, two batches | no draws/refit\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;30s/20MiB reserved, one worker, no resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen implementation after evaluation');b.guard();status='completed'
        print('Completed: '+result['status']+'. Preserve all errors and audit the result before interpreting.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve partial output; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-context-prediction-evaluation-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
            elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
            artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
