"""B6dq: complete two fixed cohorts, preserving the model and all quality gates."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_balanced_context_forecasts as previous

ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO/'results/hsi_v2/context_forecast_completion'
PLAN = ROOT/'docs/prereg/HSI_v2_B6dq_Context_Forecast_Completion_v0.1.md'
AUTH = ROOT/'msgs/20261106T1106_iban_to-ariadna_forecast-completion-block.md'
PACKAGE = previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA = '5CB99DFF165A06DCDE79DD189BF20B2202FB45AA032498EC574334C27299C54C'
REFERENCE = previous.BASE/'B22_train_B23_B24_balanced_two1024_20261106'
VALIDATION = BASE/'validation_20261106.json'
CHECKPOINT = datetime.fromisoformat('2026-11-06T13:06:00+01:00')
REPLACE = ('old:copy1:23', 'new:copy1:24')
ATTEMPTS = 4096
CODE = list(dict.fromkeys([Path(__file__), REPO/'tests/test_context_forecast_completion.py', *previous.CODE]))
sha, require, study = previous.sha, previous.require, previous.study
LIMITS = {**previous.LIMITS, 'attempts_per_batch': ATTEMPTS, 'max_attempts':32768, 'estimated_execution_seconds':200,
          'checkpoint':CHECKPOINT.isoformat(), 'replacement_cohorts':list(REPLACE)}


def code(): return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.preparation.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior)
        self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        require(datetime.now(timezone.utc)<CHECKPOINT,'Block checkpoint reached; report to Iban')
        require(time.monotonic()-self.start<870 and self.peak<=4<<30,'Time/RSS ceiling (closure reserved)')
        require(self.bytes<108<<20,'Output ceiling (closure reserved)')
        if time.monotonic()-self.last>15:self.progress(self.done,self.total,True)


def seed(key,batch):
    return int.from_bytes(hashlib.sha256(f'B6dq-v1:{key}:{batch}'.encode('ascii')).digest(),'big')


def check_reference(f):
    keys={f'{bank}:copy{c}:{d}' for bank in ('old','new') for c in (1,2) for d in (22,23,24)}
    require(set(f['cells'])==keys and f['cohorts']==12,'Complete fixed domain')
    require(f['status']=='preparation-insufficient' and f['target_original_scores_computed']==0,'Originals remain closed')
    failed={k for k,c in f['cells'].items() if not all(b['quality'] for b in c['batches'])}
    require(failed==set(REPLACE),'Exactly the two preregistered cohort failures')
    for key,c in f['cells'].items():
        require(len(c['batches'])==2,'Two fixed batches')
        if not key.endswith(':22'):
            require(c['target_original_computed'] is False and 'original' not in c and 'original_bins' not in c,'No target score')


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify immutable B6dp package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited identity '+e['path'])
        b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');receipt=read(previous.BASE/'result_validation_receipt_20261106.json')
    require(manifest['status']=='completed' and manifest['failure'] is None and manifest['code']==previous.code(),'Frozen B6dp run')
    require(receipt['status']=='validated' and receipt['manifest_sha256']==sha(REFERENCE/'manifest.json'),'B6dp result validated')
    f=read(REFERENCE/'forecasts.json');check_reference(f)
    views={key:read(REFERENCE/(key.replace(':','_')+'_view.json')) for key in REPLACE}
    affinities={key:read(REFERENCE/('_'.join(key.split(':')[:2])+'_22_affinities.json')) for key in REPLACE}
    return f,views,affinities


def execute(b):
    inherited,views,affinities=inputs(b);result=copy.deepcopy(inherited);attempts=0
    for key in REPLACE:
        cell=result['cells'][key];v=views[key];a=affinities[key];batches=[]
        for batch in range(2):
            sample=study.predict(v,a,seed(key,batch),ATTEMPTS,b.guard,
                lambda name:b.begin(f'{key} batch{batch} {name}',ATTEMPTS),b.progress)
            require(not sample['rank1'],'Previously certified nonconstant model law')
            attempts+=2*ATTEMPTS
            stem=key.replace(':','_')+f'_batch{batch}'
            for law in ('null','model','scaling'):b.save(stem+'_'+law+'.json',sample[law])
            dev=result['cells'][cell['development']]['batches'][batch]
            qualified=sample['quality'] and dev['quality'] and cell['coverage']['seen_path_sites']>0 and cell['coverage']['seen_content_sites']>0
            batches.append(dict(null=sample['null']['summary'],model=sample['model']['summary'],rank1=False,
                prediction=sample['prediction'],development_constant=dev['constant'],quality=qualified))
        cell['batches']=batches
        cell['status']='qualified-forecast' if all(x['quality'] for x in batches) else 'forecast-insufficient'
        b.save('partial_'+key.replace(':','_')+'.json',cell)
    require(attempts==32768,'Fixed attempts completed')
    for key in result['cells']:
        if key not in REPLACE:require(result['cells'][key]==inherited['cells'][key],'Retained cell unchanged')
    result['status']='forecasts-ready' if all(b['quality'] for c in result['cells'].values() for b in c['batches']) else 'preparation-insufficient'
    result['attempts']=attempts
    result['retained_attempts']=32768
    result['forecast_sources']={k:dict(stage='B6dq' if k in REPLACE else 'B6dp',run=(b.folder if k in REPLACE else REFERENCE).relative_to(ROOT).as_posix(),
        attempts_per_law_batch=ATTEMPTS if k in REPLACE else 1024) for k in result['cells']}
    b.save('forecasts.json',result);return result


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New stage directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved stage')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+200+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Full estimate and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dq | two fixed cohorts, two4096 lots per law |32768 new draws\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;30s/20MiB reserved; one worker; no resume/pooling; originals closed.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen code after run');b.guard();status='completed'
        print('Completed: '+result['status']+'. Validate frozen forecasts before separate target evaluation.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve incomplete outputs; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-context-forecast-completion-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
            elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
            artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
