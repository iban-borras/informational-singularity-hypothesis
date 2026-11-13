"""B6dm: prefix cohorts and freeze contextual forecasts without target scores."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import time
import psutil
import hsi_v2_b_copy2_pilot_replication as previous
from v2.predictive_growth import context_prediction_preparation as study

ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO/'results/hsi_v2/context_prediction_preparation'
PLAN = ROOT/'docs/prereg/HSI_v2_B6dm_Context_Prediction_Preparation_v0.1.md'
AUTH = ROOT/'msgs/20261106T0828_iban_to-ariadna_context-prediction-block.md'
PACKAGE = previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA = 'B38C9EB078EEE905415A3FB3ECA6CF9B3AD29DC2BF79C604B3F31B67426421EC'
VALIDATION = BASE/'validation_20261106.json'
CHECKPOINT = datetime.fromisoformat('2026-11-06T10:28:00+01:00')
CODE = list(dict.fromkeys([Path(__file__), Path(study.__file__), REPO/'tests/test_context_prediction_preparation.py', *previous.CODE]))
sha, require = previous.sha, study.require
LIMITS = dict(seconds=900, rss_bytes=4<<30, output_bytes=128<<20, reserve_seconds=30, reserve_bytes=20<<20,
              workers=1, attempts_per_batch=512, batches=2, max_attempts=20480, max_sites=256,
              variant='B', depths=[22,23,24], quarter='Q2', regions=['copy1','copy2'],
              target_original_scores=0, new_source_queries=0, new_group_certificates=0, H_calls=0, P_calls=0)


def code(): return {p.relative_to(ROOT).as_posix(): sha(p) for p in CODE}


class Budget:
    def __init__(self, folder, prior):
        self.folder=folder; self.start=time.monotonic()-prior; self.process=psutil.Process(); self.peak=0
        self.inputs={}; self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file()); self.last=0
        self.phase='Integrity'; self.done=0; self.total=0; self.phase_start=time.monotonic()

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        require(datetime.now(timezone.utc)<CHECKPOINT,'Block checkpoint reached; stop and report to Iban')
        require(time.monotonic()-self.start < 870 and self.peak <= 4<<30, 'Time/RSS ceiling (closure reserved)')
        require(self.bytes < 108<<20, 'Output ceiling (closure reserved)')
        if time.monotonic()-self.last > 15: self.progress(self.done,self.total,True)

    def save(self,name,obj,closure=False):
        raw=(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()
        require(self.bytes+len(raw) <= (128 if closure else 108)<<20,'Whole-stage output ceiling; closure reserve')
        with (self.folder/name).open('xb') as f: f.write(raw)
        self.bytes+=len(raw)

    def read(self,p,expected):
        require(p.stat().st_size <= 32<<20,'Saved metadata size ceiling')
        require(sha(p)==expected,'Input identity '+str(p)); self.inputs[p.relative_to(ROOT).as_posix()]=dict(sha256=expected,bytes=p.stat().st_size)
        self.guard(); return json.loads(p.read_text(encoding='utf-8'))

    def begin(self,name,total):
        self.phase=name; self.done=0; self.total=total; self.phase_start=time.monotonic(); self.progress(0,total,True)

    def progress(self,done,total,force=False):
        self.done=done; self.total=total; now=time.monotonic()
        if not force and now-self.last < 15 and done != total: return
        self.last=now; elapsed=now-self.phase_start; rate=done/elapsed if elapsed else 0
        eta=f'{(total-done)/rate:.1f}s' if rate else 'unavailable: phase just started'
        event=dict(phase=self.phase,done=done,total=total,elapsed_seconds=now-self.start,phase_seconds=elapsed,items_per_second=rate,eta=eta,rss_bytes=self.process.memory_info().rss,workers=1,resume=False)
        raw=(json.dumps(event)+'\n').encode(); require(self.bytes+len(raw)<108<<20,'Events output ceiling')
        with (self.folder/'events.jsonl').open('ab') as f:f.write(raw)
        self.bytes+=len(raw)
        print(f'{self.phase} | {done}/{total} items | {now-self.start:.1f}s global | {rate:.1f} items/s | ETA {eta} | RAM {event["rss_bytes"]/(1<<20):.1f} MiB | workers 1 | no resume',flush=True)


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA); b.begin('Verify inherited immutable package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path']; require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited identity '+e['path']); b.guard(); b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(previous.BASE/'B22_B23_B24_copy2_second512_20261105/manifest.json')
    require(manifest['status']=='completed' and manifest['failure'] is None and manifest['code']==previous.code(),'Frozen completed predecessor')
    old=REPO/'results/hsi_v2/common_support_bank/B22_B23_B24_fixed_bank_20261102'
    new=REPO/'results/hsi_v2/second_assignment_bank/B22_B23_B24_second_bank_20261103'
    inventories=read(REPO/'results/hsi_v2/copy2_reference_feasibility/B22_B23_B24_copy2_saved_20261105/feasibility.json')['inventories']
    require([x['id'] for x in inventories]==[60,156,194,195,223,224,239,250,251,314,315,325,352,353,355,356,366,399,403,412],'Fixed twenty inventories')
    banks={bank:{str(d):read(root/f'bank{d}/bank.json') for d in (22,23,24)} for bank,root in (('old',old),('new',new))}
    catalogs={bank:read(new/f'prepare/{bank}_catalog.json') for bank in ('old','new')}
    lengths=read(old/'bank22/lengths.json'); return banks,catalogs,inventories,lengths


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
            label=f'{key} development batch{batch}'; b.begin(label,512)
            null=study.sample(v,[[1]*len(v['contents']) for _ in v['paths']],study.seed(c['bank'],c['region'],22,batch),512,False,b.guard,b.progress)
            attempts+=512; b.save(key.replace(':','_')+f'_batch{batch}_null.json',null)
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
            result=study.predict(v,a,study.seed(c['bank'],c['region'],c['depth'],batch),512,b.guard,
                                 lambda name:b.begin(f'{key} batch{batch} {name}',512),b.progress)
            attempts+=512 if result['rank1'] else 1024
            for law in ('null','model'):
                if law=='model' and result['rank1']:continue
                b.save(key.replace(':','_')+f'_batch{batch}_{law}.json',result[law])
            qualified=result['quality'] and results[dev]['batches'][batch]['quality'] and coverage['seen_path_sites']>0 and coverage['seen_content_sites']>0
            batches.append(dict(null=result['null']['summary'],model=result['model']['summary'],rank1=result['rank1'],prediction=result['prediction'],
                                development_constant=results[dev]['batches'][batch]['constant'],quality=qualified))
        ok=all(x['quality'] for x in batches);every &= ok
        results[key]=dict(status='qualified-forecast' if ok else 'forecast-insufficient',sites=len(v['site_paths']),development=dev,coverage=coverage,batches=batches,target_original_computed=False)
        b.save('partial_'+key.replace(':','_')+'.json',results[key])
    require(len(results)==12 and attempts<=20480,'Whole domain accounted')
    summary=dict(status='forecasts-ready' if every else 'preparation-insufficient',cells=results,attempts=attempts,
                 target_original_scores_computed=0,cohorts=12,development_cohorts=4,target_cohorts=8,
                 independent_historical_validation=False,quality_is_error_guarantee=False,dependency_graph=graph)
    b.save('forecasts.json',summary); return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New stage output directory')
    require(datetime.now(timezone.utc)<CHECKPOINT,'Launch before block checkpoint')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text(encoding='utf-8'))
    require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved immutable implementation')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Review evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<870,'Charged prior')
    require((CHECKPOINT-datetime.now(timezone.utc)).total_seconds() >= 900-prior,'Entire remaining stage budget fits before checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dm | 12 prefixed cohorts; at most20,480 attempts; no target-original scores\nOutput:{folder}\n900s/4GiB/128MiB entire stage; prior{prior:.3f}s;30s/20MiB closure reserve. No retry/top-up/resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Code unchanged after run');b.guard();status='completed'
        print('Completed: '+result['status']+'. Target-original scores remain unopened. Audit readout before continuation.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve partial results; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-context-prediction-preparation-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
               command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
               elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
               artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__': main()
