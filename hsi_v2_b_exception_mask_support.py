"""B6ej necessary compatibility gate over previously saved module pools."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import exception_mask_support as study
from v2.predictive_growth.historical_bridge_certificate import require, Limit


def execute(b,cfg):
    base=ROOT/cfg['prior_run'];manifest=json.loads((base/'manifest.json').read_text())
    require(sha(base/'manifest.json')==cfg['prior_manifest_sha256'] and manifest['status']=='completed','Prior completed binding')
    data={}
    b.save('criteria_before_reading.json',dict(all_physical_supports=35,actual_only=True,rank=1,exposed_reconciliation=True))
    for name in ('catalogue','selection','global_binding','recovery_replay','summary'):
        b.guard();p=base/(name+'.json');require(p.stat().st_size<=2<<20 and sha(p)==manifest['artifacts'][name+'.json'],'Bound compact input')
        data[name]=json.loads(p.read_text())
    require(data['global_binding']['status']=='verified' and data['global_binding']['supports']==35,'Historical binding')
    require(data['recovery_replay']==dict(status='verified-from-saved-rows',classes=34,exact_control=True,b6q_reconciled=True),'Recovery receipt')
    require(data['summary']['status']=='completed' and data['summary']['scientific_claims_valid'],'Prior valid result')
    result=study.reconcile(data['catalogue'],data['selection']);b.save('support.json',result)
    return dict(status='completed',**result['summary'],source_sha256=data['global_binding']['source_sha256'],new_source_queries=0,association_scores=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6ej | saved exceptional leaf support |35physical cores |900s/4GiB/128MiB | output {args.output} | no resume; partial cases retained',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status']
        b.log('completed','Saved-certificate support reconciled; independent review next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
            rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':main()
