"""B6et exhaustive tiny illustrative domains; no historical payload."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import joint_and_feasibility as study
from v2.predictive_growth.historical_bridge_certificate import require


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print('B6et | 7 fixed illustrative domains | <=4 origins / 2 labels | 900s/4GiB/128MiB whole-stage | 1 worker | no historical reads',flush=True)
    try:
        cases=json.loads((ROOT/cfg['cases']).read_text());pred=json.loads((ROOT/cfg['predictions']).read_text());require(len(cases)==len(pred)==7,'Fixed seven cases')
        results=[]
        for i,(case,expect) in enumerate(zip(cases,pred)):
            b.guard();r=study.evaluate(case);b.save(f'case{i:02d}.json',dict(case=case,result=r));results.append(r)
            require(dict(name=case['name'],domain_size=r['domain_size'],output_values=[c['values'] for c in r['certificates']],total_values=r['total_values'])==expect,'Prediction match')
            b.log('enumerate',f'{i+1}/7 complete domains; exact assignments {r["domain_size"]}')
        b.save('results.json',results);b.save('summary.json',dict(status='completed',cases=7,semantic_assignments=sum(r['domain_size'] for r in results),predictions_match=True,historical_runs=0,historical_H_realization_claim=False));status='completed';b.log('completed',f'Finite bank saved in {a.output}; independent checker next')
    except Exception as exc:
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
