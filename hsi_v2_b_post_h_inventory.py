"""B6fj saved post-H state: copy-only versus full-circuit inventory controls."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import post_h_inventory as study
from v2.predictive_growth.historical_bridge_certificate import require


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Approval gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid'
    print('B6fj |one saved post-H state |5400 donor assignments and2048 birth assignments |900s/4GiB/128MiB |1 worker',flush=True)
    try:
        guard();load=lambda p:json.loads((ROOT/p).read_text())
        parent=load(cfg['parent_result']);trace=load(cfg['trace']);trim=load(cfg['trim'])
        if a.check:
            from v2.predictive_growth import post_h_inventory_check as checker
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer complete')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
            result=json.loads((a.output/'result.json').read_text());b.log('verify','Independent ancestry, saved H token maps, donor recursion and circuit replay')
            checker.verify(parent,trace,trim,result,guard)
        else:
            b.log('enumerate','Fixed post-H inventory; complete copy-only and circuit domains')
            result=study.execute(parent,trace,trim,guard)
        s=result['search'];summary=dict(source_chars=len(result['certificate']['source']),relaxed_examined=s['relaxed_total'],
            relaxed_sources=len(s['relaxed_words']),coherent_examined=s['coherent_examined'],coherent_assignments=len(s['coherent_assignments']),
            coherent_sources=len(s['coherent_words']),active_births=len(result['certificate']['active_births']),next_H='NOT_EVALUATED',collision_variation='NOT_EVALUATED')
        if a.check:
            require(summary==load((a.output/'summary.json').resolve()),'Summary reconciliation')
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),summary=summary,elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:b.save('result.json',result);b.save('summary.json',summary)
        status='completed';b.log('completed','Independent finite domains verified' if a.check else 'Both domains saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
