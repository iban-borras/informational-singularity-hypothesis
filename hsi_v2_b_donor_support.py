"""B6fh complete finite donor census and separate verification."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import donor_support as study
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
    print('B6fh |1 fixed source; complete groups and maximal runs |900s/4GiB/128MiB whole stage |1 worker',flush=True)
    try:
        guard();source=next(x['word'] for x in json.loads((ROOT/cfg['source_path']).read_text()) if x['n']==4)
        require(len(source)==124,'Fixed F4 length')
        if a.check:
            from v2.predictive_growth import donor_support_check as checker
            from v2.predictive_growth.nonprimitive_uniqueness_check import _build
            graph,_,frames,_=_build('1111',guard)
            require(graph.expand(frames[3])==source,'Independent source reconstruction')
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer completion')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
            result=json.loads((a.output/'census.json').read_text());b.log('verify','Complete independent group/run parsing and source reconstruction')
            checker.verify(source,result,guard)
            require(json.loads((a.output/'gates.json').read_text())==dict(donor_gate=result['summary']['status'],genealogy='NOT_EVALUATED',output_margins='NOT_EVALUATED',collision_contrast='NOT_EVALUATED'),'Downstream gates not evaluated')
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),summary=result['summary'],elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:
            b.log('census','All complete groups and all maximal binary runs; no H evaluation')
            result=study.census(source,guard);b.save('census.json',result)
            b.save('gates.json',dict(donor_gate=result['summary']['status'],genealogy='NOT_EVALUATED',output_margins='NOT_EVALUATED',collision_contrast='NOT_EVALUATED'))
        status='completed';b.log('completed','Independent census verified' if a.check else 'Census saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
