"""B6fe fixed balanced H collision: exact token deletion and restoration certificate."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from hsi_v2_b_fragment_adjacency import digest
from v2.predictive_growth import hybrid_closure as hybrid,trim_collision as study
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
    print('B6fe |1 fixed balanced 19/12 case |900s/4GiB/128MiB whole block |1 worker |no retry',flush=True)
    try:
        guard();prior=ROOT/cfg['prior_run'];manifest=json.loads((prior/'manifest.json').read_text())
        for name,e in manifest['artifacts'].items():require(sha(prior/name)==e['sha256'],'Prior integrity')
        prior_row=next(r for r in json.loads((prior/'summary.json').read_text())['rows'] if r['case']=='w019_v012' and r['kind']=='exhaustive')
        source=next(r['word'] for r in json.loads((ROOT/cfg['source_path']).read_text()) if r['n']==4)
        require(len(source)==124,'Fixed F4');geometry=dict(outer=125,inner=19,overlap=12)
        if a.check:
            from v2.predictive_growth import hybrid_closure_check as hc,fragment_adjacency_check as fc,trim_collision_check as checker
            require(hc.construct_sources(guard)[4]==source,'Independent source')
            current=json.loads((a.output/'manifest.json').read_text());require(current['status']=='completed','Producer complete')
            for name,e in current['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
            record=json.loads((a.output/'trace.json').read_text());cert=json.loads((a.output/'certificate.json').read_text())
            hc.verify_case(source,geometry,record,guard);fc.verify(record,cert['actual_analysis']);fc.verify_selection(record,cert['selected'])
            b.log('verify','Exact embedding, complete gaps and every restoration')
            checker.verify(record,cert,guard)
        else:
            b.log('reconstruct','Same source, same cuts, actual trim and no-trim embedding')
            record=hybrid.trace(source,geometry,guard);cert=study.build(record,guard)
        analysis=cert['actual_analysis'];row=dict(case='w019_v012',kind='exhaustive',geometry=geometry,**analysis['summary'],analysis_sha256=digest(analysis),no_trim_collision_classes=len(record['no_trim_description']['collisions']))
        require(row==prior_row,'Complete B6fd case reconciliation')
        result=dict(status='completed',case='w019_v012',prior_row=prior_row,selected_words=[r['word'] for r in cert['selected']['runs']],length=cert['selected']['length'],ones=cert['selected']['ones'],raw_tokens=len(cert['raw_tokens']),deleted_tokens=len(cert['deleted_raw_positions']),selected_gaps=len(cert['gaps']),restorations=len(cert['restorations']))
        if a.check:
            require(result==json.loads((a.output/'summary.json').read_text()),'Summary reconciliation')
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),restorations=len(cert['restorations']),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:
            b.save('trace.json',record);b.save('certificate.json',cert);b.save('summary.json',result)
        status='completed';b.log('completed','Fixed certificate verified' if a.check else 'Fixed certificate saved; checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
