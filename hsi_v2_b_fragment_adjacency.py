"""B6fd retained-fragment census and bounded exhaustive F4 H geometry family."""
import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import hybrid_closure as hybrid,fragment_adjacency as study
from v2.predictive_growth.historical_bridge_certificate import require


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest().upper()


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Approval gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid';rows=[];selected=None
    old=ROOT/cfg['prior_run'];oldmanifest=json.loads((old/'manifest.json').read_text())
    for name,e in oldmanifest['artifacts'].items():require(sha(old/name)==e['sha256'],'Prior trace integrity')
    source=next(x['word'] for x in json.loads((old/'sources.json').read_text()) if x['n']==4)
    require(len(source)==124,'Fixed F4 length')
    if a.check:
        from v2.predictive_growth import hybrid_closure_check as hcheck,fragment_adjacency_check as check
        require(hcheck.construct_sources(guard)[4]==source,'Independent source')
        manifest=json.loads((a.output/'manifest.json').read_text());require(manifest['status']=='completed','Complete producer')
        for name,e in manifest['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Produced artifact integrity')
    def process(name,kind,record,word):
        nonlocal selected
        guard();analysis=study.analyze(record)
        if a.check:hcheck.verify_case(word,record['geometry'],record,guard);check.verify(record,analysis)
        row=dict(case=name,kind=kind,geometry=record['geometry'],**analysis['summary'],analysis_sha256=digest(analysis),no_trim_collision_classes=len(record['no_trim_description']['collisions']))
        rows.append(row)
        if kind=='exhaustive' and selected is None and row['collision_classes']:
            selected=dict(case=name,record=record,analysis=analysis,witness=study.select(record,analysis))
            if a.check:check.verify_selection(record,selected['witness'])
    print('B6fd |75 saved traces +7750 fixed F4 geometries |900s/4GiB/128MiB whole block |1 worker',flush=True)
    try:
        guard();sources={x['n']:x['word'] for x in json.loads((old/'sources.json').read_text())}
        for row in json.loads((old/'summary.json').read_text())['cases']:
            process(row['case'],'saved',json.loads((old/(row['case']+'.json')).read_text()),sources[row['n']])
        for width in range(2,126):
            if width%10==0:b.log('check' if a.check else 'compose',f'{len(rows)-75}/7750 new geometries; ETA varies with overlap and chunk count')
            for overlap in range(1,width):
                guard();geometry=dict(outer=125,inner=width,overlap=overlap)
                process(f'w{width:03d}_v{overlap:03d}','exhaustive',hybrid.trace(source,geometry,guard),source)
        result=dict(status='completed',saved_cases=75,exhaustive_cases=7750,selected_case=None if selected is None else selected['case'],rows=rows)
        require(len(rows)==7825,'Coverage')
        if a.check:
            require(json.loads((a.output/'summary.json').read_text())==result,'Full summary reconciliation')
            require(json.loads((a.output/'selected_witness.json').read_text())==selected,'Full selected certificate reconciliation')
            receipt=dict(status='passed',cases=len(rows),run_manifest_sha256=sha(a.output/'manifest.json'),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:b.save('summary.json',result);b.save('selected_witness.json',selected)
        status='completed';b.log('completed','Full finite family verified' if a.check else 'Full finite family saved; checker next')
    finally:
        if not a.check:
            if status!='completed':b.save('partial_summary.json',dict(status=status,rows=rows))
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
