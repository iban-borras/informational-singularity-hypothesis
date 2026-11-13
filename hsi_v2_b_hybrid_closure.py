"""B6fc fixed synthetic H geometry sweep and exact collision certificates."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import hybrid_closure as study
from v2.predictive_growth.historical_bridge_certificate import require


def jobs(sources):
    out=[]
    for n,w in sources:
        out.append((f'n{n:02d}_reference','reference',n,w,dict(outer=len(w)+1,inner=len(w)+1,overlap=1)))
        for mode,outer in enumerate((len(w)+1,64)):
            for inner in (8,16,32,64):
                for overlap in (1,2,4):out.append((f'n{n:02d}_o{mode}_i{inner:02d}_v{overlap:02d}','sweep',n,w,dict(outer=outer,inner=inner,overlap=overlap)))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid';summary=[];selected=None;checks=[]
    print('B6fc |72 scaled geometries +3 references |900s/4GiB/128MiB whole block |1worker |no retry',flush=True)
    try:
        guard()
        if a.check:
            from v2.predictive_growth import hybrid_closure_check as checker
            manifest=json.loads((a.output/'manifest.json').read_text());require(manifest['status']=='completed','Producer complete')
            for name,e in manifest['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Produced artifact')
            sources=sorted(checker.construct_sources(guard).items())
            saved=json.loads((a.output/'sources.json').read_text());require(saved==[dict(n=n,word=w) for n,w in sources],'Independent source construction')
        else:
            sources=study.sources(guard);b.save('sources.json',[dict(n=n,word=w) for n,w in sources])
        for index,(name,kind,n,w,geometry) in enumerate(jobs(sources)):
            guard()
            if index%10==0:b.log('verify' if a.check else 'trace',f'{index}/75 cases; exact bounded source spans, ETA varies by geometry')
            if a.check:
                record=json.loads((a.output/(name+'.json')).read_text());checks.append(checker.verify_case(w,geometry,record,guard))
            else:
                record=study.trace(w,geometry,guard);require(not study.describe(w)['collisions'] and not record['global_description']['collisions'],'Theorem-backed baseline');b.save(name+'.json',record)
            if kind=='reference':require(record['protected'] and record['same_word_as_global_P'],'Unfragmented reference')
            d=record['actual_description'];entry=dict(case=name,kind=kind,n=n,geometry=geometry,unsafe_boundaries=len(record['unsafe_boundaries']),trim_mismatches=len(record['trim_mismatch_chunks']),protected=record['protected'],same_word_as_global_P=record['same_word_as_global_P'],collision_classes=len(d['collisions']),no_trim_collision_classes=len(record['no_trim_description']['collisions']),output_balanced=d['balance']['balanced']);summary.append(entry)
            if selected is None and kind=='sweep' and d['collisions']:
                selected=dict(case=name,n=n,geometry=geometry,certificate=study.witness(record))
                if a.check:checker.verify_witness(record,selected['certificate'])
        result=dict(status='completed',cases=summary,selected_case=None if selected is None else selected['case'],historical_scale_claim=False)
        if a.check:
            require(json.loads((a.output/'summary.json').read_text())==result and json.loads((a.output/'selected_witness.json').read_text())==selected,'Selection and summary reconcile')
            receipt=dict(status='passed',run_manifest_sha256=sha(a.output/'manifest.json'),case_count=len(checks),implementation_oracle='unchanged historical Rope H',selected_case=result['selected_case'],elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
        else:b.save('summary.json',result);b.save('selected_witness.json',selected)
        status='completed';b.log('completed','Fixed pilot verified' if a.check else 'Fixed pilot saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
