"""B6eb: fixed65 output seams, all matched groups and source endpoint pairs."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import seam_census as study
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.historical_bridge_certificate import require,model_text,Limit


def execute(b,cfg):
    old=ROOT/cfg['prior_run'];load=lambda n:json.loads((old/n).read_text(encoding='utf-8'))
    partition=load('stage_partition.json');report=load('historical_H.json');source=partition['source']
    require(sha(ROOT/source['path'])==source['sha256'],'Frozen retained source')
    g=scales.decode((ROOT/source['path']).read_bytes(),128<<20,b.guard);full=g.root
    f0=g.sub(full,*partition['frames']['F0']);f1=g.sub(full,*partition['frames']['F1'])
    b.log('enumerate','All65 fixed output seams; include finite and blocked matched groups')
    cohort=study.select(g.encode(128<<20,f1),report,b.guard);b.save('cohort.json',cohort)
    if not cohort['complete']:return dict(status='incomplete-enumeration',reason=cohort['reason'],selected_sites=len(cohort['sites']))
    g.root=f0;rope=evolution.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;r0=evolution.graph_to_rope(g,rope);g.root=full;rows=[];literal_bytes=0
    for i,site in enumerate(cohort['sites']):
        b.guard();row=study.certificate(site,rope,r0,report,partition['frames']['base'][1]);size=site['stop']-site['start']
        if size>study.LITERAL_CAP:row['literal_status']='over-site-cap'
        elif literal_bytes+size>study.TOTAL_LITERAL_CAP:row['literal_status']='over-total-cap'
        else:
            row['word']=model_text(g,g.sub(f1,site['start'],site['stop']),ceiling=study.LITERAL_CAP)
            literal_bytes+=size;row['literal_status']='available'
        rows.append(row);b.save(f'certificate_{i:04d}.json',row)
        if (i+1)%32==0 or i+1==len(cohort['sites']):b.log('certificate',f"{i+1}/{len(cohort['sites'])} physical groups; source endpoint pairs")
    b.save('certificates.json',rows);summary=study.aggregate(cohort,rows);b.save('aggregation.json',summary)
    from v2.predictive_growth import seam_census_validation as checker
    verification=checker.validate(cohort,rows,report,partition['frames']['base'][1],guard=b.guard)
    require(verification['summary']==summary,'Independent aggregation and denominators');b.save('verification.json',verification)
    return dict(status='completed',**summary,literal_bytes=literal_bytes,new_full_H_passes=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=json.loads(args.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6eb |65 fixed seams |900s/4GiB/128MiB | no resume/fallback; pairing-only census',flush=True)
    try:
        result=execute(b,cfg);status=result['status'];b.save('summary.json',result);b.log('completed',status+'; review before interpretation')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),invocation=[sys.executable,*sys.argv],
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,
            cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in args.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
