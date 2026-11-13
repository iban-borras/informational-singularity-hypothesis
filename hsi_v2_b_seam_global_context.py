"""B6ed global rank context, same-input global P reference and seam fractions."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import seam_global_context as study,seam_global_context_validation as checker
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.compressed_chains import Census
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def profile(raw,b,label):
    b.log('profile',label+'; complete finite/blocked/unmatched domain')
    c=Census(guard=b.guard,notify=lambda phase,done,total:None)
    fragment,initial,records=c.parse(raw);out=c.finish(fragment,initial)
    out['source_records']=records;weighted=checker.weighted_counts(c,fragment,b.guard);checker.check_profile(out,weighted)
    b.save(label+'_profile.json',out);b.save(label+'_weighted_check.json',weighted)
    return out


def execute(b,cfg):
    old=ROOT/cfg['prior_run'];eb=ROOT/cfg['cohort_run'];load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    partition=load(old/'stage_partition.json');report=load(old/'historical_H.json');aggregate=load(eb/'aggregation.json')
    require(aggregate['complete'] and aggregate['seams']==65 and aggregate['physical_sites']==461,'Fixed verified EB domain')
    source=partition['source'];require(sha(ROOT/source['path'])==source['sha256'],'Same retained source')
    g=scales.decode((ROOT/source['path']).read_bytes(),128<<20,b.guard);full=g.root;f0=g.sub(full,*partition['frames']['F0']);f1=g.sub(full,*partition['frames']['F1'])
    require({k:getattr(g.summaries[f0],k) for k in ('chars','bits','ones')}==report['input_counts'],'Same F0 summary')
    H=profile(g.encode(128<<20,f1),b,'H');require(H['initial']==report['output_counts'],'Same F1 summary')
    b.log('global-P','One unfragmented P on the same F0; no H replay')
    g.root=f0;rope=evolution.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;r0=evolution.graph_to_rope(g,rope);g.root=full;p0,_=rope.prune(r0)
    pg=evolution.rope_to_graph(rope,p0,b.guard);raw=pg.encode(128<<20)
    require(sum(p.stat().st_size for p in b.folder.parent.rglob('*') if p.is_file())+len(raw)<127<<20,'Whole package byte cap')
    with (b.folder/'global_P.bin').open('xb') as f:f.write(raw)
    P=profile(raw,b,'P');result=study.normalize(H,P,aggregate);b.save('normalization.json',result)
    verified=checker.validate(H,P,aggregate,result);b.save('verification.json',verified)
    b.save('source_binding.json',dict(source=source,frames=partition['frames'],global_P_sha256=scales.digest(raw),scope='retained construction, exposed retrospective same-input procedural contrast'))
    return dict(status='completed',ranks=len(result['rows']),H_finite=H['T'],P_finite=P['T'],finite_H_minus_P=H['T']-P['T'],
                seam_physical_groups=461,global_P_passes=1,new_H_full_passes=0,all_rank_domain=True,birth_accounting=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=json.loads(args.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6ed |same F0 global P / saved H(F0) |900s/4GiB/128MiB | no resume/fallback',flush=True)
    try:
        result=execute(b,cfg);status=result['status'];b.save('summary.json',result);b.log('completed','Global context complete; substantive synthesis after validation')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),invocation=[sys.executable,*sys.argv],
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,
            cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in args.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
