"""B6ec: fixed65 same-source-pair groups, exact ordered source support."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import retained_pair_support as study
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution,rank_group_lineage as lineage
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    old=ROOT/cfg['prior_run'];eb=ROOT/cfg['cohort_run'];load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    partition=load(old/'stage_partition.json');report=load(old/'historical_H.json')
    selected=[r for r in load(eb/'certificates.json') if r['pair_status']=='same-source-pair']
    demand=sum(len(r['memberships'])+1 for r in selected)
    require(len(selected)==65 and demand==132,'Fixed saved cohort and support-row demand')
    b.save('selection.json',dict(rule='all saved EB same-source-pair groups',keys=[r['key'] for r in selected],sites=65,support_rows=132))
    source=partition['source'];require(sha(ROOT/source['path'])==source['sha256'],'Retained source identity')
    g=scales.decode((ROOT/source['path']).read_bytes(),128<<20,b.guard);full=g.root;f0=g.sub(full,*partition['frames']['F0']);f1=g.sub(full,*partition['frames']['F1'])
    g.root=f0;rope=evolution.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;r0=evolution.graph_to_rope(g,rope);g.root=full;results=[]
    for i,site in enumerate(selected):
        b.guard();a,z=site['open_origin']['source'],site['close_origin']['source']+1
        span=site['output_span'];support=lineage.backward(rope,r0,report,*span)
        require(len(support)==len(site['memberships'])+1,'All intersected chunks represented')
        measured=study.metrics(support,[a,z],span);require(measured['target_partition_exact'],'Whole output partition')
        result=dict(key=site['key'],source_span=[a,z],output_span=span,memberships=site['memberships'],support=support,metrics=measured)
        b.save(f'support_{i:03d}.json',result)
        if measured['ordered_source_exact']:
            try:result['word_comparison']=study.compare(rope,r0,g,f1,[a,z],span,b.guard)
            except Limit as exc:
                result['word_comparison']=dict(status='unresolved',reason=str(exc));b.save(f'certificate_{i:03d}.json',result);raise
        else:result['word_comparison']=dict(status='not-tested-nonexact-support')
        results.append(result);b.save(f'certificate_{i:03d}.json',result)
        if (i+1)%16==0 or i+1==65:b.log('support',f'{i+1}/65 physical groups; gaps, duplicates, outside and order')
    b.save('certificates.json',results)
    from v2.predictive_growth import retained_pair_support_validation as checker
    verification=checker.validate(selected,results,report,guard=b.guard);b.save('verification.json',verification)
    summary=dict(status='completed',sites=65,support_rows=sum(len(r['support']) for r in results),
        exact_support=sum(r['metrics']['ordered_source_exact'] for r in results),
        word_comparisons=dict(Counter(r['word_comparison']['status'] for r in results)),
        missing_sites=sum(r['metrics']['missing_source_chars']>0 for r in results),
        duplicated_sites=sum(r['metrics']['duplicated_source_excess']>0 for r in results),
        outside_sites=sum(r['metrics']['outside_source_mass']>0 for r in results),
        order_violation_sites=sum(r['metrics']['source_order_violations']>0 for r in results),
        missing_occurrence_chars=sum(r['metrics']['missing_source_chars'] for r in results),
        independent_replicates=False,new_full_H_passes=0)
    require(verification['summary']==summary,'Independent aggregate');return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=json.loads(args.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6ec |65 fixed same-pair groups |900s/4GiB/128MiB | no resume or automatic extension',flush=True)
    try:
        result=execute(b,cfg);status=result['status'];b.save('summary.json',result);b.log('completed','Bounded support contrast complete; review before interpretation')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),invocation=[sys.executable,*sys.argv],
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,
            cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in args.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
