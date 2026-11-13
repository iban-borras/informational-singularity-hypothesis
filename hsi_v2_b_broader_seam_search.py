"""B6ex fixed fifteen joins; invariant-zero first, then exact joint feasibility."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import broader_seam_search as study,historical_frame_responses as first
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.historical_bridge_certificate import require


def execute(b,cfg):
    load=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
    for source in cfg['sources']:
        folder=Path(source['run']);m=load(folder/'manifest.json');ix={e['path']:e for e in load(source['package'])['entries']}
        require(m['status']=='completed','Prior complete')
        for name in ['manifest.json',*source['files']]:
            path=(folder/name).as_posix();require(sha(ROOT/path)==ix[path]['sha256'],'Prior package')
            if name!='manifest.json':require(sha(ROOT/path)==m['artifacts'][name]['sha256'],'Prior manifest')
        rec=load(source['receipt']);require(sha(ROOT/source['receipt'])==ix[source['receipt']]['sha256'] and rec['status']=='passed' and rec['run_manifest_sha256']==sha(ROOT/folder/'manifest.json'),'Prior check')
    prior_ix={e['path']:e for e in load(cfg['sources'][1]['package'])['entries']}
    for key in ('bindings','bridge','source'):require(sha(ROOT/cfg[key])==prior_ix[cfg[key]]['sha256'],'Historical package '+key)
    source=load(cfg['bindings'])['23'];require(source['path']==cfg['source'] and sha(ROOT/cfg['source'])==source['sha256'],'Source identity')
    observations=load(cfg['bridge'])['observations'];o23=next(o for o in observations if o['depth']==23);o24=next(o for o in observations if o['depth']==24)
    require(o23['terminal_ones']<o23['terminal_bits'] and o24['pass_curve'][0]['output_chars']>30000000000,'State0 and H1 length')
    b.log('decode','Certified B23; reconstruct exactly16 H1chunks, no fullH; ETA depends on compressed reuse')
    g=scales.decode((ROOT/cfg['source']).read_bytes(),128<<20,b.guard)
    rope=evolution.Rope(max_nodes=8000000,max_seconds=750,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;w=evolution.graph_to_rope(g,rope);del g
    frame=rope.join([rope.literals['('],w,rope.text('0)1')]);plan=first.schedule(rope,frame,(30000000000,500000000,10000),guard)
    require(plan==load(cfg['prior_schedule']),'Actual F0 dispatch')
    root,cert=study.prefix(rope,frame,plan,guard);prior=load(cfg['prior_prefix']);require(cert['segments'][:3]==prior['segments'],'Saved first3 prefix reproduced')
    b.save('selection_before_response.json',dict(chunk_ids=list(range(16)),seams=[s['output'][0] for s in cert['segments'][1:]],excluded_targets=study.OLD,prefix_certificate=cert))
    b.log('screen','15 fixedjoins; certify H2coverage and reject complete invariantAND0 first')
    contexts=study.candidates(rope,frame,root,cert,plan,guard);b.save('screen_before_pool.json',contexts)
    pool=study.extend_pool(rope,frame,load(cfg['support']),contexts,guard);b.save('pool_before_assignments.json',pool)
    b.log('constraints',f'{len(pool)} origins/{2*len(pool)} linked sites; capacity and exact joint compatibility for surviving contexts')
    study.evaluate(rope,frame,cert,plan,pool,contexts,guard)
    b.save('report.json',dict(prefix_certificate=cert,contexts=contexts,pool_origins=len(pool),source=source,geometry=plan['geometry']))
    return dict(status='completed',selected_seams=len(contexts),statuses=dict(Counter(c['status'] for c in contexts)),added_origins=sum(o['added'] for o in pool),pool_origins=len(pool),
        contexts_with_requirements=sum(bool(c.get('requirements')) for c in contexts),joint_searches=sum('joint' in c for c in contexts),physical_activations=sum('physical_witness' in c for c in contexts),new_complete_H_passes=0,source_depth=23,full_source_census=False,target_response_only=True,probability_measure=None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Whole-stage cutoff');native()
    b.guard=guard;status='stopped-invalid'
    print('B6ex |16chunks/15fixedjoins |max149origins |900s/4GiB/128MiB whole-stage |1worker |noautomaticretry; partials retained',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed',f'Fixed-cohort result saved in {a.output}; independent Graph check next')
    except Exception as exc:
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
