"""B6ex fixed fifteen joins; invariant-zero first, then exact joint feasibility."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import bit_run_controls as study,historical_frame_responses as first
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.historical_bridge_certificate import require


def execute(b,cfg):
    load=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
    priorcfg=load(cfg['prior_validation'])
    for e in priorcfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'],'Prior frozen identity')
    ix={e['path']:e for e in load(cfg['parent_package'])['entries']}
    for key in ('prior_pool','prior_report','prior_manifest','prior_receipt','source'):
        require(sha(ROOT/cfg[key])==ix[cfg[key]]['sha256'],'Prior package '+key)
    receipt=load(cfg['prior_receipt']);require(receipt['status']=='passed' and receipt['run_manifest_sha256']==sha(ROOT/cfg['prior_manifest']),'Prior validation')
    wix={e['path']:e for e in load(cfg['window_package'])['entries']}
    for k in ('windows','window_manifest'):require(sha(ROOT/cfg[k])==wix[cfg[k]]['sha256'],'Window historical package')
    windows=load(cfg['windows']);wm=load(cfg['window_manifest']);require(sha(ROOT/cfg['windows'])==wm['artifacts']['windows.json'],'Saved windows')
    for w in windows:
        import hashlib
        require(hashlib.sha256(w['text'].encode()).hexdigest().upper()==w['sha256'],'Window text hash')
    source=load(cfg['bindings'])['23'];require(source['path']==cfg['source'] and sha(ROOT/cfg['source'])==source['sha256'],'Source binding')
    prior=load(cfg['prior_report'])
    b.log('decode','B23 directed source runs;43 fixed windows;2 targets; no new H pass')
    g=scales.decode((ROOT/cfg['source']).read_bytes(),128<<20,b.guard)
    rope=evolution.Rope(max_nodes=8000000,max_seconds=750,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;w=evolution.graph_to_rope(g,rope);del g
    frame=rope.join([rope.literals['('],w,rope.text('0)1')])
    units,support=study.collect(rope,frame,load(cfg['prior_pool']),windows,prior,guard)
    b.save('run_support.json',support);require(not support['unsupported'],'Copy context mismatch; stop without truncated family')
    fam=study.family(units);b.save('units_before_assignments.json',units);b.save('family.json',fam)
    b.log('mobility',f"{len(units)} origins/{2*len(units)} linked sites; exact inventories and capacity")
    contexts=[c for c in prior['contexts'] if c.get('leaf') in study.TARGETS]
    assignment=[o['word'] for o in units];pair=fam['canonical_pair']
    if pair:
        i,j=pair;assignment[i],assignment[j]=assignment[j],assignment[i]
        witness=study.physical(rope,frame,units,assignment,contexts);witness['assignment']=assignment;witness['pair']=pair
    else:witness=dict(status='no-new-nonprimitive-mobility')
    b.save('witness.json',witness)
    feasibility=study.assess(rope,frame,units,prior,guard);b.save('feasibility.json',feasibility)
    return dict(status='completed',origins=len(units),kinds=dict(Counter(o['kind'] for o in units)),nonprimitive_mobility=fam['nonprimitive_mobility'],total_assignments=fam['total_assignments'],nonprimitive_assignments=fam['nonprimitive_assignments'],target_statuses=[r['status'] for r in feasibility],new_complete_H_passes=0,full_source_census=False,probability_measure=None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Whole-stage cutoff');native()
    b.guard=guard;status='stopped-invalid'
    print('B6ey |43windows/2targets |max1024origins |900s/4GiB/128MiB whole-stage |1worker |noautomaticretry; partials retained',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed',f'Fixed-cohort result saved in {a.output}; independent Graph check next')
    except Exception as exc:
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
