"""B6ei broader fixed-window mask support in retained B22/B23/B24 sources."""
import gc
from collections import Counter
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth.historical_bridge_certificate import model_text
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import mask_support_windows as study
from v2.predictive_growth.historical_bridge_certificate import require, Limit


def execute(b,cfg):
    bindings=json.loads((ROOT/cfg['bindings']).read_text(encoding='utf8'))
    copy22=json.loads((ROOT/cfg['copy22']).read_text(encoding='utf8'))
    copies=json.loads((ROOT/cfg['copies']).read_text(encoding='utf8'))
    package=json.loads((ROOT/cfg['source_package']).read_text(encoding='utf8'))
    ix={r['path']:r for r in package['entries']}
    plans=[]
    for depth in (22,23,24):
        src=bindings[str(depth)]
        require(src['sha256']==ix[src['path']]['sha256'] and src['bytes']==ix[src['path']]['bytes'],'Frozen source identity')
        plans.extend(study.plan(depth,src['summary']['chars'],src['sha256']))
    b.save('selection_before_payload.json',dict(namespace='B6ei-v1',windows=plans,
        width=study.WIDTH,strata=study.STRATA,rank_min=2,min_descendant_bits=8,max_group_chars=1024,
        exposed_retained_sources=True,no_replacements=True,source_bindings=bindings))
    windows=[];stored=0;occurrences=0;source_costs=[]
    for depth in (22,23,24):
        src=bindings[str(depth)];path=ROOT/src['path'];b.guard()
        require(path.stat().st_size==src['bytes'] and src['bytes']<=128<<20 and sha(path)==src['sha256'],'Bound retained source')
        b.log('decode',f'B{depth} retained graph; {src["bytes"]} bytes; ETA unavailable: graph operation costs vary')
        phase=time.monotonic();raw=path.read_bytes();g=scales.decode(raw,128<<20,b.guard)
        require(g.summaries[g.root].chars==src['summary']['chars'],'Bound source character length')
        n=copy22['predecessor_chars'] if depth==22 else copies[str(depth)]['predecessor_chars']
        if depth>22:
            require(copies[str(depth)]['source_sha256']==src['sha256'] and copies[str(depth)]['predecessor_sha256']==bindings[str(depth-1)]['sha256'],'Copy identity links')
        local=[r for r in plans if r['depth']==depth];query_start=time.monotonic()
        for i,p in enumerate(local,1):
            b.guard();word=model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=study.WIDTH)
            require(len(word)==study.WIDTH,'Fixed window width')
            result=study.scan(word,b.guard)
            for group in result['groups']:
                group['copy_location']=study.region(p['start']+group['start'],p['start']+group['stop'],n)
            stored+=sum(len(r['word']) for r in result['groups']);occurrences+=len(result['groups'])
            require(stored<=32<<20 and occurrences<=200000,'Whole selected-group storage cap')
            window=dict(**p,text=word,scan=result,predecessor_chars=n)
            b.save(f'B{depth}_window{p["stratum"]:02d}.json',window);windows.append(window)
            elapsed=time.monotonic()-query_start
            b.log('windows',f'B{depth} {i}/16 windows; {i*study.WIDTH} chars; {i/max(elapsed,0.001):.1f} windows/s; phase ETA {(16-i)*elapsed/i:.1f}s')
        source_costs.append(dict(depth=depth,elapsed_seconds=time.monotonic()-phase,graph_nodes=len(g.nodes)))
        del g,raw;gc.collect();b.guard()
    b.log('classify','All48 fixed windows saved; complete masks and equal-ones subgroup support')
    result=study.summarize(windows)
    require(len(result['types'])<=16384 and sum(len(r['word']) for r in result['types'])<=16<<20,'Unique type cap')
    b.save('support.json',result);b.save('source_costs.json',source_costs)
    coverage={str(d):dict(Counter({k:sum(w['scan']['coverage'].get(k,0) for w in windows if w['depth']==d) for k in {k for w in windows if w['depth']==d for k in w['scan']['coverage']}})) for d in (22,23,24)}
    return dict(status='completed',windows=len(windows),literal_chars=sum(len(w['text']) for w in windows),
        admitted_occurrences=occurrences,stored_group_chars=stored,distinct_types=len(result['types']),
        mask_classes=len(result['classes']),nontrivial_classes=result['nontrivial_classes'],
        equal_ones_nontrivial_classes=result['equal_ones_nontrivial_classes'],by_depth=result['by_depth'],
        coverage=coverage,duplicate_coordinates=result['duplicate_coordinates'],new_H_P_passes=0,
        association_scores=0,historical_cohort_certified=False,full_census=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6ei | broader mask support |B22/B23/B24;48fixed16KiB windows |900s/4GiB/128MiB | output {args.output} | no resume; partial cases retained',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status']
        b.log('completed','Selected support saved; independent source/literal review next; no historical score')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
            rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':main()
