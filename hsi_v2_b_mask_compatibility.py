"""B6eh necessary compatibility gate over previously saved module pools."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import mask_compatibility as study
from v2.predictive_growth.historical_bridge_certificate import require, Limit


def execute(b,cfg):
    b.save('criteria_before_reading.json',dict(pools=['old','new','union'],full_mask=True,
        duplicates_are_not_mobility=True,historical_queries=0,score_queries=0,
        exposure='Previously exposed catalogs; different lengths anticipated from B6dx'))
    package=ROOT/cfg['source_package']
    require(sha(package)==cfg['source_package_sha256'],'Frozen B6cg package')
    index=json.loads(package.read_text(encoding='utf8'))
    entries={r['path']:r for r in index['entries']}
    all_words=[];results={}
    for name,relative in cfg['catalogs'].items():
        b.guard();b.log('classify',f'{name} saved catalog; full masks; ETA unavailable until bounded JSON read')
        path=ROOT/relative;entry=entries[relative]
        require(path.stat().st_size==entry['bytes'] and path.stat().st_size<=32<<20,'Bounded bound source')
        require(sha(path)==entry['sha256'],'Prior catalog identity')
        words=json.loads(path.read_text(encoding='utf8'))['catalog']['words']
        result=study.classify(words,b.guard);result['source']=relative
        result['source_sha256']=entry['sha256'];b.save(name+'.json',result)
        results[name]={k:v for k,v in result.items() if k!='classes'};all_words.extend(words)
    require(len(set(all_words))<=2048,'Union type ceiling')
    union=study.classify(sorted(set(all_words)),b.guard);b.save('union.json',union)
    results['union']={k:v for k,v in union.items() if k!='classes'}
    return dict(status='completed',pools=results,score_queries=0,H_P_passes=0,
        historical_domain_certified=False,union_is_enlarged_pool_only=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6eh | saved historical module masks |2banks and union |900s/4GiB/128MiB | output {args.output} | no resume; partial cases retained',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status']
        b.log('completed','Mask classes saved; independent result review next; no historical score')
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
