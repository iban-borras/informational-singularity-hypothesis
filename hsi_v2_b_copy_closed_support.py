"""B6ek necessary compatibility gate over previously saved module pools."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import copy_closed_support as study
from v2.predictive_growth.historical_bridge_certificate import require, Limit


def execute(b,cfg):
    load=lambda key:json.loads((ROOT/cfg[key]).read_text(encoding='utf8'))
    package=load('source_package');ix={e['path']:e['sha256'] for e in package['entries']}
    for key in ('bridge_manifest','bridge_result','bindings','copies'):
        require(sha(ROOT/cfg[key])==ix[cfg[key]],'Frozen prior bridge '+key)
    bridge=load('bridge_manifest');result=load('bridge_result');bindings=load('bindings');copies=load('copies')['23']
    old=load('old_receipt');grammar=load('grammar_manifest')
    require(sha(ROOT/cfg['old_receipt'])==grammar['artifacts']['inputs/B23.json'],'Original source receipt')
    source=load('ej_summary')['source_sha256'];n=bindings['22']['summary']['chars']
    require(old['depth']==23 and old['state_sha256']==source and old['summary']['chars']==bindings['23']['summary']['chars'],'Bound old historical source')
    require(bridge['status']=='completed' and sha(ROOT/cfg['bridge_result'])==bridge['artifacts']['baseline_result.json'],'Completed baseline bridge')
    require(bridge['artifacts']['baseline_B23.bin']==bindings['23']['sha256'],'Bridge output identity')
    inputs=[x for path,x in bridge['inputs'].items() if path.replace('\\','/').endswith('/sources/B23.bin')]
    require(len(inputs)==1 and inputs[0]['sha256']==source,'Bridge old source input')
    require(any(x['depth']==23 and x['method']=='separate-exact-word-equality' for x in result['verification']),'Prior complete word equality')
    require(copies['status']=='certified' and copies['source_sha256']==bindings['23']['sha256'] and copies['predecessor_sha256']==bindings['22']['sha256'] and copies['predecessor_chars']==n,'Bound whole direct-copy certificate')
    require([(x['start'],x['stop']) for x in copies['copies']]==[(0,n),(n+2,2*n+2)],'Fixed complete projection')
    support=load('ej_support');cat=load('catalogue');pairs=support['equal_ones_content_pairs'];require(len(pairs)==2 and len(cat['physical'])==35,'Fixed entire pair families')
    b.save('projection_before_mapping.json',dict(frontier='retained B22',chars=n,projection=[[0,n],[n+2,2*n+2]],
        inventories='frontier and EACH direct copy, by full leaf mask/ones',prior_source_sha256=source,
        baseline_source_sha256=bindings['23']['sha256'],earlier_ancestry_unconditioned=True,transformed_tail_excluded=True,
        genealogy_scope='declared certified B6ag reconstruction; unique old-source causal history not certified'))
    outputs=[]
    for i,words in enumerate(pairs):
        b.guard();out=study.domain(cat['physical'],words,n);b.save(f'family{i}.json',out);outputs.append(out)
    return dict(status='completed',families=[dict(chars=x['chars'],ones=x['ones'],origins=len(x['closed_origins']),
        original_sites=len(x['original_sites']),outside_sites=x['outside_sites'],added_counterparts=x['added_counterparts'],
        assignment_count=x['assignment_count'],verdict=x['verdict']) for x in outputs],
        new_source_queries=0,association_scores=0,new_H_P_passes=0,projection_only=True,all_ancestor_context_inventories=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6ek | two-copy closure |two equal-ones content families |900s/4GiB/128MiB | output {args.output} | no resume; partial cases retained',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status']
        b.log('completed','Copy projection and declared inventories checked; independent review next')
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
