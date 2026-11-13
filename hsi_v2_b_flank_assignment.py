"""B6el fixed observable on the complete B6ek two-state family."""
import argparse,datetime,json,sys,time,gc
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth.flank_assignment import score,copies_match
from v2.predictive_growth.mask_support_windows_result_check import LiteralDAG
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda key:json.loads((ROOT/cfg[key]).read_text(encoding='utf8'))
    ix={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    for key in ('family','projection','bindings'):
        require(sha(ROOT/cfg[key])==ix[cfg[key]],'Prior package '+key)
    family=load('family');projection=load('projection');bindings=load('bindings');n=projection['chars']
    require(n==bindings['22']['summary']['chars'] and projection['projection']==[[0,n],[n+2,2*n+2]],'Declared whole-copy projection')
    require(family['assignments']==[[0,1],[1,0]] and family['observed'] in family['assignments'],'Complete two-state domain')
    require(len(family['closed_origins'])==2 and family['chars']==87 and family['ones']==35,'Fixed family')
    words=family['words'];require(len(set(words))==2 and all(len(w)==87 and w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and w.count('1')==35 for w in words),'Fixed mask/composition')
    plan=[]
    for i,origin in enumerate(family['closed_origins']):
        a,z=origin['origin'];require(z-a==87 and 85<=a<z<=n-85,'Interior origin')
        require(origin['observed']==family['observed'][i],'Observed origin consistency')
        require([(s['start'],s['stop']) for s in origin['sites']]==[(a,z),(a+n+2,z+n+2)],'Both mandatory images')
        plan.append(dict(origin=i,start=a-85,stop=z+85,leaf_start=a,leaf_stop=z))
    require(plan[0]['stop']<=plan[1]['start'],'Disjoint whole neighborhoods and substitutions')
    b.save('selection_before_payload.json',dict(width=85,plan=plan,conditioning='all external flank symbols fixed',primary='pooled character-aligned bit equality',copy_edges='deduplicated to frontier origin/side/j'))
    windows=[]
    for depth in (22,23):
        source=bindings[str(depth)];p=ROOT/source['path'];b.guard()
        require(sha(p)==source['sha256'] and p.stat().st_size==source['bytes'],'Bound compact payload')
        dag=LiteralDAG(p.read_bytes(),b.guard)
        require(dag.summary=={k:source['summary'][k] for k in dag.summary},'Complete source counts')
        for copy,offset in ([(0,0)] if depth==22 else [(1,0),(2,n+2)]):
            for item in plan:
                a,z=item['start']+offset,item['stop']+offset
                require(offset<=a<z<=offset+n,'Neighborhood inside mapped source')
                text=dag.text(a,z,b.guard);i=item['origin']
                require(text[85:172]==words[family['observed'][i]],'Observed leaf membership')
                windows.append(dict(depth=depth,copy=copy,origin=i,start=a,stop=z,text=text))
        b.log('source',f'B{depth} certified; {len(windows)}/6 neighborhoods');del dag;gc.collect()
    base=[w['text'] for w in windows if w['depth']==22]
    require(copies_match(base,windows),'All copied flanks equal frontier')
    b.save('windows.json',windows)
    scores=[score(words,a,base) for a in family['assignments']]
    require(scores[0]['edges']==scores[1]['edges'],'Common structural support')
    b.save('scores.json',scores)
    return dict(status='completed',assignments=2,origins=2,source_neighborhoods=6,queried_characters=1542,
        observed=family['observed'],primary_sensitive=scores[0]['fraction']!=scores[1]['fraction'],
        fractions=[s['fraction'] for s in scores],new_H_P_passes=0,projection_only=True,
        fixed_external_flanks=True,statistical_inference=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Internal audit approval')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'] and (ROOT/row['path']).stat().st_size==row['bytes'],'Frozen input '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6el | 6 fixed neighborhoods, 2 assignments | 900s/4GiB/128MiB | no resume/retry',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed','Exact fixed observable saved; separate verification next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,
            charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],main_cutoff=cfg['main_cutoff'],checkpoint=cfg['checkpoint'],
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':main()
