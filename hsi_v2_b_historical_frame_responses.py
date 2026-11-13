"""B6eq same controls in the actual historical initial frame."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import historical_frame_responses as study
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda key:json.loads((ROOT/cfg[key]).read_text(encoding='utf8'))
    parent=load('parent_package');ix={e['path']:e for e in parent['entries']}
    for key in ('controls','bindings','bridge','prior_summary'):
        require(sha(ROOT/cfg[key])==ix[cfg[key]]['sha256'],'Parent binding '+key)
    controls=load('controls');require(len(controls['controls'])==12 and controls['responses_used_for_selection'] is False,'Fixed twelve controls')
    bindings=load('bindings');source=bindings['23'];require(cfg['source']==source['path'] and sha(ROOT/cfg['source'])==source['sha256'],'Exact retained B23')
    bridge=load('bridge');obs=next(v for v in bridge['observations'] if v['depth']==23)
    state=int(obs['terminal_bits']==obs['terminal_ones']);require(state==0,'Historical state0')
    b.save('controls_before_responses.json',controls)
    b.log('decode','Certified compressed B23; directed certificates only')
    g=scales.decode((ROOT/cfg['source']).read_bytes(),128<<20,b.guard)
    require(g.summaries[g.root].chars==source['summary']['chars'],'Source size')
    rope=evolution.Rope(max_nodes=8000000,max_seconds=750,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;w=evolution.graph_to_rope(g,rope);del g
    frame=rope.join([rope.literals['('],w,rope.text('0)1')]);plan=study.schedule(rope,frame,(30000000000,500000000,10000),guard)
    b.save('frame_binding.json',dict(source=source,state=state,terminal_bits=obs['terminal_bits'],terminal_ones=obs['terminal_ones'],frame='(W0)1',site_shift=1,frame_chars=rope.nodes[frame].chars))
    b.save('schedule.json',plan);cache={};cases=[]
    old=load('prior_summary')
    for i,control in enumerate(controls['controls']):
        answer=study.assess(rope,frame,control,plan,cache,guard);row=dict(case=i,control=control,**answer)
        b.save(f'case{i:02d}.json',row);cases.append(dict(case=i,old_H_W_distance=old['results'][i]['output_hamming_distance'],**answer['result']))
        b.log('certify',f'{i+1}/12 fixed controls completed; directed partial-chunk cache {len(cache)}')
    return dict(status='completed',cases=12,results=cases,case_status_counts=dict(Counter(c['status'] for c in cases)),
        partial_chunks=len(cache),outer_blocks=len(plan['blocks']),inner_chunks=len(plan['chunks']),H_context='(W0)1',
        separate_interventions=True,independent_samples=False,new_complete_H_passes=0,whole_B24_claim=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen input '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print(f'B6eq | B23 actual initial frame | 12 fixed controls | 1 worker | 900s/4GiB/128MiB | output {a.output}\nETA unavailable: compressed costs vary; partial case files persist on stop; no automatic resume/retry.',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status='completed'
        b.log('completed',f'12/12 cases saved in {a.output}; separate checker next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));b.log(status,'Partial files preserved; inspect error.json before any recovery');raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],
            artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
