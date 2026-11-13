"""B6er directed continuation of the fixed B6eq response."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import second_pass_response as study,historical_frame_responses as first
from v2.predictive_growth import reduction_profile_scales as scales,interiteration_lineages as evolution
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda k:json.loads((ROOT/cfg[k]).read_text(encoding='utf8'))
    ix={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    for k in ('prior_case','prior_schedule','prior_manifest','prior_check','bindings','bridge'):
        require(sha(ROOT/cfg[k])==ix[cfg[k]],'Parent evidence '+k)
    check=load('prior_check');require(check['status']=='passed' and check['run_manifest_sha256']==sha(ROOT/cfg['prior_manifest']),'B6eq verified')
    case=load('prior_case');require(case['case']==2 and case['result']['output_hamming_distance']==4,'Fixed survivor')
    changes=[]
    for row in case['ledger']:
        if row['mode']!='retained-copy':continue
        require(row['chunk']==0,'Global first-chunk coordinate')
        si=case['control']['sites'][row['site']];d=row['local_offset'];words=case['control']['words']
        changes.append(dict(position=row['retained_offset'],original=words[si['origin']][d],replacement=words[1-si['origin']][d]))
    require(len(changes)==4 and len({x['position'] for x in changes})==4,'Four distinct changes')
    b.save('changes_before_response.json',dict(changes=changes,upstream_control=case['control']))
    bindings=load('bindings');source=bindings['23'];require(cfg['source']==source['path'] and sha(ROOT/cfg['source'])==source['sha256'],'Source identity')
    bridge=load('bridge');obs23=next(x for x in bridge['observations'] if x['depth']==23);obs24=next(x for x in bridge['observations'] if x['depth']==24)
    require(obs23['terminal_ones']<obs23['terminal_bits'] and obs24['pass_curve'][0]['output_chars']>30000000000,'State and full outer read')
    b.log('decode','B23 only; reconstruct at most eight first-pass output chunks')
    g=scales.decode((ROOT/cfg['source']).read_bytes(),128<<20,b.guard)
    rope=evolution.Rope(max_nodes=8000000,max_seconds=750,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;w=evolution.graph_to_rope(g,rope);del g
    frame=rope.join([rope.literals['('],w,rope.text('0)1')]);plan=first.schedule(rope,frame,(30000000000,500000000,10000),guard)
    require(plan==load('prior_schedule'),'Actual F0 dispatch reconstructed')
    prefix,cert=study.prefix_certificate(rope,frame,plan['chunks'],guard=guard)
    require(cert['prefix_chars']<=30000000000,'Prefix witness inside first read')
    old_partials=[x for x in case['ledger'] if x['mode']=='retained-copy']
    require(cert['segments'][0]['pruned_chars']==old_partials[0]['pruned_chars'],'First output chunk binding')
    b.save('prefix_certificate.json',cert)
    if cert['status']!='certified':return dict(status='unresolved',distance=None,whole_second_H_equal=None,reason=cert['reason'])
    b.log('response','Exact prefix covers second first chunk; evaluate changed leaves jointly')
    result=study.response(rope,prefix,changes,guard=guard);b.save('response.json',result)
    return dict(status='completed',response_status=result['status'],distance=result['distance'],whole_second_H_equal=result['whole_second_H_equal'],
        first_distance=4,first_pass_chunks_reconstructed=len(cert['segments']),prefix_chars=cert['prefix_chars'],
        complete_H_passes=0,new_B24_source_reads=0,independent_samples=False,intervention='same B6eq case2; fixed state and complement')


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print(f'B6er | four fixed bits | max8 directed prefix chunks | 1 worker | 900s/4GiB/128MiB | {a.output}\nETA unavailable: compressed costs vary; partial files persist; no automatic retries.',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status'];b.log(status,'Certificate saved; separate checker next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));b.log(status,'Partial files preserved; inspect error before recovery');raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],
            artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
