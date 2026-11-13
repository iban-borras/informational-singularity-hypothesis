"""B6ep all twelve separately coherent controls; no selection by response."""
import argparse,datetime,json,sys,time
from collections import Counter
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import all_candidate_responses as study
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda k:json.loads((ROOT/cfg[k]).read_text(encoding='utf8'))
    outer={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    require(sha(ROOT/cfg['support_package'])==outer[cfg['support_package']],'Parent support package')
    ix={e['path']:e['sha256'] for e in load('support_package')['entries']}
    for key in ('support','en_manifest','en_verification','bindings','copies','bridge','bridge_manifest','selection','windows','ae_manifest','dispatch'):
        require(sha(ROOT/cfg[key])==ix[cfg[key]],'Frozen support identity '+key)
    for key in ('eo_ledger','eo_summary','eo_manifest','eo_verification'):
        require(sha(ROOT/cfg[key])==outer[cfg[key]],'Frozen B6eo identity '+key)
    en=load('en_manifest');ev=load('en_verification');support=load('support')
    require(en['status']=='completed' and ev['status']=='passed' and ev['run_manifest_sha256']==sha(ROOT/cfg['en_manifest']),'Verified support run')
    require(en['artifacts']['support.json']['sha256']==sha(ROOT/cfg['support']),'Complete candidate bank')
    candidates=support['candidate_pairs'];origins=support['origins']
    require(len(candidates)==12 and len(origins)==117 and candidates==sorted(candidates) and len({tuple(p) for p in candidates})==12,'Fixed entire ordered bank')
    bindings=load('bindings');copies=load('copies')['23'];bridge=load('bridge');bm=load('bridge_manifest');n=bindings['22']['summary']['chars']
    require(n==90362617148 and bm['status']=='completed' and bm['artifacts']['baseline_result.json']==sha(ROOT/cfg['bridge']),'Historical bridge')
    require(bm['artifacts']['baseline_B23.bin']==bindings['23']['sha256'] and any(v['depth']==23 and v['method']=='separate-exact-word-equality' for v in bridge['verification']),'Exact word transport')
    ae=load('ae_manifest');require(sha(ROOT/cfg['ae_manifest'])=='8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65' and ae['status']=='completed','Original H evidence')
    source=ae['inputs']['hsi_agents_project/results/hsi_v2/grammar_modules/B23_census_20261019/inputs/B23.bin']['sha256']
    old=[v for p,v in bm['inputs'].items() if p.replace('\\','/').endswith('/sources/B23.bin')]
    require(len(old)==1 and old[0]['sha256']==source,'Same original source')
    require(copies['status']=='certified' and copies['predecessor_chars']==n and copies['predecessor_sha256']==bindings['22']['sha256'] and copies['source_sha256']==bindings['23']['sha256'],'Whole-copy identities')
    require([(c['start'],c['stop']) for c in copies['copies']]==[(0,n),(n+2,2*n+2)],'Whole-copy intervals')
    for key,name in [('maps','chunk_maps.jsonl'),('selection','selection.json'),('windows','windows.json'),('dispatch','dispatch_verification.json')]:
        require(ae['artifacts'][name]==sha(ROOT/cfg[key]),'Saved evidence '+name)
    selection=load('selection');chunks=selection['chunks'];windows={w['id']:w for w in load('windows')}
    require(selection['geometry']==[30000000000,500000000,10000] and len(chunks)==514 and {c['id'] for c in chunks}==set(range(514)),'Fixed H(W) geometry')
    require(load('dispatch')==dict(status='verified',inner_chunks=514,outer_blocks=12),'Verified dispatch')
    controls=[study.control(origins,p,n) for p in candidates]
    b.save('controls_before_responses.json',dict(controls=controls,case_order=candidates,domain='12 separate local W->W* swaps; each full complement fixed; H(W)',responses_used_for_selection=False))
    packs=[json.loads(line) for line in (ROOT/cfg['maps']).read_text(encoding='utf8').splitlines()]
    require(len(packs)==54 and len({p['chunk']['id'] for p in packs})==54,'Fixed map availability');bychunk={p['chunk']['id']:p for p in packs}
    em=load('eo_manifest');er=load('eo_verification');require(em['status']=='completed' and er['status']=='passed' and er['run_manifest_sha256']==sha(ROOT/cfg['eo_manifest']),'Verified B6eo regression')
    cases=[]
    for i,c in enumerate(controls):
        b.guard();answer=study.assess(c,chunks,windows,bychunk,b.guard)
        if i==0:
            require(answer['ledger']==load('eo_ledger'),'Complete first-case ledger reproduction')
            old=load('eo_summary');result=answer['result']
            for key in ('changed_input_bits','image_count','image_counts','output_hamming_distance','whole_H_output_equal','retained_output_keys'):
                require(result[key]==old[key],'First-case regression '+key)
        case=dict(case=i,control=c,**answer);b.save(f'case{i:02d}.json',case);cases.append(case)
        b.log('certify',f'{i+1}/12 frozen controls classified; missing maps remain explicit')
    status=dict(Counter(c['result']['status'] for c in cases))
    return dict(status='completed',cases=12,case_order=candidates,case_status_counts=status,
        results=[dict(case=c['case'],origin_indices=c['control']['origin_indices'],**c['result']) for c in cases],
        first_case_full_ledger_reproduced=True,separate_interventions=True,independent_samples=False,H_context='W',next_frame_claim=False,
        new_source_queries=0,new_H_P_passes=0,candidate_replacements=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Internal audit')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'] and (ROOT/row['path']).stat().st_size==row['bytes'],'Frozen '+row['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print('B6ep | all12 fixed coherent controls | 900s/4GiB/128MiB | saved maps only; no retries/replacement',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed','All12 cases recorded; separate verification next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),
            invocation=[sys.executable,*sys.argv],created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,
            charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],
            artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
