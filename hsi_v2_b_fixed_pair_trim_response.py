"""B6eo exact image ledger for the frozen coherent swap using saved maps."""
import argparse,datetime,json,sys,time
from collections import Counter
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import fixed_pair_trim_response as study
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda k:json.loads((ROOT/cfg[k]).read_text(encoding='utf8'))
    parent={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    for key in ('selected','en_manifest','en_verification','selection','windows','ae_manifest','dispatch'):
        require(sha(ROOT/cfg[key])==parent[cfg[key]],'Prior identity '+key)
    em=load('en_manifest');ev=load('en_verification')
    require(em['status']=='completed' and ev['status']=='passed' and ev['run_manifest_sha256']==sha(ROOT/cfg['en_manifest']),'Verified B6en run')
    require(em['artifacts']['selected_control.json']['sha256']==sha(ROOT/cfg['selected']),'Fixed selected pair')
    ae=load('ae_manifest');require(ae['status']=='completed' and sha(ROOT/cfg['ae_manifest'])=='8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65','Bound B6ae run')
    for key,name in [('maps','chunk_maps.jsonl'),('selection','selection.json'),('windows','windows.json'),('dispatch','dispatch_verification.json')]:
        require(ae['artifacts'][name]==sha(ROOT/cfg[key]),'Saved map source binding '+name)
    selected=load('selected');selection=load('selection');windows={w['id']:w for w in load('windows')};chunks=selection['chunks']
    require(selected['coherent_control_certified'] and selected['assignments']==[[0,1],[1,0]],'Coherent fixed family')
    require(selected['origins']==[[499989939,499990026],[84248256771,84248256858]],'Fixed origins')
    words=selected['words'];require(len(words)==2 and words[0]!=words[1] and all(len(w)==87 and w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and w.count('1')==35 and '0' in w for w in words),'Fixed same-mask AND0 pair')
    differences=[i for i,(x,y) in enumerate(zip(*words)) if x!=y];require(differences==selected['changed_offsets']==[65,67],'All fixed differences')
    require(selection['geometry']==[30000000000,500000000,10000] and len(chunks)==514 and {c['id'] for c in chunks}==set(range(514)),'All fixed H(W) chunks')
    require(load('dispatch')==dict(status='verified',outer_blocks=12,inner_chunks=514),'Saved dispatch verification')
    sites=selected['sites'];require(len(sites)==4 and {(s['origin'],s['copy']) for s in sites}=={(i,c) for i in (0,1) for c in (1,2)},'Four coherent images')
    for s in sites:
        offset=0 if s['copy']==1 else 90362617150;a,z=selected['origins'][s['origin']]
        require((s['start'],s['stop'],s['word'])==(a+offset,z+offset,words[s['origin']]),'Counterpart/word binding')
    ordered=sorted(sites,key=lambda s:s['start']);require(all(a['stop']<=z['start'] for a,z in zip(ordered,ordered[1:])),'Disjoint sites')
    b.save('selection_before_response.json',dict(sites=sites,differences=differences,geometry=selection['geometry'],chunks=514,
        domain='local B23 W->W*; entire complement fixed; same H(W), not next frame',pair_replacement=False))
    packs=[json.loads(line) for line in (ROOT/cfg['maps']).read_text(encoding='utf8').splitlines()]
    require(len(packs)==54 and len({p['chunk']['id'] for p in packs})==54,'Fixed saved map domain')
    bychunk={p['chunk']['id']:p for p in packs};ledger=[];points=[]
    for si,s in enumerate(sites):
        for d in differences:
            b.guard();position=s['start']+d;points.append(position);members=study.memberships(position,chunks)
            require(bool(members),'Every changed input covered')
            for c in members:
                row=dict(site=si,origin=s['origin'],copy=s['copy'],input_position=position,local_offset=d,chunk=c,
                    original=words[s['origin']][d],replacement=words[1-s['origin']][d])
                if study.complete_leaf(s['start'],s['stop'],c):
                    row.update(mode='collapsed-same-and',leaf_and=0,post_prune_offset=None,drop=None,retained_offset=None,evidence=None)
                else:
                    pack=bychunk.get(c['id']);matches=[]
                    if pack:
                        require(pack['chunk']==c,'Same chunk geometry')
                        for g in pack['groups']:
                            a,z=g['input_chars']
                            if a<=position<z:
                                require(g['chunk']==c['id'] and g['kind']=='partial-leaf-copy','Copied partial leaf only')
                                w=windows[g['window']];checks=[v for v in pack['verification'] if v['window']==w['id']]
                                require(max(c['start'],w['start'])<=a<z<=min(c['stop'],w['stop']),'Map span inside chunk/window')
                                require(len(checks)==1 and checks[0]['status']=='verified' and checks[0]['groups']==sum(x['window']==w['id'] for x in pack['groups']),'Original map verification')
                                require(w['start']<=position<w['stop'] and w['text'][position-w['start']]==row['original'],'Cached literal/source value')
                                mapped=study.copied_image(position,g,pack['pruned_chars'],c['ordinal'],10000)
                                require(mapped['drop']==pack['drop'],'Pack/group trim agreement')
                                matches.append((mapped,dict(window=w['id'],group=g,pruned_chars=pack['pruned_chars'])))
                    if not matches:
                        b.save('partial_ledger.json',ledger);raise LookupError(f'No saved partial-image map for chunk {c["id"]}, input {position}')
                    require(all(m[0]==matches[0][0] for m in matches),'Consistent duplicate map representations')
                    row.update(matches[0][0],leaf_and=None,evidence=[m[1] for m in matches])
                ledger.append(row)
    require(len(points)==len(set(points))==8,'Eight distinct changed inputs')
    require(len(ledger)==len({(r['chunk']['id'],r['input_position']) for r in ledger}),'Unique image keys')
    retained=[(r['chunk']['id'],r['retained_offset']) for r in ledger if r['mode']=='retained-copy']
    require(len(retained)==len(set(retained)),'No collisions of retained differing outputs')
    b.save('image_ledger.json',ledger)
    counts=dict(Counter(r['mode'] for r in ledger));per_site=[dict(site=i,origin=s['origin'],copy=s['copy'],start=s['start'],counts=dict(Counter(r['mode'] for r in ledger if r['site']==i))) for i,s in enumerate(sites)]
    b.save('per_site.json',per_site)
    return dict(status='certified-from-saved-maps',sites=4,changed_input_bits=8,input_difference_offsets=differences,image_count=len(ledger),image_counts=counts,
        output_hamming_distance=len(retained),whole_H_output_equal=not retained,retained_output_keys=[list(k) for k in retained],
        incomplete_images=0,coherent_four_site_swap=True,local_complement_fixed=True,H_context='W',next_frame_claim=False,
        new_source_queries=0,new_H_P_passes=0,original_flank_score_recomputed=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Internal audit')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'] and (ROOT/row['path']).stat().st_size==row['bytes'],'Frozen '+row['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print('B6eo | fixed four-site swap, all changed-bit images | 900s/4GiB/128MiB | saved maps only; no retry',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed','Exact image ledger saved; independent verification next')
    except Exception as exc:
        status='stopped-unresolved' if isinstance(exc,LookupError) else ('stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid');b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),
            invocation=[sys.executable,*sys.argv],created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,
            charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],
            artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
