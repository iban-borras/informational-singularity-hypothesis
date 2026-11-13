"""B6em derive local-state branch equality from certified saved H cuts."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import descendant_cuts as study
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda key:json.loads((ROOT/cfg[key]).read_text(encoding='utf8'))
    parent={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    for key in ('family','scores','windows','bindings','copies','bridge','bridge_manifest','catalogue'):
        require(parent[cfg[key]]==sha(ROOT/cfg[key]),'Prior bound '+key)
    require(sha(ROOT/cfg['ad_manifest'])=='EA69BEA8F55E063C80948EEEF1A61FC935A22C4CF2284B1B655FEAED630B96A3','Immutable B6ad manifest')
    ad=load('ad_manifest');require(ad['status']=='completed','Completed B6ad')
    for key,name in [('catalogue','catalogue.json'),('global_binding','global_binding.json')]:
        require(ad['artifacts'][name]==sha(ROOT/cfg[key]),'B6ad bound '+name)
    require(ad['artifacts']['responses.jsonl']==sha(ROOT/cfg['responses']),'Saved verified responses')
    rows=[json.loads(line) for line in (ROOT/cfg['responses']).read_text(encoding='utf8').splitlines()]
    family=load('family');cat={p['id']:p for p in load('catalogue')['physical']}
    bindings=load('bindings');bridge=load('bridge');bm=load('bridge_manifest');source=load('global_binding')['source_sha256']
    require(bm['artifacts']['baseline_result.json']==sha(ROOT/cfg['bridge']),'Bridge result binding')
    require(bm['artifacts']['baseline_B23.bin']==bindings['23']['sha256'],'Bridge output source')
    old=[v for p,v in bm['inputs'].items() if p.replace('\\','/').endswith('/sources/B23.bin')]
    require(len(old)==1 and old[0]['sha256']==source,'Old/new source bridge')
    require(any(v['depth']==23 and v['method']=='separate-exact-word-equality' for v in bridge['verification']),'Verified whole-word equality')
    obs23=next(o for o in bridge['observations'] if o['depth']==23)
    obs24=next(o for o in bridge['observations'] if o['depth']==24)
    state=int(obs23['terminal_ones']==obs23['terminal_bits']);require(state==0,'Recorded fixed state')
    first=obs24['pass_curve'][0]
    require(first['had_changes'] and first['output_chars']>1,'Actual continued first H')
    words=family['words'];require(len(words)==2 and words[0]!=words[1] and study.compatible(*words) and all(len(w)==87 and w.count('1')==35 and '0' in w for w in words),'Same 87-character mask and AND0')
    sites=[]
    for i,origin in enumerate(family['closed_origins']):
        for site in origin['sites']:
            p=cat[site['catalogue_id']];actual=words[origin['observed']];replacement=words[1-origin['observed']]
            require((p['start_char'],p['stop_char'],p['actual'])==(site['start'],site['stop'],actual),'Physical source binding')
            sites.append(dict(id=p['id'],origin=i,copy=site['copy'],start=site['start'],stop=site['stop'],
                actual=actual,replacement=replacement,changed_offsets=[j for j,(x,y) in enumerate(zip(actual,replacement)) if x!=y]))
    sites.sort(key=lambda s:s['start']);require(len(sites)==4 and all(a['stop']<=z['start'] for a,z in zip(sites,sites[1:])),'Four disjoint sites')
    b.save('selection_before_derivation.json',dict(state=state,contexts=['direct','frame_0'],sites=sites,
        domain='local B23 state intervention; full complement and state bit fixed; not ancestral B22 trajectory'))
    certificates=[];n=bindings['23']['summary']['chars'];geometry=[30000000000,500000000,10000]
    for context,offset in [('direct',0),('frame_0',1)]:
        common=None
        for site in sites:
            b.guard();selected=[r for r in rows if (r['physical_id'],r['context'],r['comparison'])==(site['id'],context,'ideal')]
            require(len(selected)==1,'Unique prior certificate');row=selected[0];c=row['certificate']['coverage']
            require(row['verification']['status']=='verified' and row['verification']['outcome']=='erased-certified','Prior independent replay')
            a,z=site['start']+offset,site['stop']+offset
            require(c['core_chars']==[a,z] and c['geometry']==geometry and c['input_chars']==n+(4 if offset else 0) and c['origin']==0,'Same input/cuts')
            if common is not None:
                k=min(len(common),len(c['blocks']));require(common[:k]==c['blocks'][:k],'Common global dispatch')
            if common is None or len(common)<len(c['blocks']):common=c['blocks']
            images=study.images(c['blocks'],a,z,c['input_chars'],geometry)
            require(all(v['contains_leaf'] for v in images),'Unresolved partial image; no equality conclusion')
            certificates.append(dict(id=site['id'],context=context,core=[a,z],blocks=c['blocks'],images=images,
                changed_positions=[a+j for j in site['changed_offsets']],equal_leaf_and=0,pruned_chunk_equal=True,trimmed_chunk_equal=True))
    b.save('cut_certificates.json',certificates)
    copies=load('copies')['24'];require(copies['status']=='certified' and copies['predecessor_chars']==n and copies['predecessor_sha256']==bindings['23']['sha256'] and copies['source_sha256']==bindings['24']['sha256'],'B24 copy binding')
    require([(s['start'],s['stop']) for s in copies['copies']]==[(0,n),(n+2,2*n+2)],'Entire B24 copies')
    windows=load('windows');descendants=[]
    for copy,offset in [(1,0),(2,n+2)]:
        for site in sites:
            w=next(w for w in windows if w['depth']==23 and w['copy']==site['copy'] and w['origin']==site['origin'])
            require(0<=w['start']<site['start']<site['stop']<w['stop']<=n,'Interior scored neighborhood')
            descendants.append(dict(b24_copy=copy,b23_site=site['id'],frontier_origin=site['origin'],leaf=[site['start']+offset,site['stop']+offset],
                neighborhood=[w['start']+offset,w['stop']+offset],transport='unchanged direct copy; constructor deduction'))
    scores=load('scores');transport=[dict(assignment=s['assignment'],fraction=s['fraction'],physical_matches=4*s['matches'],physical_edges=4*s['edges']) for s in scores]
    b.save('descendants.json',dict(sites=descendants,scores=transport,original_edge_score_after_H=None,reason='Original core edges collapse; not a zero score'))
    return dict(status='certified-by-saved-evidence',state=state,sites=4,contexts=2,coverage_certificates=8,
        leaf_chunk_images=sum(len(c['images']) for c in certificates),minimum_margin=min(v['margin'] for c in certificates for v in c['images']),
        B23_changed_bits=sum(len(s['changed_offsets']) for s in sites),B24_inherited_changed_bits=2*sum(len(s['changed_offsets']) for s in sites),
        direct_H_output_equal=True,first_historical_frame_H_output_equal=True,transformed_suffix_equal=True,
        B24_inherited_leaves=8,inherited_fractions=[s['fraction'] for s in scores],H_original_edge_score=None,
        new_H_P_passes=0,new_payload_queries=0,local_state_intervention=True,ancestral_B22_counterfactual=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Internal audit')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'] and (ROOT/row['path']).stat().st_size==row['bytes'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6em | 4 sites, 2 contexts, saved cut certificates | 900s/4GiB/128MiB | no source query/retry',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed','Branch certificate saved; separate arithmetic verification next')
    except Exception as exc:
        status='stopped-unresolved' if str(exc).startswith('Unresolved partial image') else ('stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid')
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            invocation=[sys.executable,*sys.argv],created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,
            charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
            limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':main()
