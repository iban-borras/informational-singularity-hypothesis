"""B6en finite historical donor support with mandatory copy closure."""
import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import cut_control_support as study
from v2.predictive_growth.historical_bridge_certificate import require,Limit


def execute(b,cfg):
    load=lambda k:json.loads((ROOT/cfg[k]).read_text(encoding='utf8'))
    ix={e['path']:e['sha256'] for e in load('parent_package')['entries']}
    for key in ('bindings','copies','bridge','bridge_manifest','catalogue','global_binding','ad_manifest'):
        require(ix[cfg[key]]==sha(ROOT/cfg[key]),'Prior identity '+key)
    ae=load('ae_manifest');require(sha(ROOT/cfg['ae_manifest'])=='8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65' and ae['status']=='completed','Bound B6ae')
    for key,name in [('windows','windows.json'),('selection','selection.json'),('dispatch','dispatch_verification.json')]:
        require(ae['artifacts'][name]==sha(ROOT/cfg[key]),'Bound B6ae '+name)
    ad=load('ad_manifest');require(ad['artifacts']['catalogue.json']==sha(ROOT/cfg['catalogue']) and ad['artifacts']['global_binding.json']==sha(ROOT/cfg['global_binding']),'Bound B6ad support')
    source=load('global_binding')['source_sha256'];require(ae['inputs']['hsi_agents_project/results/hsi_v2/grammar_modules/B23_census_20261019/inputs/B23.bin']['sha256']==source,'Same old B23')
    bm=load('bridge_manifest');bridge=load('bridge');bindings=load('bindings');copies=load('copies')['23'];n=bindings['22']['summary']['chars']
    require(bm['status']=='completed' and n==90362617148,'Fixed completed historical construction')
    require(bm['artifacts']['baseline_result.json']==sha(ROOT/cfg['bridge']) and bm['artifacts']['baseline_B23.bin']==bindings['23']['sha256'],'Bridge binding')
    old=[v for p,v in bm['inputs'].items() if p.replace('\\','/').endswith('/sources/B23.bin')]
    require(len(old)==1 and old[0]['sha256']==source and any(v['depth']==23 and v['method']=='separate-exact-word-equality' for v in bridge['verification']),'Exact whole-word bridge')
    require(copies['status']=='certified' and copies['source_sha256']==bindings['23']['sha256'] and copies['predecessor_sha256']==bindings['22']['sha256'] and copies['predecessor_chars']==n,'Whole copy identities')
    require([(c['start'],c['stop']) for c in copies['copies']]==[(0,n),(n+2,2*n+2)],'Whole copy intervals')
    windows=load('windows');selection=load('selection');chunks=selection['chunks'];cat=load('catalogue')['physical']
    require(len(windows)==43 and len(chunks)==514 and len(cat)==35 and load('dispatch')==dict(inner_chunks=514,outer_blocks=12,status='verified'),'Fixed entire bank')
    b.save('selection_before_enumeration.json',dict(windows=43,catalogue_sites=35,chunk_ids=[c['id'] for c in chunks],projection=[[0,n],[n+2,2*n+2]],selection='first lexicographic pair; no H response selection'))
    physical={};boundary=[];window_occurrences=0
    def add(row,label,from_window=False):
        a,z,w=row['start'],row['stop'],row['word'];require(3<=len(w)<=512 and z-a==len(w) and w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01'),'Bound full primitive leaf')
        key=a,z
        if key not in physical:physical[key]=dict(row,labels=[],partial_images=[])
        require(physical[key]['word']==w,'Duplicate source consensus')
        physical[key]['labels'].append(label)
        if from_window:physical[key]['partial_images']=study.partials(a,z,chunks)
    for w in windows:
        b.guard();require(len(w['text'])==512==w['stop']-w['start'] and hashlib.sha256(w['text'].encode()).hexdigest().upper()==w['sha256'],'Certified window literal')
        require({k:w[k] for k in selection['windows'][0]}==next(x for x in selection['windows'] if x['id']==w['id']),'Fixed window identity')
        boundary.append(dict(window=w['id'],starts_in_bits=w['text'][0] in '01',ends_in_bits=w['text'][-1] in '01'))
        found=study.leaves(w['text'],w['start']);window_occurrences+=len(found)
        for row in found:add(row,w['id'],True)
    for p in cat:add(dict(start=p['start_char'],stop=p['stop_char'],word=p['actual']),p['id'])
    physical=[physical[k] for k in sorted(physical)];origins,outside=study.origins(physical,n)
    candidates,attempts=study.pairs(origins,b.guard)
    b.save('support.json',dict(physical=physical,origins=origins,outside_projection=outside,boundary_censoring=boundary,candidate_pairs=candidates,pair_attempts=attempts))
    selected=None
    if candidates:
        pair=candidates[0];chosen=[origins[i] for i in pair];sites=[];added=0
        lookup={(p['start'],p['stop']):p for p in physical}
        for i,o in enumerate(chosen):
            a,z=o['origin']
            for copy,offset in [(1,0),(2,n+2)]:
                prior=lookup.get((a+offset,z+offset));added+=prior is None
                if prior:require(prior['word']==o['word'],'Counterpart agrees')
                sites.append(dict(origin=i,copy=copy,start=a+offset,stop=z+offset,word=o['word'],previously_in_bank=prior is not None,
                    certificate='certified full-copy transport through exact word bridge'))
        require(len({(s['start'],s['stop']) for s in sites})==4,'Four distinct images')
        selected=dict(origin_indices=pair,origins=[o['origin'] for o in chosen],words=[o['word'] for o in chosen],sites=sites,added_counterparts=added,
            assignments=[[0,1],[1,0]],inventory_per_frontier_and_each_copy={'0':1,'1':1},target_origins=[i for i,o in enumerate(chosen) if o['target']],
            changed_offsets=[j for j,(x,y) in enumerate(zip(chosen[0]['word'],chosen[1]['word'])) if x!=y],coherent_control_certified=True,H_survival_tested=False)
    b.save('selected_control.json',selected)
    return dict(status='completed',windows=43,window_leaf_occurrences=window_occurrences,catalogue_sites=35,physical_bank_leaves=len(physical),
        target_physical_leaves=sum(bool(p['partial_images']) for p in physical),eligible_origins=len(origins),target_origins=sum(o['target'] for o in origins),
        outside_projection=len(outside),candidate_pairs=len(candidates),pair_attempts=attempts,selected_control_certified=selected is not None,
        added_counterparts=selected['added_counterparts'] if selected else 0,verdict='coherent-control-supported' if selected else 'no-compatible-pair-in-fixed-bank',
        new_source_queries=0,new_H_P_passes=0,H_survival_tested=False,full_source_census=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Internal audit')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'] and (ROOT/row['path']).stat().st_size==row['bytes'],'Frozen '+row['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);status='stopped-invalid'
    print('B6en | 43 fixed windows + 35 actual leaves | 900s/4GiB/128MiB | no source query/retry',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed','Finite support recorded; separate verification next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) or 'cap' in str(exc).lower() else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),
            invocation=[sys.executable,*sys.argv],created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-b.start,
            charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
