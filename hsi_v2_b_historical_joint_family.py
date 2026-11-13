"""B6eu saved-certificate joint-family feasibility; no source decoder invoked."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import historical_joint_family as study
from v2.predictive_growth.historical_bridge_certificate import require


def execute(b,cfg):
    def load(path):return json.loads((ROOT/path).read_text(encoding='utf8'))
    first=Path(cfg['prior_run']);second=Path(cfg['second_run'])
    def bound(folder,package,receipt,names):
        ix={e['path']:e for e in load(package)['entries']};manifest=load(str(folder/'manifest.json'))
        require(manifest['status']=='completed','Prior completed')
        for name in ['manifest.json',*names]:
            path=(folder/name).as_posix();require(sha(ROOT/path)==ix[path]['sha256'],'Prior package '+path)
            if name!='manifest.json':require(sha(ROOT/path)==manifest['artifacts'][name]['sha256'],'Prior manifest '+name)
        require(sha(ROOT/receipt)==ix[receipt]['sha256'],'Prior checker receipt')
        rec=load(receipt);require(rec['status']=='passed' and rec['run_manifest_sha256']==sha(ROOT/folder/'manifest.json'),'Prior checked manifest')
    names=['controls_before_responses.json','schedule.json','frame_binding.json']+[f'case{i:02d}.json' for i in range(12)]
    bound(first,cfg['first_package'],cfg['first_receipt'],names)
    bound(second,cfg['second_package'],cfg['second_receipt'],['prefix_certificate.json','response.json','changes_before_response.json'])
    frame=load(str(first/'frame_binding.json'));plan=load(str(first/'schedule.json'))
    require(frame['state']==0 and frame['frame']=='(W0)1' and frame['site_shift']==1,'Actual frame fixed')
    require(plan['geometry']==[30000000000,500000000,10000] and plan['input_chars']==frame['frame_chars'],'Same plan')
    pack=load(str(first/'controls_before_responses.json'));controls=pack['controls'];require(len(controls)==12 and pack['responses_used_for_selection'] is False,'All fixed controls')
    cases=[load(str(first/f'case{i:02d}.json')) for i in range(12)]
    require(all(c['case']==i and c['control']==controls[i] for i,c in enumerate(cases)),'Case binding')
    fam=study.family(controls);b.save('family_before_enumeration.json',fam)
    dep=study.dependency_map(fam,plan,cases,b.guard);b.save('dependencies_before_enumeration.json',dep)
    b.log('map',f'{len(fam["origins"])} origins; {fam["assignment_count"]} assignments; {len(dep["rows"])} image memberships; map complete={dep["complete"]}')
    ans=study.enumerate_family(fam,dep,b.guard);b.save('assignments.json',ans)
    prefix=load(str(second/'prefix_certificate.json'));response=load(str(second/'response.json'))
    require(prefix['status']=='certified' and response['status']=='erasure-certified' and response['covering_chunks']==[0],'Saved second frame coverage')
    sec=study.second_pass(fam,dep,prefix,response);b.save('second_pass.json',sec)
    return dict(status='completed',origins=len(fam['origins']),physical_sites=sum(len(o['sites']) for o in fam['origins']),
        classes=len(fam['classes']),semantic_assignments=len(ans['assignments']),first_map_complete=dep['complete'],
        map_counts=dep['counts'],variable_input_positions=dep['variable_input_positions'],
        F1_distances=dict(Counter(str(a['F1_distance']) for a in ans['assignments'])),
        F1_ones_deltas=dict(Counter(str(a['F1_ones_delta']) for a in ans['assignments'])),
        F1_distinct_words=len(ans['full_output_patterns']) if dep['complete'] else None,
        H2_status=sec['status'],whole_H2_family_equal=sec.get('whole_H2_equal'),source_payload_reads=0,new_H_passes=0,
        historical_certification='reused saved B6eq/B6er receipts; new joint composition checked',probability_measure=None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Whole-stage main cutoff')
        native()
    b.guard=guard;status='stopped-invalid'
    print('B6eu | saved certificates only | <=10000 assignments | 1 worker | whole900s/4GiB/128MiB | no resume/retry; partial files preserved',flush=True)
    try:
        b.guard();b.log('bind','Checking prior certificates; ETA below one minute for bounded finite enumeration')
        result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed',f'Joint family saved in {a.output}; separate checker next')
    except Exception as exc:
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
