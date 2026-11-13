"""B6fg two single-token arms with reused original/joint endpoints."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import single_token_trim as study
from v2.predictive_growth.historical_bridge_certificate import require


def comparison(record,baseline,joint,result):
    rows=[]
    def add(name,origin,restored,word,description,statuses,deleted,drop):
        rows.append(dict(arm=name,origin=origin,restored_positions=restored,chars=len(word),remaining_deletions=deleted,
            collision_classes=len(description['collisions']),balance=description['balance'],selected_persistence=[x['persists'] for x in statuses],drop_equivalent=drop))
    add('original','saved',[],record['actual'],record['actual_description'],joint['baseline_selected_status'],len(baseline['deleted_raw_positions']),12)
    for arm in result['arms']:
        add(arm['name'],'new',[t['raw_position'] for t in arm['restored_tokens']],arm['word'],arm['description'],arm['selected_status'],len(arm['deleted_raw_positions']),arm['drop_equivalent'])
    add('joint','saved',[25,26],joint['corrected_word'],joint['corrected_description'],joint['corrected_selected_status'],len(joint['deleted_raw_positions']),10)
    return dict(status='completed',new_interventions=2,reused_endpoints=2,rows=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Approval gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid'
    print('B6fg |2 fixed single-token arms +2 saved endpoints |900s/4GiB/128MiB whole block |1 worker',flush=True)
    try:
        guard()
        for path in (cfg['baseline_run'],cfg['joint_run']):
            folder=ROOT/path;m=json.loads((folder/'manifest.json').read_text());require(m['status']=='completed','Prior completed')
            for name,e in m['artifacts'].items():require(sha(folder/name)==e['sha256'],'Prior artifact')
        old=ROOT/cfg['baseline_run'];record=json.loads((old/'trace.json').read_text());baseline=json.loads((old/'certificate.json').read_text());joint=json.loads((ROOT/cfg['joint_run']/'ablation.json').read_text())
        source=next(x['word'] for x in json.loads((ROOT/cfg['source_path']).read_text()) if x['n']==4)
        if a.check:
            from v2.predictive_growth import single_token_trim_check as checker
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer complete')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
            result=json.loads((a.output/'arms.json').read_text());b.log('verify','Two masks, complete runs and selected identities; saved endpoints reconciled')
            checker.verify(source,record,baseline,joint,result,guard)
        else:
            b.log('restore','Raw25 alone, then raw26 alone; all other deletion identities fixed')
            result=study.build(record,baseline,guard)
        table=comparison(record,baseline,joint,result)
        if a.check:
            require(table==json.loads((a.output/'comparison.json').read_text()),'Full comparison reconciled')
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),new_interventions=2,reused_endpoints=2,elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:b.save('arms.json',result);b.save('comparison.json',table)
        status='completed';b.log('completed','Two single-token arms verified' if a.check else 'Two arms saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
