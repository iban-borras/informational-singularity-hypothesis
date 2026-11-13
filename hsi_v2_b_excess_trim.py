"""B6ff single fixed two-token restoration, preserving every other deletion."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import excess_trim as study
from v2.predictive_growth.historical_bridge_certificate import require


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
    print('B6ff |1 fixed restoration, 2 tokens |900s/4GiB/128MiB whole block |1 worker |no retry',flush=True)
    try:
        guard();prior=ROOT/cfg['prior_run'];manifest=json.loads((prior/'manifest.json').read_text());require(manifest['status']=='completed','Prior completed')
        for name,e in manifest['artifacts'].items():require(sha(prior/name)==e['sha256'],'Prior artifact')
        record=json.loads((prior/'trace.json').read_text());baseline=json.loads((prior/'certificate.json').read_text())
        source=next(x['word'] for x in json.loads((ROOT/cfg['source_path']).read_text()) if x['n']==4)
        if a.check:
            from v2.predictive_growth import excess_trim_check as checker
            current=json.loads((a.output/'manifest.json').read_text());require(current['status']=='completed','Producer complete')
            for name,e in current['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output artifact')
            result=json.loads((a.output/'ablation.json').read_text());b.log('verify','Independent identity, changed drop, whole-word and selected-chain checks')
            checker.verify(source,record,baseline,result,guard)
        else:
            b.log('restore','Only chunk1 local tokens10/11; every other deletion remains fixed')
            result=study.build(record,baseline,guard)
        summary=dict(status='completed',case='w019_v012',restored_tokens=len(result['restored_tokens']),remaining_deletions=len(result['deleted_raw_positions']),baseline_chars=len(result['baseline_word']),corrected_chars=len(result['corrected_word']),baseline_collision_classes=len(result['baseline_description']['collisions']),corrected_collision_classes=len(result['corrected_description']['collisions']),corrected_balance=result['corrected_description']['balance'],selected_persistence=[x['persists'] for x in result['corrected_selected_status']])
        if a.check:
            require(summary==json.loads((a.output/'summary.json').read_text()),'Summary reconciliation')
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),restorations=1,elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:b.save('ablation.json',result);b.save('summary.json',summary)
        status='completed';b.log('completed','Two-token restoration verified' if a.check else 'Two-token restoration saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
