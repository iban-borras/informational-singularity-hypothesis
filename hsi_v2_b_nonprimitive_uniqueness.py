"""B6fb bounded theorem checks, separate from the inductive proof."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import nonprimitive_uniqueness as study
from v2.predictive_growth.historical_bridge_certificate import require


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid';summary=[]
    print('B6fb |64 supplied schedules /32 effective prefixes |1728 roots |900s/4GiB/128MiB whole block |1worker |no retry',flush=True)
    try:
        guard()
        if a.check:
            from v2.predictive_growth import nonprimitive_uniqueness_check as checker
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer completed')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Produced artifact')
        for index in range(64):
            guard();bits=format(index,'06b')
            if index%8==0:b.log('check' if a.check else 'construct',f'{index}/64 schedules; explicit finite coverage, no statistical independence claim')
            if a.check:
                r=json.loads((a.output/f'schedule_{bits}.json').read_text());require(r['bits']==bits,'Schedule binding');v=checker.verify_schedule(bits,r['rows'],guard)
                require(r['distinct_words']==v['exact_word_count'] and r['nonprimitive_words']==v['nonprimitive_word_count'] and not r['catalog_misses'] and not r['collisions'],'Diagnostics reconcile')
            else:r=study.evaluate(bits,guard);b.save(f'schedule_{bits}.json',r)
            summary.append(dict(bits=bits,roots=len(r['rows']),distinct_words=r['distinct_words'],nonprimitive_words=r['nonprimitive_words'],catalog_misses=len(r['catalog_misses']),collisions=len(r['collisions'])))
        if a.check:
            controls=checker.verify_scope_controls(guard);require(controls==json.loads((a.output/'scope_controls.json').read_text()),'Scope controls agree')
        else:controls=study.scope_controls(guard);b.save('scope_controls.json',controls)
        result=dict(status='completed',supplied_schedules=64,effective_prefixes=32,roots=1728,all_depth_claim_from='Inductive proof, not finite checks',schedules=summary)
        if a.check:
            require(result==json.loads((a.output/'summary.json').read_text()),'Full summary reconciliation')
            receipt=dict(status='passed',run_manifest_sha256=sha(a.output/'manifest.json'),schedules=64,effective_prefixes=32,roots=1728,scope_controls=controls,elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
        else:b.save('summary.json',result)
        status='completed';b.log('completed','Finite checks verified; induction remains the theorem proof' if a.check else 'Finite checks saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
