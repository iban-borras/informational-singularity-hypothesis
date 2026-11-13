"""B6fa exact paired policy test and construction genealogy."""
import argparse,json,datetime,time,sys
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import terminal_zero_origin as study
from v2.predictive_growth.historical_bridge_certificate import require


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Maincutoff');native()
    b.guard=guard;load=lambda p:json.loads((ROOT/p).read_text());status='stopped-invalid';receipts=[];summary=[]
    print('B6fa |2 policies x22 fixed depths |900s/4GiB/128MiB wholeblock |1worker |no retry',flush=True)
    try:
        guard();prior=ROOT/cfg['prior_run'];pm=json.loads((prior/'manifest.json').read_text());ix={e['path']:e for e in load(cfg['parent_package'])['entries']}
        require(pm['status']=='completed','Prior completed')
        for name,e in pm['artifacts'].items():require(sha(prior/name)==e['sha256'],'Prior artifact')
        for key in ('prior_receipt','prior_final_receipt'):
            require(sha(ROOT/cfg[key])==ix[cfg[key]]['sha256'],'Prior package receipt');r=load(cfg[key]);require(r['status']=='passed' and r['run_manifest_sha256']==sha(prior/'manifest.json'),'Prior verified')
        if a.check:
            from v2.predictive_growth.terminal_zero_genealogy_check import check_arm
            manifest=json.loads((a.output/'manifest.json').read_text());require(manifest['status']=='completed','Producer completed')
            for name,e in manifest['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Produced artifact')
        for policy in ('factual','always'):
            guard();b.log(policy,'44 fixedroot census/check; compressed reuse makes ETA unavailable')
            if not a.check:
                g,roots,h=study.build(policy,guard);schedule=[{k:r[k] for k in ('step','initial_chars','append_zero')} for r in h];rows=[]
                b.save(policy+'_schedule.json',schedule)
                for d,root in enumerate(roots):
                    guard();counter=study.runs.census(g,root,guard);record=dict(depth=d,frame_chars=g.nodes[root].chars,runs=study.runs.rows(counter),diagnostic=study.runs.diagnose(counter));rows.append(record)
                    if policy=='factual':
                        old=json.loads((prior/f'depth_{d:02d}.json').read_text());require(all(record[k]==old[k] for k in record),'Exact baseline replay')
                    b.save(f'{policy}_depth_{d:02d}.json',record)
                witnesses=study.genealogy(g,roots,h)
                for w in witnesses:
                    counts=[sum(r['count'] for r in row['runs'] if r['word']==w['word'] and (r['left'],r['right'])!=('(',')')) for row in rows]
                    w['counts_by_depth']=counts;w['first_nonprimitive_depth']=next((d for d,c in enumerate(counts) if c),None)
                b.save(policy+'_genealogy.json',witnesses);del g
            else:
                rows=[json.loads((a.output/f'{policy}_depth_{d:02d}.json').read_text()) for d in range(22)];schedule=json.loads((a.output/(policy+'_schedule.json')).read_text());witnesses=json.loads((a.output/(policy+'_genealogy.json')).read_text())
                receipts.append(check_arm(policy,rows,witnesses,schedule,guard))
                if policy=='factual':
                    for d,row in enumerate(rows):
                        old=json.loads((prior/f'depth_{d:02d}.json').read_text());require(all(row[k]==old[k] for k in row),'Verified baseline replay')
            summary.append(dict(policy=policy,omitted_zero_steps=[r['step'] for r in schedule if not r['append_zero']],depths=[dict(depth=r['depth'],catalog_misses=len(r['diagnostic']['catalog_misses']),collisions=len(r['diagnostic']['collisions'])) for r in rows],targets=[dict(n=w['n'],length=w['length'],ones=w['ones'],first_nonprimitive_depth=w['first_nonprimitive_depth'],counts_by_depth=w['counts_by_depth']) for w in witnesses]))
        result=dict(status='completed',arms=summary,historical_payload_reads=0,new_H_passes=0)
        if a.check:
            require(json.loads((a.output/'summary.json').read_text())==result,'Summary reconciliation')
            receipt=dict(status='passed',arms=receipts,run_manifest_sha256=sha(a.output/'manifest.json'),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
        else:b.save('summary.json',result)
        status='completed';b.log('completed','Paired result saved and verified' if a.check else 'Paired result saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,charged_prior_seconds=cfg['charged_prior_seconds'],invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
