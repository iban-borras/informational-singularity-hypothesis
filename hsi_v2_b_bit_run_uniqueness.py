"""B6ez bounded fixed catalog and exact finite construction census."""
import argparse,datetime,json,sys,time
from pathlib import Path
from collections import Counter
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import bit_run_uniqueness as study,historical_first_pass as source
from v2.predictive_growth.historical_bridge_certificate import require


def construct(depth,guard):
    original=source.Blocks
    class Guarded(original):
        def _add(self,*args):
            guard();require(len(self.nodes)<100000,'Construction node cap');return super()._add(*args)
    source.Blocks=Guarded
    try:return source.frame_after_prefix(depth)
    finally:source.Blocks=original


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Internal audit gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;load=lambda p:json.loads((ROOT/p).read_text());status='stopped-invalid'
    print('B6ez |22 fixed depths |900s/4GiB/128MiB incl preparation and closure |1worker |no retries',flush=True)
    try:
        guard();ix={e['path']:e for e in load(cfg['parent_package'])['entries']}
        for key in ('prior_family','prior_units','prior_manifest','prior_receipt'):require(sha(ROOT/cfg[key])==ix[cfg[key]]['sha256'],'Prior package '+key)
        receipt=load(cfg['prior_receipt']);require(receipt['status']=='passed' and receipt['run_manifest_sha256']==sha(ROOT/cfg['prior_manifest']),'Prior result gate')
        if a.check:
            from v2.predictive_growth import bit_run_uniqueness_check as checker
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer complete')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Produced artifact')
        else:
            units=[o for o in load(cfg['prior_units']) if o['kind']=='nonprimitive'];require(len(units)==269,'Fixed saved support')
            b.save('saved_bank.json',dict(origins=len(units),rows=[dict(origin=o['id'],word=o['word'],catalog=study.classify(o['word'])) for o in units],retrospective=True))
        summaries=[]
        for depth in range(22):
            guard();b.log('check' if a.check else 'census',f'Depth {depth}/21; exact compressed run counts, ETA unavailable until first complete depth')
            g,root=construct(depth,guard)
            if a.check:
                actual=checker.census(g,root,guard);record=json.loads((a.output/f'depth_{depth:02d}.json').read_text());expected=Counter({(r['left'],r['word'],r['right']):r['count'] for r in record['runs']})
                require(actual==expected and record['frame_chars']==g.nodes[root].chars and record['nodes']==len(g.nodes),'Automaton census '+str(depth));checker.verify_diagnostic(actual,record['diagnostic'])
                if depth<=8:require(actual==checker.literal_census(checker.literal_source(depth,guard)),'Independent literal construction')
                summaries.append(dict(depth=depth,verified_records=len(actual)))
            else:
                actual=study.census(g,root,guard);diagnostic=study.diagnose(actual)
                b.save(f'depth_{depth:02d}.json',dict(depth=depth,frame_chars=g.nodes[root].chars,nodes=len(g.nodes),runs=study.rows(actual),diagnostic=diagnostic))
                summaries.append(dict(depth=depth,chars=g.nodes[root].chars,distinct_nonprimitive=diagnostic['distinct_nonprimitive_words'],catalog_misses=len(diagnostic['catalog_misses']),collisions=len(diagnostic['collisions'])))
            del g
        if a.check:
            saved=json.loads((a.output/'saved_bank.json').read_text());units=[o for o in load(cfg['prior_units']) if o['kind']=='nonprimitive']
            require(saved==dict(origins=len(units),rows=[dict(origin=o['id'],word=o['word'],catalog=checker.classify(o['word'])) for o in units],retrospective=True),'Saved catalog and exact source bindings')
            result=dict(status='passed',run_manifest_sha256=sha(a.output/'manifest.json'),depths=summaries,literal_depths=list(range(9)),engine='memoized token automaton',elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
        else:b.save('summary.json',dict(status='completed',depths=summaries,historical_payload_reads=0,new_H_passes=0,finite_construction_only=True))
        status='completed';b.log('completed','Exact finite construction results verified' if a.check else 'Results saved; separate check follows')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,charged_prior_seconds=cfg['charged_prior_seconds'],invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
