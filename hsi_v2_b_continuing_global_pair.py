"""B6bi: one B22 continuation search in frozen B6bh pools, preserving its control."""
import argparse
from datetime import datetime,timezone
import json,sys,time
from pathlib import Path

import hsi_v2_b_matched_global_pair as previous
from v2.predictive_growth import continuing_global_pair as study
from v2.predictive_growth import reduction_profile_scales as codec

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/continuing_global_pair'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='BC74D5B2445EAF1BAA6945FAFAB7C06512F859349D40508DD83605406D03D2C3'
OLD_RUN=previous.BASE/'B22_directed_20261102'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
PLAN=ROOT/'docs/prereg/HSI_v2_B6bi_Continuing_Global_Pair_v0.1.md'
AUTH=ROOT/'msgs/20261102T1140_iban_to-ariadna_b6bi-continuing-pair-go.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,payload_bytes=128<<20,output_bytes=128<<20,source_nodes=8000000,
    source_depth=22,triples_per_rank=250000,literal_search_bytes=64<<20,literal_upper_bytes=1<<20,literal_certificate_bytes=4<<20,
    workers=1,new_P_calls=0,new_H_calls=0,historical_swaps=0,new_candidate_pools=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_continuing_global_pair_readout.py',
    REPO/'tests/test_continuing_global_pair.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6bi total time/RSS ceiling')
        if hasattr(self,'graph') and len(self.graph.nodes)>8000000:raise study.Limit('B6bi source graph node ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,old,census,profile,control_certificate):
    previous.previous.profile_binding(census,profile)
    require(old['status']=='admitted' and old['pair'] and control_certificate['status']=='certified-witness','Preserved admitted control')
    b.save('control.json',dict(pair=old['pair'],certificate=control_certificate,executed=False))
    b.save('source_census.json',census);b.save('reference_profile.json',profile)
    b.event('Decode original B22 / no census reconstruction',0);g=codec.decode(raw,128<<20,b.guard);b.graph=g;s=g.summaries[g.root]
    require(census['initial']=={k:getattr(s,k) for k in ('chars','bits','ones')} and (s.delta,s.low)==(census['source_delta'],census['source_low']), 'Original source and saved census')
    require(census['T']==sum(r['L'] for r in profile['ranks'])==(s.chars-s.bits-s.delta+2*s.low)//2,'All matched source groups finite')
    total=sum(len(p['unique']) for p in old['representative_pools'].values())
    b.event(f'Unique-parent continuation filter / {total} frozen targets',0)
    def notify(done):b.done=done;b.guard()
    filters=study.filter_pools(g,old,b.guard,notify);b.save('continuation_filters.json',filters)
    b.event('Literal matching / same-value donor triples / fixed pools',0)
    plan=study.search(g,old,filters,b.guard,notify=notify);b.save('planning.json',plan)
    if plan['pair']:
        b.event('Independent literal upper-group and full ancestry certificate',0)
        certificate=study.certify(g,plan['pair'],census['T'],b.guard);b.save('certificate.json',certificate)
        for name,text in plan['pair']['words'].items():b.save(name+'.txt',text.encode('ascii'))
    b.guard();pair=plan['pair']
    return dict(status='completed',verdict=plan['status'],source_depth=22,rank=pair['rank'] if pair else None,A=pair['A'] if pair else None,
        frozen_unique_candidates=total,eligible_unique=sum(r['eligible'] for rows in filters.values() for r in rows),
        literal_search_bytes=plan['literal_bytes'],original_query_graph_nodes=len(g.nodes),elapsed_seconds=time.monotonic()-b.start,
        sampled_peak_rss_bytes=b.peak,workers=1,new_P_calls=0,new_H_calls=0,historical_swaps=0,new_candidate_pools=0,
        external_review=False,global_nonexistence_claim=False)


def run(b):
    b.event('Prior immutable package / 1373 entries',0);package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==1373,'Prior package cardinality')
    for i,e in enumerate(package['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in package['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    old=read(OLD_RUN/'planning.json');census=read(OLD_RUN/'source_census.json');profile=read(OLD_RUN/'reference_profile.json')
    control=read(OLD_RUN/'certificate.json');binding=read(OLD_RUN/'source_binding.json')
    require(binding['path']==SOURCE.relative_to(ROOT).as_posix() and binding['sha256']==SOURCE_SHA,'Original source binding')
    require(profile==read(previous.previous.PROFILES[22].with_name('B22_Rope_profile.json')),'Historical Graph/Rope profile equality')
    b.save('source_binding.json',binding)
    b.save('frozen_pool_binding.json',dict(path=(OLD_RUN/'planning.json').relative_to(ROOT).as_posix(),sha256=sha(OLD_RUN/'planning.json'),
        control_certificate_sha256=sha(OLD_RUN/'certificate.json'),new_candidate_pools=0))
    b.event('Read certified B22 source / 584880 bytes',0)
    return pilot(b,read(SOURCE,True),old,census,profile,control)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['authority_sha256']==sha(AUTH) and v['plan_sha256']==sha(PLAN),'Validated authority/code')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bi | B22 | frozen pools, protected unique continuation; NO swaps\nOutput: {folder}\n900s | 4GiB RSS | 8M source nodes | 128MiB output | one worker\n'
        'No checkpoint/resume, retry or pool expansion. ETA unavailable: compressed interval and matching costs differ.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed: {s["verdict"]}; eligible {s["eligible_unique"]}/{s["frozen_unique_candidates"]}; rank={s["rank"]}; A={s["A"]}; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(study.Limit,MemoryError)) or 'ceiling' in str(error).lower() else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',source_depth=22,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,new_P_calls=0,new_H_calls=0,historical_swaps=0,workers=1,failure=failure))
        print(f'{status}: {error}. Partial records retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bi-continuing-global-pair-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved verification/readout only; no intervention.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
