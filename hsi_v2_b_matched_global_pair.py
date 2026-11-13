"""B6bh A: one bounded B22 matched-pair feasibility search, no swaps."""
import argparse
from datetime import datetime,timezone
import gc,json
from pathlib import Path
import sys,time

import hsi_v2_b_compressed_chains as previous
from v2.predictive_growth import matched_global_pair as study
from v2.predictive_growth import matched_global_pair_verify as verify
from v2.predictive_growth import reduction_profile_scales as codec

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/matched_global_pair'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='9773ABE84FA17FA6217F6D42298D4734DDD865D655FB0E9AD1659861E9BDFF9C'
SOURCE=previous.SOURCE/'baseline_B22.bin'
SOURCE_SHA='379EC2A89E3524C557B1BC3623D087395CB74AD9B0E46F5F0F12E60F5595318D'
OLD_RUN=previous.BASE/'B22_B24_feasibility_20261102'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bh_Matched_Global_Pair_v0.1.md'
AUTH=ROOT/'msgs/20261102T1057_iban_to-ariadna_b6bh-directed-coordinates-a.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(previous.LIMITS,source_depth=22,coordinate_steps=8000000,rare_parents=4096,per_state_quota=4,
            pool_per_rank_role=2048,triples_per_rank=250000,literal_search_bytes=64<<20,literal_parent_bytes=1<<20,literal_certificate_bytes=4<<20,historical_swaps=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),Path(verify.__file__),REPO/'hsi_v2_b_matched_global_pair_readout.py',
                        REPO/'tests/test_matched_global_pair.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6bh total time/RSS ceiling')
        if hasattr(self,'graph') and len(self.graph.nodes)>8000000:raise study.Limit('Source graph node ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,old_census,profile):
    b.event('Rebuild compressed forest and bind every saved census field',0)
    c=study.prior.Census(b.guard);fragment,initial,source_nodes=c.parse(raw);measured=c.finish(fragment,initial)
    require(measured=={k:v for k,v in old_census.items() if k!='cost'},'Complete B6bg source regression')
    previous.profile_binding(measured,profile);b.save('source_census.json',measured)
    b.event('Original lossless source graph for exact directed queries',0);g=codec.decode(raw,128<<20,b.guard);b.graph=g
    s=g.summaries[g.root];require(measured['T']==(s.chars-s.bits-s.delta+2*s.low)//2,'All original matched groups finite')
    index=study.Coordinates(c,fragment,b.guard)
    phase_base=0;matching=False
    def notify(phase,done):
        nonlocal phase_base,matching
        if b.phase!=phase:
            phase_base=index.work;matching=phase.startswith('Literal equality');b.event(phase,done)
        else:b.done=done
    def guard():
        if not matching:b.done=index.work-phase_base
        b.guard()
    index.guard=guard;literals=study.Literals(g,guard)
    plan=study.search(index,literals,notify=notify);b.save('planning.json',plan)
    births={r['rank']:r['births'] for r in measured['ranks']}
    for row in plan['strata']:
        require(row['redundant_parents']==births.get(row['rank']+1,0),'Complete rare-parent rank coverage')
    b.save('coverage.json',dict(status='complete-redundant-parents-bounded-other-pools',
        counts={str(r['rank']):r['redundant_parents'] for r in plan['strata']},coverage=plan['coverage']))
    if plan['pair']:
        b.event('Independent original-source witness certificate / no swap',0)
        certificate=verify.certify(g,plan['pair'],measured['T'],b.guard);b.save('certificate.json',certificate)
        for name,text in plan['pair']['words'].items():b.save(name+'.txt',text.encode('ascii'))
    b.guard();return dict(status='completed',verdict=plan['status'],source_depth=22,rank=plan['pair']['rank'] if plan['pair'] else None,
        A=plan['pair']['A'] if plan['pair'] else None,redundant_parents=len(plan['redundant_parents']),
        coordinate_steps=index.work,literal_search_bytes=literals.bytes,source_nodes=source_nodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq),
        original_query_graph_nodes=len(g.nodes),elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
        workers=1,new_P_calls=0,new_H_calls=0,historical_swaps=0,external_review=False,global_nonexistence_claim=False)


def run(b):
    b.event('Prior immutable package / 1332 entries',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1332,'Prior package cardinality')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    profile=read(previous.PROFILES[22]);require(profile==read(previous.PROFILES[22].with_name('B22_Rope_profile.json')),'Prior Graph/Rope equality')
    old=read(OLD_RUN/'B22_census.json');binding=read(OLD_RUN/'source_bindings.json')['22']
    m=read(previous.SOURCE/'manifest.json');initial=read(previous.SOURCE/'baseline_initial.json');final=read(previous.SOURCE/'baseline_result.json')
    require(m['status']=='completed' and final['status']=='verified-observables' and m['artifacts'][SOURCE.name]==SOURCE_SHA==binding['sha256'],'Final original source identities')
    require(binding['summary']==initial['initial_summary'] and binding['path']==SOURCE.relative_to(ROOT).as_posix(),'Original initial source summary')
    b.save('source_binding.json',binding);b.save('reference_profile.json',profile)
    b.event('Read only certified B22 payload / 584880 bytes',0);raw=read(SOURCE,True)
    return pilot(b,raw,old,profile)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['authority_sha256']==sha(AUTH) and v['plan_sha256']==sha(PLAN),'Validated authority/code')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bh A | B22 only | one matched-pair witness, NO swaps\nOutput: {folder}\n900s total | 4GiB RSS | 8M nodes/work | 128MiB output | one worker\n'
          'Complete rare parents; bounded representative unique/donor pools. No resume, retry or later depth.\nETA unavailable: compressed context and matching costs differ.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed: {s["verdict"]}; rank={s["rank"]}; A={s["A"]}; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(study.Limit,MemoryError)) or 'ceiling' in str(error).lower() else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',source_depth=22,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,new_P_calls=0,new_H_calls=0,historical_swaps=0,workers=1,failure=failure))
        print(f'{status}: {error}. Partial records retained; no automatic retry.',flush=True)
    finally:
        b.save('manifest.json',dict(schema='b6bh-matched-global-pair-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved certificate/readout only; no intervention.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
