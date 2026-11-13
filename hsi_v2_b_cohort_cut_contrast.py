"""B6ah A: two new B22 cohorts, paired controls and two H partitions."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_interiteration_lineages_128mib as prior
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.historical_bridge_certificate import Limit,require,model_text


REPO=Path(__file__).resolve().parent;ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/cohort_cut_contrast'
SOURCE=REPO/'results/hsi_v2/interiteration_lineages/B22_B24_128MiB_20261028'
SOURCE_MANIFEST='9CB5501670D312ACCD6BB2B6914832B19EFC2FD796BF56BD5F346B92510A64DE'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ah_Cohort_Cut_Contrast_v0.1.md'
AUTH=ROOT/'msgs/20261028T1602_iban_to-ariadna_b6ah-cohort-cut-contrast-a.md'
VALIDATION=BASE/'b6ah_validation_20261028.json'
N22=90362617148
GEOMETRIES={'original':(30_000_000_000,500_000_000,10_000),
            'shifted':(30_000_000_000,500_000_512,10_000)}
LIMITS=dict(seconds=1800,rope_seconds_per_engine=900,rss_bytes=4<<30,nodes_per_engine=8000000,
            payload_bytes=128<<20,output_bytes=512<<20,workers=1,sample_width=1<<20,cohorts=2,windows=16)
CODE=[Path(__file__),REPO/'tests/test_cohort_cut_contrast.py',REPO/'tests/test_historical_rope.py',
      REPO/'tests/__init__.py',*prior.CODE]


def code():return {p.relative_to(ROOT).as_posix():prior.sha(p) for p in CODE}


class Budget(prior.Budget):
    def guard(self):
        now=time.monotonic();self.peak=max(self.peak,self.process.memory_info().rss)
        if now-self.start>LIMITS['seconds']:raise Limit(f'time-ceiling: elapsed={now-self.start:.3f}s allowed={LIMITS["seconds"]}s')
        if self.peak>LIMITS['rss_bytes']:raise Limit(f'memory-ceiling: sampled_peak={self.peak} bytes allowed={LIMITS["rss_bytes"]} bytes')
        if now-self.last>15:self.event(self.phase,self.done,heartbeat=True)


def selection(size,width=1<<20,count=16):
    """Two half-stratum windows, excluding the prior fixed cohort by coordinates only."""
    old=core.selection(size,width,count);result={}
    for cohort in range(2):
        windows=[]
        for i in range(count):
            lo,hi=i*size//count,(i+1)*size//count;mid=(lo+hi)//2
            begin,end=(lo,mid) if cohort==0 else (mid,hi)
            first,last=begin,end-width;bad_lo=old[i]['start']-width+1;bad_hi=old[i]['stop']-1
            blocks=[(first,min(last,bad_lo-1)),(max(first,bad_hi+1),last)]
            blocks=[(a,b) for a,b in blocks if a<=b];total=sum(b-a+1 for a,b in blocks)
            require(total>0,'No allowable sample start in half-stratum')
            rank=int.from_bytes(hashlib.sha256(f'B6ah-v1:{cohort}:{size}:{width}:{i}'.encode()).digest(),'big')%total
            for a,b in blocks:
                if rank<=b-a:start=a+rank;break
                rank-=b-a+1
            windows.append(dict(id=i,start=start,stop=start+width,stratum=[lo,hi],half=[begin,end]))
        result['A' if cohort==0 else 'B']=windows
    all_intervals=sorted([(w['start'],w['stop']) for w in old]+[(w['start'],w['stop']) for ws in result.values() for w in ws])
    require(all(a[1]<=b[0] for a,b in zip(all_intervals,all_intervals[1:])),'Cohorts overlap')
    return result


def evolve(b,name,payload,ledger,terminal,geometry,case):
    g=core.graph.decode(payload,LIMITS['payload_bytes']);state_bit=terminal
    intervals=[dict(origin=r['origin'],chars=r['assigned_chars']) for r in ledger]
    def progress(depth,engine,row):
        b.save(f'{name}_{engine}_passes.jsonl',dict(depth=depth,**row),append=True)
        if row['pass_number']%8==0 or not row['had_changes']:
            b.event(f'Case {case["index"]}/{case["total"]} {name}: {engine} B{depth}',row['pass_number'])
        else:b.guard()
    entry=dict(case=case,geometry=list(geometry),admissible=True,status='provisional-unverified',
               direct_lineages={'22':intervals},observations=[])
    for depth in (23,24):
        b.event(f'Case {case["index"]}/{case["total"]} {name}: producer B{depth}',0)
        previous_chars=g.summaries[g.root].chars;previous_bits=g.summaries[g.root].bits;previous_root=g.root
        following,rows=core.next_snapshot(g,state_bit,geometry,guard=b.guard,
            notify=lambda r:progress(depth,'producer',r))
        require(following.sub(following.root,0,previous_chars)==previous_root and
                following.sub(following.root,previous_chars+2,2*previous_chars+2)==previous_root,'Lost predecessor aliases')
        intervals=[dict(origin=r['origin'],chars=[x+shift for x in r['chars']])
                   for shift in (0,previous_chars+2) for r in intervals]
        entry['direct_lineages'][str(depth)]=intervals
        g=following;state_bit=int(rows[-1]['output_ones']==rows[-1]['output_bits'])
        obs=dict(depth=depth,**core.observed(core.summary(g),rows,previous_bits));entry['observations'].append(obs)
        raw=prior.checkpoint_payload(b,name,g,obs,intervals,state_bit)
        if depth==24:del g,following;gc.collect()
        b.save(name+'_producer.jsonl',obs,append=True)
    del raw;gc.collect()
    b.event(f'Case {case["index"]}/{case["total"]} {name}: separate Rope replay',0)
    rope=prior.make_rope(b);initial=core.graph.decode(payload,LIMITS['payload_bytes'])
    node=core.graph_to_rope(initial,rope);del initial;state_bit=terminal
    for depth in (23,24):
        previous_bits=rope.nodes[node].bits
        node,rows,state_bit=core.rope_next(rope,node,state_bit,geometry,
            notify=lambda r:progress(depth,'replay',r))
        obs=dict(depth=depth,**core.observed(prior.small_summary(rope.nodes[node]),rows,previous_bits))
        require(obs==entry['observations'][depth-23],'Separate full-pass replay differs')
        b.save(name+'_replay.jsonl',obs,append=True)
    del rope;gc.collect();entry['status']='verified-observables';b.save(name+'_result.json',entry)
    b.event(f'Completed case {case["index"]}/{case["total"]}: {name}',2)
    return entry


def study(b,g22,payload,cohorts,terminal,baseline,geometries=GEOMETRIES):
    require(set(cohorts)=={'A','B'} and set(geometries)=={'original','shifted'},'Study factors')
    b.save('baseline_original_reused.json',baseline)
    state=[];total=9
    case=dict(cohort=None,control='baseline',policy='shifted',index=1,total=total)
    state.append(evolve(b,'baseline_shifted',payload,[],terminal,geometries['shifted'],case))
    source=core.summary(g22);index=1
    for cohort,windows in cohorts.items():
        b.event(f'Cohort {cohort}: read fixed sample',0)
        words=[model_text(g22,g22.sub(g22.root,w['start'],w['stop']),ceiling=LIMITS['sample_width']) for w in windows]
        sample=[dict(w,sha256=hashlib.sha256(t.encode()).hexdigest().upper(),
            mask_sha256=hashlib.sha256(t.replace('0','*').replace('1','*').encode()).hexdigest().upper(),
            **prior.small_summary(g22.summaries[g22.sub(g22.root,w['start'],w['stop'])])) for w,t in zip(windows,words)]
        controls=core.controls(g22,windows)[:2]
        require([c['name'] for c in controls]==['rotate','reverse'],'Fixed controls')
        b.save(f'cohort_{cohort}.json',dict(sample=sample,controls=controls))
        for control in controls:
            label=f'{cohort}_{control["name"]}';assignment=control['assignment'];root,ledger=core.permute(g22,windows,assignment)
            s=g22.summaries[root];summary=prior.small_summary(s)
            changed=sum(words[i]!=words[j] for i,j in enumerate(assignment))
            masks=sum(words[i].replace('0','*').replace('1','*')!=words[j].replace('0','*').replace('1','*') for i,j in enumerate(assignment))
            desc=dict(cohort=cohort,control=control['name'],assignment=assignment,ledger=ledger,
                      initial_summary=summary,changed_slots=changed,changed_masks=masks,admissible=s.low>=0)
            require(all(summary[k]==source[k] for k in ('chars','bits','ones','delta')),'Initial inventory changed')
            b.save(label+'_initial.json',desc)
            if desc['admissible']:
                inp=prior.encode_sized(g22,b,label+'_B22',root);b.save(label+'_B22.bin',inp)
            for policy,geometry in geometries.items():
                index+=1;name=f'{label}_{policy}';case=dict(cohort=cohort,control=control['name'],policy=policy,index=index,total=total)
                if not desc['admissible']:
                    entry=dict(case=case,geometry=list(geometry),admissible=False,status='inadmissible-negative-prefix')
                    b.save(name+'_result.json',entry)
                else:
                    entry=evolve(b,name,inp,ledger,terminal,geometry,case)
                state.append(entry)
            if desc['admissible']:del inp
        del words;gc.collect()
    require(len(state)==total,'Incomplete fixed-case coverage')
    return state


def run(b,state):
    cohorts=selection(N22);b.save('selection_before_payload.json',cohorts)
    parent=b.read(SOURCE/'manifest.json',SOURCE_MANIFEST)
    require(parent['status']=='completed','Prior source run was not complete')
    for name,digest in parent['code'].items():require(prior.sha(ROOT/name)==digest,'Prior code identity: '+name)
    def read_old(name,binary=False):return b.read(SOURCE/name,parent['artifacts'][name],binary)
    old_selection=read_old('selection_before_payload.json')
    require(old_selection==core.selection(N22),'Prior fixed cohort differs')
    binding=read_old('B22_binding.json');baseline=read_old('baseline_result.json')
    require(binding['history_matches'] and baseline['status']=='verified-observables' and
            [v['depth'] for v in baseline['verification']]==[23,24],'Prior complete baseline verification')
    payload=read_old('B22_recovered.bin',True);g=core.graph.decode(payload,LIMITS['payload_bytes'])
    require(core.summary(g)==binding['summary'] and core.summary(g)['chars']==N22,'Recovered B22 source')
    state.extend(study(b,g,payload,cohorts,binding['terminal_state'],baseline))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args();folder=a.run_dir.resolve()
    require(a.execute and folder.is_relative_to(BASE) and not folder.exists(),'Use explicit execution and a fresh result directory')
    folder.mkdir(parents=True);b=Budget(folder);state=[];error=None
    print(f'B6ah A | 2 cohorts x 2 controls x 2 H partitions + shifted baseline; original baseline reused\n'
          f'1800 s global / 900 s per Rope / 4 GiB RSS / 8M nodes / 128 MiB per binary / 512 MiB outputs | workers 1\n'
          f'No resume or automatic retry; partial artifacts are provisional. Output: {folder}',flush=True)
    try:
        b.read(PLAN,a.plan_sha256.upper(),True);v=b.read(VALIDATION,a.validation_sha256.upper())
        require(v['status']=='validated' and v['code']==code() and v['plan_sha256']==a.plan_sha256.upper(),'Validation binding')
        b.read(AUTH,v['authority_sha256'],True);run(b,state);status='completed'
    except (Limit,core.graph.Unresolved,ValueError,RuntimeError,KeyError,OSError,RecursionError) as exc:
        status='resource-unresolved' if isinstance(exc,(Limit,core.graph.Unresolved)) or 'ceiling' in str(exc).lower() else 'stopped-invalid'
        error=f'{type(exc).__name__}: {exc}'
    # Cases are saved individually; recover completed counts even when study stops mid-loop.
    results=[json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*_result.json')]
    summary=dict(status=status,error=error,cases=len(results),verified_cases=sum(e['status']=='verified-observables' for e in results),
        invalid_cases=sum(not e['admissible'] for e in results),active_seconds=time.monotonic()-b.start,
        sampled_peak_rss_bytes=b.peak,workers=1,raw_snapshot_reads=0,sql_queries=0,created_utc=datetime.now(timezone.utc).isoformat())
    b.save('summary.json',summary)
    b.save('manifest.json',dict(schema='b6ah-cohort-cut-v1',limits=LIMITS,geometries=GEOMETRIES,status=status,code=code(),
        inputs=b.inputs,command=sys.argv,artifacts={f.name:prior.sha(f) for f in sorted(folder.iterdir()) if f.is_file()}))
    print(f'{status} | {len(results)}/9 new cases | {summary["active_seconds"]:.2f} s | peak {b.peak/(1<<20):.1f} MiB\n'
          f'Report: {folder/"summary.json"}\n{error or "STOP: readout only, no further iteration or control search."}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
