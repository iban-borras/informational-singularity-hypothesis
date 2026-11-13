"""B6al A: bounded inventory-preserving B23 swaps with certified initial cut context."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_inherited_current_policy as previous
from v2.predictive_growth import inventory_cut_context as design


ROOT,REPO=previous.ROOT,previous.REPO
core,prior,require=previous.core,previous.prior,previous.require
BASE=REPO/'results/hsi_v2/inventory_cut_context'
SOURCE=REPO/'results/hsi_v2/inherited_current_policy/B23_B24_crossed_20261028'
SOURCE_SHA='B47FCCFB2A0FB525901F2D7D55668C6BBF6240609005FCC7D5CDBEDA5BAC5EAB'
PLAN=ROOT/'docs/prereg/HSI_v2_B6al_Inventory_Cut_Context_v0.1.md'
AUTH=ROOT/'msgs/20261030T0810_iban_to-ariadna_b6al-local-context-a.md'
VALIDATION=BASE/'validation_20261030.json'
GEOMETRIES=previous.GEOMETRIES
LIMITS=dict(seconds=1800,rss_bytes=4<<30,nodes=8000000,payload_bytes=128<<20,output_bytes=128<<20,workers=1,
            halo=512,width=1<<20,windows_per_family=16,candidate_pairs_per_family=16,horizon=26)
CODE=list(dict.fromkeys([Path(__file__),REPO/'v2/predictive_growth/inventory_cut_context.py',
    REPO/'tests/test_inventory_cut_context.py',REPO/'v2/predictive_growth/cut_windows.py',
    REPO/'v2/predictive_growth/global_h_core.py',REPO/'v2/predictive_growth/ordered_composition_oracle.py',*previous.CODE]))


def sha(p):return previous.sha(p)
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def save(self,name,value,append=False):
        raw=value if isinstance(value,bytes) else (json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
        require(self.bytes+len(raw)<LIMITS['output_bytes']-(1<<20),'Output ceiling')
        with (self.folder/name).open('ab' if append else 'xb') as f:f.write(raw)
        self.bytes+=len(raw)

    def event(self,phase,done,heartbeat=False):
        now=time.monotonic()
        if phase!=self.phase:self.phase_start=now
        self.phase,self.done,self.last=phase,done,now
        self.peak=max(self.peak,self.process.memory_info().rss);elapsed=now-self.phase_start
        self.save('events.jsonl',dict(phase=phase,completed_units=done,phase_seconds=elapsed,
            phase_units_per_second=done/elapsed if elapsed else 0,elapsed_seconds=now-self.start,
            sampled_peak_rss_bytes=self.peak,workers=1,heartbeat=heartbeat),append=True)
        print(f'{phase} | {done} units | {done/elapsed if elapsed else 0:.3f} units/s | '
              f'{now-self.start:.1f}s | RAM peak {self.peak/(1<<20):.1f} MiB | workers 1 | '
              'ETA unavailable: candidate and pass costs vary',flush=True)


def admit_source(b):
    m=b.read(SOURCE/'manifest.json',SOURCE_SHA);require(m['status']=='completed','Prior run incomplete')
    for path,d in m['code'].items():require(sha(ROOT/path)==d,'Frozen dependency identity: '+path)
    def bound(name):return b.read(SOURCE/name,m['artifacts'][name])
    inventory=bound('source_inventory.json')
    source=next(s for s in inventory if s['subject']=='baseline' and s['inherited']=='original')
    require(source['sha256']=='CBA4ADED7BA503EB3957986D49DFE1091E7FBEFA3F2922735A083E46F06D6B26','Fixed B23 identity')
    path=Path(source['path']);payload=b.read(path,source['sha256'],True)
    receipt_path=path.with_name(path.stem+'_pending.json')
    receipt=b.read(receipt_path,m['inputs'][str(receipt_path)]['sha256'])
    require(receipt['observation']==source['observation'] and receipt['terminal_state']==source['terminal_state']==0,'Source state receipt')
    diagonal=next(c for c in bound('diagonal_reused.json') if c['subject']=='baseline' and c['inherited']=='original')
    shifted=bound('baseline_original_to_shifted_result.json')
    for c in (diagonal,shifted):
        require(c['source_sha256']==source['sha256'] and c['source_observation']==source['observation'] and
                c['source_terminal_state']==0 and c['status']=='verified-observables','Baseline source binding')
    return source,payload,{'original':diagonal['observation'],'shifted':shifted['observation']}


def rope_check(b,label,payload,state,descriptors,summary):
    b.event('Initial context replay '+label,0)
    g=core.graph.decode(payload,LIMITS['payload_bytes']);r=prior.make_rope(b);node=core.graph_to_rope(g,r);del g
    require(prior.small_summary(r.nodes[node])==summary,'Separate input summary')
    root=r.join([r.literals['('],node,r.literals[str(state)],r.literals[')'],r.literals['1']])
    for i,(p,geo) in enumerate(GEOMETRIES.items(),1):
        require(design.rope_descriptor(r,root,geo,LIMITS['halo'])==descriptors[p],'Independent initial descriptor')
        b.event('Initial context replay '+label,i)
    del r;gc.collect()


def evolve(b,label,payload,state,geometry,summary,index):
    g=core.graph.decode(payload,LIMITS['payload_bytes']);require(core.summary(g)==summary,'Reloaded control summary')
    def progress(engine,row):
        b.save(label+'_'+engine+'_passes.jsonl',row,append=True)
        if row['pass_number']%8==0 or not row['had_changes']:
            b.event(f'Trajectory {index}/4 {label}: {engine} passes',row['pass_number'])
        else:b.guard()
    b.event(f'Trajectory {index}/4 {label}: Graph passes',0)
    following,rows=core.next_snapshot(g,state,geometry,guard=b.guard,notify=lambda r:progress('Graph',r))
    obs=dict(depth=24,**core.observed(core.summary(following),rows,summary['bits']))
    terminal=int(rows[-1]['output_ones']==rows[-1]['output_bits'])
    b.save(label+'_producer.json',obs);del g,following;gc.collect()
    b.event(f'Trajectory {index}/4 {label}: Rope import',0)
    r=prior.make_rope(b);g=core.graph.decode(payload,LIMITS['payload_bytes']);node=core.graph_to_rope(g,r);del g
    node,other,replay_state=core.rope_next(r,node,state,geometry,notify=lambda x:progress('Rope',x))
    replay=dict(depth=24,**core.observed(prior.small_summary(r.nodes[node]),other,summary['bits']))
    require(obs==replay and terminal==replay_state,'Complete independent response differs')
    b.save(label+'_replay.json',replay);del r;gc.collect()
    b.event(f'Completed trajectory {index}/4 {label}',obs['passes'])
    return obs


def run(b):
    source,payload,baselines=admit_source(b);g=core.graph.decode(payload,LIMITS['payload_bytes'])
    require(core.summary(g)=={k:source['observation'][k] for k in ('chars','bits','ones','delta','low')},'Source summary')
    for tag,data in g.nodes:
        require(tag!=core.graph.OPAQUE and (tag!=core.graph.RUN or data[1] in (0,data[0])),'Lossless source required')
    def guard():
        b.guard();require(len(g.nodes)<=LIMITS['nodes'],'Source preparation node ceiling')
    b.save('source_certificate.json',source);b.save('baseline_observations.json',baselines)
    b.event('Source-only admission: initial descriptors and 32 windows',0)
    admission=design.admit(g,source['terminal_state'],GEOMETRIES,LIMITS['halo'],LIMITS['width'],
        LIMITS['windows_per_family'],LIMITS['candidate_pairs_per_family'],guard,
        lambda family,n:b.event(f'Source-only admission: {family} candidate pairs (max 16)',n))
    b.save('admission.json',admission)
    if admission['status']!='admitted':return dict(status='bounded-feasibility-stop',new_trajectories=0)
    inputs={}
    for family,entry in admission['accepted'].items():
        raw=prior.encode_sized(g,b,family+'_B23',entry['root']);b.save(family+'_B23.bin',raw);inputs[family]=raw
        b.save(family+'_certificate.json',dict(source_sha256=source['sha256'],input_sha256=hashlib.sha256(raw).hexdigest().upper(),
            state=source['terminal_state'],summary=entry['summary'],assignment=entry['assignment'],ledger=entry['ledger'],
            exact_inventory_preservation='bijection of original exact windows, intervening gaps reused unchanged',
            descriptor_equal=family=='interior',same_initial_schedules=True,mask_witness=entry['mask_witness']))
    source_summary=core.summary(g);del g;gc.collect()
    rope_check(b,'baseline',payload,0,admission['baseline_descriptors'],source_summary)
    for family,raw in inputs.items():
        entry=admission['accepted'][family]
        rope_check(b,family,raw,0,entry['descriptors'],entry['summary'])
    b.save('admission_verified.json',dict(status='both-controls-independently-admitted',policies=list(GEOMETRIES),
        authority='source-only selection frozen before control futures',new_trajectories=0))
    results=[];index=0
    for family,raw in inputs.items():
        entry=admission['accepted'][family]
        for policy,geometry in GEOMETRIES.items():
            index+=1;label=family+'_'+policy
            obs=evolve(b,label,raw,0,geometry,entry['summary'],index)
            effect=design.compare(obs,baselines[policy],family=='interior',LIMITS['horizon'])
            result=dict(control=family,policy=policy,status='verified-observables',observation=obs,comparison=effect)
            b.save(label+'_result.json',result);results.append(result)
    b.save('comparisons.json',results)
    return dict(status='completed',new_trajectories=4,baseline_trajectories_reused=2,
        inventory_terminal_counterexamples=sum(r['comparison']['inventory_terminal_counterexample'] for r in results),
        context_terminal_counterexamples=sum(r['comparison']['context_terminal_counterexample'] for r in results),
        context_transient_counterexamples=sum(r['comparison']['context_transient_counterexample'] for r in results))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New experiment directory required')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN)
        and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6al A | one certified B23; 32 source windows; two controls; four possible new trajectories\n'
          f'Output: {folder}\nWorkers 1 | 1800s | 4 GiB RAM | 128 MiB outputs | no resume or automatic retry\n'
          'Input certificates precede futures. No ETA: admission and pass costs vary.',flush=True)
    try:
        for path,d in ((PLAN,a.plan_sha256.upper()),(VALIDATION,a.validation_sha256.upper()),(AUTH,sha(AUTH))):
            b.inputs[str(path)]=dict(sha256=d,bytes=path.stat().st_size)
        summary=run(b);status=summary['status'];summary.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
        b.save('summary.json',summary)
    except Exception as error:
        b.save('error.json',dict(status=status,error=type(error).__name__,reason=str(error),phase=b.phase))
        raise
    finally:
        artifacts={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
        b.save('manifest.json',dict(schema='b6al-inventory-cut-context-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,artifacts=artifacts,limits=LIMITS,geometries=GEOMETRIES))
    print(f'{status} | {summary.get("new_trajectories",0)}/4 new trajectories | {folder / "manifest.json"}\n'
          'STOP: readout only; no next experiment follows automatically.',flush=True)


if __name__=='__main__':main()
