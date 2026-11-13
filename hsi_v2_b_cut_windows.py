"""B6ae: fixed cut-window survival maps and matched replacements on retained B23."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_historical_bridge_feasibility as common
from v2.predictive_growth import cut_windows as core, operation_state_graph as graph
from v2.predictive_growth.copy_reactivation import PrunedLengths
from v2.predictive_growth.historical_bridge_certificate import Limit, require, model_text
from v2.predictive_growth.module_mobility_oracle import Source


REPO,ROOT=common.REPO,common.ROOT
BASE=REPO/'results/hsi_v2/cut_windows'
SOURCE=REPO/'results/hsi_v2/grammar_modules/B23_census_20261019'
SCHEDULE=REPO/'results/hsi_v2/exact_context_compaction/B23_local_20261028/input_schedule.json'
SCHEDULE_SHA='AD61184334AB64FA1DA3B2E4D1B40E5258022BB80CC06C516C2AD7C1BAECBADD'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ae_Cut_Windows_v0.1.md'
AUTH=ROOT/'msgs/20261028T1022_iban_to-ariadna_b6ae-cut-windows-a.md'
VALIDATION=BASE/'b6ae_validation_20261028.json'
LIMITS=dict(seconds=900,rss_bytes=512<<20,live_producer_nodes=500000,payload_bytes=16<<20,output_bytes=64<<20,workers=1)
CODE=[Path(__file__),Path(common.__file__),REPO/'tests/test_cut_windows.py',
      *(REPO/'v2/predictive_growth'/f'{s}.py' for s in ('cut_windows','exception_cohort','operation_state_graph',
        'operation_state','copy_reactivation','global_h_core','global_h_core_oracle','historical_bridge_certificate',
        'module_mobility_oracle','grammar_modules_oracle','fixed_policy','module_mobility','runtime'))]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(common.Budget):
    def __init__(self,folder):
        super().__init__();self.folder=folder;self.graphs=[];self.output_bytes=0;self.phase=None

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or self.peak>LIMITS['rss_bytes']:raise Limit('time-or-rss-ceiling')
        if sum(len(g.nodes) for g in self.graphs)>LIMITS['live_producer_nodes']:raise Limit('live-graph-node-ceiling')

    def save(self,name,data,append=False):
        raw=(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode('utf-8')
        if self.output_bytes+len(raw)>LIMITS['output_bytes']-(1<<20):raise Limit('result-byte-ceiling')
        with (self.folder/name).open('ab' if append else 'xb') as f:f.write(raw)
        self.output_bytes+=len(raw)

    def event(self,phase,done,total,unit):
        self.guard();now=time.monotonic()
        if self.phase!=phase:self.phase=phase;self.phase_start=now;self.phase_first=done
        dt=now-self.phase_start;rate=(done-self.phase_first)/dt if dt else 0
        item=dict(phase=phase,completed=done,total=total,unit=unit,elapsed_seconds=now-self.start,
                  phase_rate=rate,peak_rss_bytes=self.peak,workers=1,eta_reason='compressed costs vary by chunk')
        self.save('events.jsonl',item,True)
        print(f'{phase}: {done}/{total} {unit} | {now-self.start:.1f} s | {rate:.2f} {unit}/s | '
              f'RAM peak {self.peak/(1<<20):.1f} MiB | workers 1 | ETA unavailable: compressed chunk costs',flush=True)


def dispatch(g,lengths,expected,guard):
    outer,_,_=expected['geometry'];n=g.summaries[g.root].chars;pos=0;rows=[]
    while pos<n:
        guard();end=min(pos+outer,n)
        last=g.last_depth(g.sub(g.root,pos,end)) if end-pos==outer else None
        stop=pos+(last or end-pos)
        if end-pos==outer:
            hit=lengths.nav.find(pos,end,lengths.nav.prefix(pos)[0],reverse=True)
            require(hit is not None and hit-pos==last,'Independent outer last-depth')
        rows.append([pos,end,stop,last]);require(stop>pos,'Nonadvancing dispatch');pos=stop
    require(rows==expected['outer'] and n==expected['input_chars'],'Source/saved global dispatch')


def run(b,state):
    saved=b.read(SCHEDULE,SCHEDULE_SHA)
    require(saved['equal'] and saved['original']==saved['local'],'B6ab cut equality receipt')
    schedule=saved['original'];selection=core.select(schedule)
    require(len(selection['windows'])==43 and len(selection['chunks'])==514,'Fixed cohort cardinality')
    state['selection']=selection;b.save('selection.json',selection)
    b.event('Selection before payload read',43,43,'windows')
    manifest=b.read(SOURCE/'manifest.json','9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4')
    path=SOURCE/'inputs/B23.bin';b.hash(path,manifest['artifacts']['inputs/B23.bin']);payload=path.read_bytes()
    require(len(payload)<=LIMITS['payload_bytes'],'Payload ceiling')
    receipt=b.read(SOURCE/'inputs/B23.json',manifest['artifacts']['inputs/B23.json'])
    require(receipt['state_sha256']==hashlib.sha256(payload).hexdigest().upper() and receipt['depth']==23,'Source receipt')
    g=graph.decode(payload,LIMITS['payload_bytes']);b.graphs=[g]
    require(asdict(g.summaries[g.root])==receipt['summary'],'Producer summary')
    oracle=Source(payload,b.guard);require(oracle.exact,'Exact source required')
    require(oracle.sums[oracle.root]==tuple(receipt['summary'][k] for k in ('chars','bits','ones')),'Separate decoder summary')
    lengths=PrunedLengths(oracle,b.guard)
    dispatch(g,lengths,schedule,b.guard)
    b.save('dispatch_verification.json',dict(status='verified',outer_blocks=len(schedule['outer']),inner_chunks=len(selection['chunks'])))
    windows=[]
    for w in selection['windows']:
        b.guard();a,z=w['start'],w['stop'];text=model_text(g,g.sub(g.root,a,z))
        require(text==''.join(oracle.char(p) for p in range(a,z)),'Separate window word binding')
        require(core.measure(g,g.root,0,a).bits==oracle.bit_rank(a),'Separate window bit rank')
        windows.append(dict(w,text=text,sha256=core.sha(text),start_bit=oracle.bit_rank(a)))
    state['windows']=windows;b.save('windows.json',windows)
    needed=[c for c in selection['chunks'] if any(c['id'] in w['chunk_ids'] for w in windows)]
    b.event('Chunk map and separate replay',0,len(needed),'chunks')
    for i,chunk in enumerate(needed,1):
        b.guard();a,z=chunk['start'],chunk['stop'];sub=g.sub(g.root,a,z)
        local=graph.decode(g.encode(LIMITS['payload_bytes'],sub),LIMITS['payload_bytes']);b.graphs=[g,local]
        pruned=local.prune(local.root);b.guard();n=local.summaries[pruned].chars
        drop=schedule['geometry'][2] if chunk['ordinal'] and n>schedule['geometry'][2] else 0
        groups=[];checks=[]
        for window in windows:
            if chunk['id'] not in window['chunk_ids']:continue
            rows=core.produce(g,local,window,chunk,pruned,drop,b.guard)
            checked=core.verify(oracle,lengths,window,chunk,rows,n,drop,schedule['geometry'][2])
            checks.append(dict(window=window['id'],**checked));groups.extend(rows)
        pack=dict(chunk=chunk,pruned_chars=n,drop=drop,groups=groups,verification=checks)
        b.save('chunk_maps.jsonl',pack,True);state['packs'].append(pack)
        b.graphs=[g];del local;gc.collect()
        if i%4==0 or i==len(needed):b.event('Chunk map and separate replay',i,len(needed),'chunks')
    for i,window in enumerate(windows,1):
        b.guard();packs=[p for p in state['packs'] if p['chunk']['id'] in window['chunk_ids']]
        require({p['chunk']['id'] for p in packs}==set(window['chunk_ids']),'Incomplete window/chunk coverage')
        groups=[r for p in packs for r in p['groups'] if r['window']==window['id']]
        result=core.compare(window,groups)
        b.save('comparisons.jsonl',result,True);state['results'].append(result)
        if i%8==0 or i==len(windows):b.event('Matched controls',i,len(windows),'windows')


def summarize(state):
    rs=state['results'];controls=[c for r in rs for c in r['controls']]
    return dict(complete_windows=len(rs),planned_windows=len(state.get('selection',{}).get('windows',[])),
        verified_chunks=len(state['packs']),selected_bits=sum(r['reference']['bits'] for r in rs),
        retained_copy_bits=sum(r['reference']['retained_copy_bits'] for r in rs),
        retained_AND_only_bits=sum(r['reference']['retained_AND_only_bits'] for r in rs),
        no_retained_image_bits=sum(r['reference']['no_retained_image_bits'] for r in rs),
        sensitive_bits=sum(r['reference']['sensitive_bits'] for r in rs),
        controls=len(controls),identity_controls=sum(c['changed_input_bits']==0 for c in controls),
        controls_changing_output=sum(c['changed_output_tokens']>0 for c in controls),
        controls_changing_sensitivity=sum(c['sensitive_bits']!=r['reference']['sensitive_bits'] for r in rs for c in r['controls']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true')
    a=p.parse_args();folder=a.run_dir.resolve()
    require(a.execute and folder.is_relative_to(BASE) and not folder.exists(),'Explicit execution in a fresh directory')
    folder.mkdir(parents=True);b=Budget(folder);state=dict(packs=[],results=[]);error=None
    print(f'B6ae | retained B23 | 43 fixed cut windows | one H horizon\n'
          f'Limits: 900 s / 512 MiB / 500000 live graph nodes | workers 1 | no resume\n'
          f'Partial maps retained on interruption; no automatic rerun.\nOutput/events: {folder}',flush=True)
    try:
        b.hash(PLAN,a.plan_sha256.upper());v=b.read(VALIDATION,a.validation_sha256.upper())
        require(v['status']=='validated' and v['code']==code() and v['plan_sha256']==a.plan_sha256.upper(),'Validation binding')
        b.hash(AUTH,v['authority_sha256']);run(b,state);status='completed'
    except (Limit,graph.Unresolved,ValueError,KeyError,OSError,RecursionError) as exc:
        status='resource-unresolved' if isinstance(exc,(Limit,graph.Unresolved)) else 'stopped-invalid';error=f'{type(exc).__name__}: {exc}'
    summary=dict(status=status,error=error,**summarize(state),active_seconds=time.monotonic()-b.start,
        sampled_peak_rss_bytes=b.peak,integrity_bytes_read=b.bytes,variant='B',depth=23,
        scientific_claims_valid=status!='stopped-invalid',sql_queries=0,raw_snapshot_reads=0,
        whole_H_constructed=False,workers=1,completed_utc=datetime.now(timezone.utc).isoformat())
    common.dump(folder/'summary.json',summary)
    common.dump(folder/'manifest.json',dict(schema='b6ae-cut-windows-v1',status=status,limits=LIMITS,command=sys.argv,
        inputs=b.inputs,code=code(),artifacts={f.name:sha(f) for f in sorted(folder.iterdir()) if f.is_file()}))
    print(f'{status} | {summary["complete_windows"]}/43 windows | {summary["active_seconds"]:.2f} s | '
          f'peak {b.peak/(1<<20):.1f} MiB\nReport: {folder/"summary.json"}\n'
          f'{error or "STOP: readout only, no additional selection or horizon."}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
